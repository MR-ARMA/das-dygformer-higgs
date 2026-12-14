"""Shared evaluation protocol for Higgs temporal link prediction (milestone M3).

Everything every model must share lives here, so GraphMixer, DyGFormer, TGN and
DAS-DyGFormer are scored on *identical* negatives and *identical* metrics.

Design decisions (see docs/PROJECT_STATUS.md, section "Evaluation protocol"):

* One negative per positive event, generated once per (split, strategy, seed)
  and saved to disk. Subset metrics (transductive / new-node) are computed on
  slices of the same arrays, so subsets are consistent with "all".
* random: keep the positive source, replace the destination by a uniform draw
  from the unique destinations of the full stream (DyGLib protocol, val seed 0,
  test seed 2).
* historical: DyGLib semantics (sample whole (src, dst) edges observed before the
  batch start, excluding edges occurring inside the batch window, fall back to
  random edges when too few exist). DyGLib's own implementation materialises the
  |src| x |dst| cartesian product (~1e10 pairs on Higgs) and cannot run here;
  this version is O(#unique edges). One deliberate difference: "before" means
  strictly earlier than the batch start time.
* Metrics are POOLED over the whole split (not means of per-batch metrics).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STRATEGIES = ("random", "historical")
# DyGLib uses seed 0 for validation and 2 for test negatives; kept for continuity.
DEFAULT_SEEDS = {"val": 0, "test": 2}


# --------------------------------------------------------------------------- #
# Fingerprints: a negative file is only valid for the exact positives it was made for
# --------------------------------------------------------------------------- #
def positives_fingerprint(src: np.ndarray, dst: np.ndarray, ts: np.ndarray, edge_ids: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (src, dst, edge_ids):
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(ts, dtype=np.float64).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Samplers
# --------------------------------------------------------------------------- #
def random_negatives(src: np.ndarray, dst_pool: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the source, replace the destination uniformly from unique(dst_pool)."""
    pool = np.unique(dst_pool)
    rng = np.random.RandomState(seed)
    neg_dst = pool[rng.randint(0, len(pool), size=len(src))]
    return np.asarray(src, dtype=np.int64).copy(), neg_dst.astype(np.int64)


class _EdgeHistory:
    """Unique directed edges of a stream ordered by first appearance."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, ts: np.ndarray):
        order = np.argsort(ts, kind="stable")
        s, d, t = src[order].astype(np.int64), dst[order].astype(np.int64), ts[order].astype(np.float64)
        first: dict[tuple[int, int], float] = {}
        for a, b, c in zip(s.tolist(), d.tolist(), t.tolist()):
            if (a, b) not in first:
                first[(a, b)] = c
        self.src = np.fromiter((k[0] for k in first), dtype=np.int64, count=len(first))
        self.dst = np.fromiter((k[1] for k in first), dtype=np.int64, count=len(first))
        self.first_time = np.fromiter(first.values(), dtype=np.float64, count=len(first))
        # stream for "edges inside the batch window"
        self._t, self._s, self._d = t, s, d

    def n_before(self, t: float) -> int:
        """Number of unique edges whose first occurrence is strictly before t."""
        return int(np.searchsorted(self.first_time, t, side="left"))

    def edges_in_window(self, t0: float, t1: float) -> set[tuple[int, int]]:
        lo = np.searchsorted(self._t, t0, side="left")
        hi = np.searchsorted(self._t, t1, side="right")
        return set(zip(self._s[lo:hi].tolist(), self._d[lo:hi].tolist()))


def historical_negatives(src: np.ndarray, dst: np.ndarray, ts: np.ndarray,
                         full_src: np.ndarray, full_dst: np.ndarray, full_ts: np.ndarray,
                         batch_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """DyGLib-style historical negatives without the cartesian product.

    For each chronological batch [t0, t1] of the evaluated split: sample (without
    replacement) unique edges first seen in the full stream strictly before t0 and
    not occurring in the full stream inside [t0, t1]. If too few exist, the rest
    are random (src, dst) pairs that are not batch edges.
    """
    hist = _EdgeHistory(full_src, full_dst, full_ts)
    src_pool, dst_pool = np.unique(full_src), np.unique(full_dst)
    rng = np.random.RandomState(seed)
    n = len(src)
    out_s, out_d = np.empty(n, np.int64), np.empty(n, np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        size = end - start
        t0, t1 = float(ts[start]), float(ts[end - 1])
        window = hist.edges_in_window(t0, t1)
        P = hist.n_before(t0)
        chosen_s: list[int] = []
        chosen_d: list[int] = []
        if P > 0:
            draw = rng.choice(P, size=min(P, size + len(window)), replace=False)
            for i in draw.tolist():
                e = (int(hist.src[i]), int(hist.dst[i]))
                if e in window:
                    continue
                chosen_s.append(e[0]); chosen_d.append(e[1])
                if len(chosen_s) == size:
                    break
        while len(chosen_s) < size:  # random fill with collision check
            a = int(src_pool[rng.randint(len(src_pool))]); b = int(dst_pool[rng.randint(len(dst_pool))])
            if (a, b) not in window:
                chosen_s.append(a); chosen_d.append(b)
        out_s[start:end], out_d[start:end] = chosen_s, chosen_d
    return out_s, out_d


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
@dataclass
class NegativeSet:
    neg_src: np.ndarray
    neg_dst: np.ndarray
    meta: dict


def negative_path(root: Path, split: str, strategy: str, seed: int) -> Path:
    return root / f"{split}_{strategy}_seed{seed}.npz"


def save_negatives(path: Path, neg_src: np.ndarray, neg_dst: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists; negatives are immutable once created")
    np.savez_compressed(path, neg_src=neg_src, neg_dst=neg_dst, meta=json.dumps(meta))


def load_negatives(path: Path, expected_fingerprint: str) -> NegativeSet:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta.get("positives_fingerprint") != expected_fingerprint:
        raise RuntimeError(f"{path} was generated for different positives (split changed?)")
    return NegativeSet(z["neg_src"].astype(np.int64), z["neg_dst"].astype(np.int64), meta)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def pooled_metrics(pos_prob: np.ndarray, neg_prob: np.ndarray) -> dict:
    """Pooled AP / ROC-AUC / BCE over one positive and one negative per event."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    pos_prob = np.asarray(pos_prob, dtype=np.float64)
    neg_prob = np.asarray(neg_prob, dtype=np.float64)
    y = np.concatenate([np.ones_like(pos_prob), np.zeros_like(neg_prob)])
    p = np.concatenate([pos_prob, neg_prob])
    eps = 1e-7
    pc = np.clip(p, eps, 1 - eps)
    bce = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    return {
        "events": int(len(pos_prob)),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "bce": bce,
        "mean_pos_prob": float(pos_prob.mean()),
        "mean_neg_prob": float(neg_prob.mean()),
    }
