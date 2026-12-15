"""Shared evaluation protocol for temporal link prediction (v2: Random, Historical, Inductive).

Everything every model must share lives here, so GraphMixer, DyGFormer, TGN,
EdgeBank, Heuristics, and DAS-DyGFormer are scored on *identical* negatives and
*identical* metrics.

Design decisions:
* One negative per positive event, generated once per (split, strategy, seed)
  and saved to disk. Subset metrics (transductive / new-node / warm-cold / per-type)
  are computed on slices of the same arrays, so subsets are consistent with "all".
* random: keep the positive source, replace the destination by a uniform draw
  from the unique destinations of the full stream (DyGLib protocol, val seed 0,
  test seed 2).
* historical: DyGLib semantics (sample whole (src, dst) edges observed strictly
  before the batch start t0, excluding edges occurring inside [t0, t1]; fall back
  to random edges when too few exist). O(#unique edges).
* inductive: Poursafaei et al. (NeurIPS 2022) / DyGLib semantics (sample whole
  (src, dst) edges observed strictly before t0 that were NEVER seen during training
  and do not occur inside [t0, t1]; fall back to random non-window edges when
  too few exist). O(#unique edges).
* Metrics are POOLED over the whole split (not means of per-batch metrics).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STRATEGIES = ("random", "historical", "inductive")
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
        if len(src) == 0:
            self.src = np.empty(0, dtype=np.int64)
            self.dst = np.empty(0, dtype=np.int64)
            self.first_time = np.empty(0, dtype=np.float64)
            self._t = np.empty(0, dtype=np.float64)
            self._s = np.empty(0, dtype=np.int64)
            self._d = np.empty(0, dtype=np.int64)
            return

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
        if len(self._t) == 0:
            return set()
        lo = np.searchsorted(self._t, t0, side="left")
        hi = np.searchsorted(self._t, t1, side="right")
        return set(zip(self._s[lo:hi].tolist(), self._d[lo:hi].tolist()))


def _not_in_edge_set_mask(
    src: np.ndarray,
    dst: np.ndarray,
    ref_src: np.ndarray,
    ref_dst: np.ndarray,
) -> np.ndarray:
    """Return bool mask of edges (src[i], dst[i]) not appearing in (ref_src, ref_dst)."""
    n = len(src)
    if n == 0 or len(ref_src) == 0:
        return np.ones(n, dtype=np.bool_)
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    rs = np.asarray(ref_src, dtype=np.int64)
    rd = np.asarray(ref_dst, dtype=np.int64)
    max_id = int(max(s.max(), d.max(), rs.max(), rd.max()))
    if max_id < (1 << 30):
        shift = 30
        ref_keys = np.unique((rs << shift) | rd)
        q_keys = (s << shift) | d
        pos = np.searchsorted(ref_keys, q_keys)
        in_bounds = pos < len(ref_keys)
        found = np.zeros(n, dtype=np.bool_)
        if np.any(in_bounds):
            found[in_bounds] = ref_keys[pos[in_bounds]] == q_keys[in_bounds]
        return ~found
    ref_set = set(zip(rs.tolist(), rd.tolist()))
    return np.fromiter(
        ((a, b) not in ref_set for a, b in zip(s.tolist(), d.tolist())),
        dtype=np.bool_,
        count=n,
    )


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


def inductive_negatives(
    src: np.ndarray,
    dst: np.ndarray,
    ts: np.ndarray,
    train_src: np.ndarray,
    train_dst: np.ndarray,
    full_src: np.ndarray,
    full_dst: np.ndarray,
    full_ts: np.ndarray,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Poursafaei et al. (NeurIPS 2022) / DyGLib inductive negative sampling.

    For each chronological batch [t0, t1] of the evaluated split: sample (without
    replacement) unique directed edges observed in the full stream strictly before t0
    that were NEVER seen in the training split and do not occur in [t0, t1].
    When too few inductive edges exist (e.g., the earliest validation batches),
    backfill with random (src, dst) pairs outside [t0, t1] (preferring pairs unseen
    in training).
    """
    full_hist = _EdgeHistory(full_src, full_dst, full_ts)
    unseen_mask = _not_in_edge_set_mask(full_src, full_dst, train_src, train_dst)
    ind_hist = _EdgeHistory(full_src[unseen_mask], full_dst[unseen_mask], full_ts[unseen_mask])

    train_edge_set = set(
        zip(
            np.asarray(train_src, dtype=np.int64).tolist(),
            np.asarray(train_dst, dtype=np.int64).tolist(),
        )
    )
    src_pool, dst_pool = np.unique(full_src), np.unique(full_dst)
    rng = np.random.RandomState(seed)
    n = len(src)
    out_s, out_d = np.empty(n, np.int64), np.empty(n, np.int64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        size = end - start
        t0, t1 = float(ts[start]), float(ts[end - 1])
        window = full_hist.edges_in_window(t0, t1)
        P = ind_hist.n_before(t0)
        chosen_s: list[int] = []
        chosen_d: list[int] = []
        if P > 0:
            draw = rng.choice(P, size=min(P, size + len(window)), replace=False)
            for i in draw.tolist():
                e = (int(ind_hist.src[i]), int(ind_hist.dst[i]))
                if e in window:
                    continue
                chosen_s.append(e[0])
                chosen_d.append(e[1])
                if len(chosen_s) == size:
                    break

        # Backfill with random pairs avoiding current batch window (and training edges when possible).
        max_strict_tries = max(200, size * 20)
        tries = 0
        while len(chosen_s) < size and tries < max_strict_tries:
            tries += 1
            a = int(src_pool[rng.randint(len(src_pool))])
            b = int(dst_pool[rng.randint(len(dst_pool))])
            if (a, b) not in window and (a, b) not in train_edge_set:
                chosen_s.append(a)
                chosen_d.append(b)
        while len(chosen_s) < size:
            a = int(src_pool[rng.randint(len(src_pool))])
            b = int(dst_pool[rng.randint(len(dst_pool))])
            if (a, b) not in window:
                chosen_s.append(a)
                chosen_d.append(b)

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
# Metrics & Calibration / Logit Auditing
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


def score_distribution(values: np.ndarray) -> dict[str, float]:
    """Compact summary quantiles (mean, std, p05..p95) for score/logit auditing."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "p05": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p95": 0.0}
    q05, q25, q50, q75, q95 = np.quantile(arr, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p05": float(q05),
        "p25": float(q25),
        "p50": float(q50),
        "p75": float(q75),
        "p95": float(q95),
    }


def stratified_binary_metrics(
    pos_prob: np.ndarray,
    neg_prob: np.ndarray,
    new_node_mask: np.ndarray,
    warm_pair_mask: np.ndarray | None = None,
    interaction_types: np.ndarray | None = None,
    type_names: tuple[str, ...] | None = None,
    pos_logits: np.ndarray | None = None,
    neg_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pooled binary metrics across all/trans/new, warm/cold pairs, and interaction types.

    Also records probability/logit distribution quantiles and paired inversion rate
    P(neg_score > pos_score) to directly diagnose Historical/Inductive score shifts.
    """
    pos_p = np.asarray(pos_prob, dtype=np.float64)
    neg_p = np.asarray(neg_prob, dtype=np.float64)
    new_m = np.asarray(new_node_mask, dtype=np.bool_)
    trans_m = ~new_m

    out: dict[str, Any] = {
        "all": pooled_metrics(pos_p, neg_p),
        "transductive": pooled_metrics(pos_p[trans_m], neg_p[trans_m]) if np.any(trans_m) else None,
        "new_node": pooled_metrics(pos_p[new_m], neg_p[new_m]) if np.any(new_m) else None,
        "score_distribution": {
            "pos_prob": score_distribution(pos_p),
            "neg_prob": score_distribution(neg_p),
            "paired_inversion_rate": float(np.mean(neg_p > pos_p)),
            "prob_margin_mean": float(np.mean(pos_p - neg_p)),
        },
    }

    if pos_logits is not None and neg_logits is not None:
        pos_l = np.asarray(pos_logits, dtype=np.float64)
        neg_l = np.asarray(neg_logits, dtype=np.float64)
        out["score_distribution"]["pos_logit"] = score_distribution(pos_l)
        out["score_distribution"]["neg_logit"] = score_distribution(neg_l)
        out["score_distribution"]["logit_margin_mean"] = float(np.mean(pos_l - neg_l))

    if warm_pair_mask is not None:
        warm_m = np.asarray(warm_pair_mask, dtype=np.bool_)
        cold_m = ~warm_m
        by_warmth: dict[str, Any] = {}
        if np.any(warm_m):
            by_warmth["warm"] = pooled_metrics(pos_p[warm_m], neg_p[warm_m])
        if np.any(cold_m):
            by_warmth["cold"] = pooled_metrics(pos_p[cold_m], neg_p[cold_m])
        out["by_pair_warmth"] = by_warmth

    if interaction_types is not None and type_names is not None:
        types_arr = np.asarray(interaction_types, dtype=np.int64)
        by_type: dict[str, Any] = {}
        for r_id, name in enumerate(type_names):
            m_r = types_arr == r_id
            if np.any(m_r):
                by_type[name] = pooled_metrics(pos_p[m_r], neg_p[m_r])
        out["by_interaction_type"] = by_type

    return out
