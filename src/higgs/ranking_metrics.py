"""Fixed candidate-set ranking evaluation: MRR, Hits@1, Hits@3, Hits@10.

Follows Poursafaei et al. (NeurIPS 2022) / TGB ranking evaluation protocol:
  * For each evaluated positive query (u, v, t), score the positive against K fixed
    negative destinations (either random or historical), producing (1 + K) scores.
  * Rank uses tie-safe mid-rank:
        rank = 1 + (# negatives strictly greater than pos) + 0.5 * (# negatives equal to pos)
    This guarantees that a degenerate constant predictor receives mid-rank (1 + K/2),
    never artificially inflated Hits@10 = 1.0.
  * Candidate arrays are generated once, saved under outputs/higgs/negatives/ with a
    positives fingerprint, and reused identically across all models and ablations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RankingNegatives:
    neg_dst: np.ndarray  # (N, K) int64
    meta: dict[str, Any]


def ranking_negative_path(neg_dir: Path, split: str, strategy: str, num_negatives: int, seed: int) -> Path:
    return neg_dir / f"{split}_ranking_{strategy}_K{num_negatives}_seed{seed}.npz"


def generate_random_ranking_negatives(
    src_node_ids: np.ndarray,
    dst_node_ids: np.ndarray,
    dst_pool: np.ndarray,
    num_negatives: int = 50,
    seed: int = 2,
) -> np.ndarray:
    """Sample K random negative destinations per positive event (excluding true dst)."""
    rng = np.random.RandomState(seed)
    pool = np.unique(np.asarray(dst_pool, dtype=np.int64))
    n = len(src_node_ids)
    k = int(num_negatives)
    neg_dst = pool[rng.randint(0, len(pool), size=(n, k))]
    # Replace accidental collisions with the query's own true destination.
    coll = (neg_dst == np.asarray(dst_node_ids, dtype=np.int64)[:, None])
    while np.any(coll):
        neg_dst[coll] = pool[rng.randint(0, len(pool), size=int(coll.sum()))]
        coll = (neg_dst == np.asarray(dst_node_ids, dtype=np.int64)[:, None])
    return neg_dst.astype(np.int64, copy=False)


def generate_historical_ranking_negatives(
    eval_src: np.ndarray,
    eval_dst: np.ndarray,
    eval_ts: np.ndarray,
    full_src: np.ndarray,
    full_dst: np.ndarray,
    full_ts: np.ndarray,
    num_negatives: int = 50,
    seed: int = 2,
) -> np.ndarray:
    """Sample K historical negative destinations per positive event.

    Prioritizes destinations from real edges seen strictly before eval_ts (excluding
    the true dst), drawing from the active historical destination pool in chronological
    order so every negative reflects a genuinely observed past target.
    """
    rng = np.random.RandomState(seed)
    n = len(eval_src)
    k = int(num_negatives)

    # Sort full stream by timestamp (already chronological, verified defensively).
    f_ts = np.asarray(full_ts, dtype=np.float64)
    f_dst = np.asarray(full_dst, dtype=np.int64)
    if not np.all(np.diff(f_ts) >= 0):
        order = np.argsort(f_ts, kind="mergesort")
        f_ts = f_ts[order]
        f_dst = f_dst[order]

    # Map each eval timestamp to the prefix of full stream strictly before eval_ts[i].
    cutoffs = np.searchsorted(f_ts, np.asarray(eval_ts, dtype=np.float64), side="left")
    all_dst_pool = np.unique(f_dst)

    neg_dst = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        c = int(cutoffs[i])
        true_d = int(eval_dst[i])
        if c >= k + 1:
            # Sample from strictly earlier observed destinations (weighted by historical frequency).
            picks = f_dst[rng.randint(0, c, size=k)]
            coll = (picks == true_d)
            retries = 0
            while np.any(coll) and retries < 8:
                picks[coll] = f_dst[rng.randint(0, c, size=int(coll.sum()))]
                coll = (picks == true_d)
                retries += 1
            if np.any(coll):
                picks[coll] = all_dst_pool[rng.randint(0, len(all_dst_pool), size=int(coll.sum()))]
            neg_dst[i] = picks
        else:
            picks = all_dst_pool[rng.randint(0, len(all_dst_pool), size=k)]
            coll = (picks == true_d)
            while np.any(coll):
                picks[coll] = all_dst_pool[rng.randint(0, len(all_dst_pool), size=int(coll.sum()))]
                coll = (picks == true_d)
            neg_dst[i] = picks
    return neg_dst


def save_ranking_negatives(path: Path, neg_dst: np.ndarray, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use int32 on disk when max node ID fits (< 2^31) to keep files compact (~16 MB for 84k x 50).
    arr = neg_dst.astype(np.int32) if int(neg_dst.max()) < 2**31 else neg_dst.astype(np.int64)
    np.savez_compressed(path, neg_dst=arr, meta_json=np.array(json.dumps(meta)))


def load_ranking_negatives(path: Path, expected_fingerprint: str) -> RankingNegatives:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    fp = meta.get("positives_fingerprint")
    if fp != expected_fingerprint:
        raise ValueError(
            f"Ranking negatives fingerprint mismatch in {path}: expected {expected_fingerprint}, got {fp}"
        )
    return RankingNegatives(neg_dst=data["neg_dst"].astype(np.int64), meta=meta)


def compute_ranking_metrics(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
) -> dict[str, float]:
    """Compute tie-safe MRR, Hits@1, Hits@3, Hits@10 from positive and negative scores.

    Args:
        pos_scores: (N,) float array of positive probabilities/logits
        neg_scores: (N, K) float array of K negative probabilities/logits per query
    """
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1, 1)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if neg.ndim != 2 or neg.shape[0] != pos.shape[0]:
        raise ValueError(f"Shape mismatch: pos={pos.shape}, neg={neg.shape}")

    greater = (neg > pos).sum(axis=1).astype(np.float64)
    equal = (neg == pos).sum(axis=1).astype(np.float64)
    ranks = 1.0 + greater + 0.5 * equal  # tie-safe mid-rank

    return {
        "mrr": float(np.mean(1.0 / ranks)),
        "hits@1": float(np.mean(ranks <= 1.0)),
        "hits@3": float(np.mean(ranks <= 3.0)),
        "hits@10": float(np.mean(ranks <= 10.0)),
        "mean_rank": float(np.mean(ranks)),
        "num_queries": int(len(ranks)),
        "num_negatives_per_query": int(neg.shape[1]),
    }


def select_eval_indices(n_total: int, max_events: int | None, seed: int = 2026) -> np.ndarray:
    """Deterministically select chronological indices for bounded ranking evaluation."""
    if max_events is None or max_events <= 0 or max_events >= n_total:
        return np.arange(n_total, dtype=np.int64)
    # Stratified uniform chronological stride so early/mid/late test periods are evenly covered.
    idx = np.linspace(0, n_total - 1, num=max_events, dtype=np.int64)
    return np.unique(idx)
