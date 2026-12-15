#!/usr/bin/env python3
"""Unified multi-dataset trainer & evaluator for DAS-DyGFormer v2 and all baselines.

Supported models:
  * DyGFormer    : primary temporal baseline (Ablation A1: gamma = 0); supports --use-static-prior
  * GraphMixer   : MLP-Mixer temporal baseline; supports --use-static-prior
  * TGN          : stateful memory-bank temporal baseline (O(batch) fast detach fix)
  * StaticGAT    : non-temporal 2-layer multi-head GAT lower bound (train-only static graph)
  * DASDyGFormer : proposed Dynamic Attention Steering DyGFormer v2, with modes:
                     --das-mode full         (multi-channel + shrinkage + bidir + cold-pair)
                     --das-mode untyped      (Ablation A2: shared lambda and uniform w)
                     --das-mode no_decay     (Ablation A3: lambda_r = 0, no forgetting)
                     --das-mode static_prior (Ablation A4: full DAS + static follower prior)

v2 protocol upgrades:
  * Mixed Negative Sampling during training (--train-hist-neg-ratio, default 0.3),
    applied identically across all models to prevent Historical/Inductive score inversion
  * Safe event-level shuffling for stateless models (eliminating batch-0 loss spikes),
    while keeping stateful TGN strictly chronological
  * BCEWithLogitsLoss + Linear Warmup + Cosine Annealing + Hierarchical Shrinkage loss
  * Checkpoint selection via harmonic mean of Random & Historical Val AP (or random_ap)
  * Full test evaluation across random, historical, and inductive negatives with
    stratified RT/RE/MT, Warm/Cold pair metrics, logit distribution auditing,
    attention diagnostics (DASDyGFormer), and inference latency profiling.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from higgs.das_memory import (  # noqa: E402
    INTERACTION_TYPES,
    CausalDirectedPairIndex,
    StaticSocialPrior,
    decode_interaction_types,
)
from higgs.eval_protocol import (  # noqa: E402
    DEFAULT_SEEDS,
    _EdgeHistory,
    load_negatives,
    negative_path,
    positives_fingerprint,
    stratified_binary_metrics,
)
from higgs.ranking_metrics import (  # noqa: E402
    load_ranking_negatives,
    ranking_negative_path,
    select_eval_indices,
    stratified_ranking_metrics,
)
from higgs.splits import build_self_loop_safe_sampler, load_higgs_splits  # noqa: E402

ALL_MODELS = ("GraphMixer", "DyGFormer", "TGN", "StaticGAT", "DASDyGFormer")
DAS_MODES = ("full", "untyped", "no_decay", "static_prior")
DATASET_TYPE_NAMES: dict[str, tuple[str, ...]] = {
    "higgs": ("RT", "RE", "MT"),
    "mathoverflow": ("a2q", "c2q", "c2a"),
    "sx-mathoverflow": ("a2q", "c2q", "c2a"),
    "askubuntu": ("a2q", "c2q", "c2a"),
    "sx-askubuntu": ("a2q", "c2q", "c2a"),
}


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=ALL_MODELS)
    p.add_argument("--dataset", default="higgs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=200, help="DyGLib default 200")
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0,
                   help="Max gradient norm (0 disables clipping; default 1.0).")
    p.add_argument("--lr-schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--time-feat-dim", type=int, default=100)
    p.add_argument("--num-layers", type=int, default=2)
    # GraphMixer / TGN
    p.add_argument("--num-neighbors", type=int, default=20)
    p.add_argument("--time-gap", type=int, default=2000)
    # DyGFormer / DASDyGFormer
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=1)
    p.add_argument("--channel-dim", type=int, default=50)
    p.add_argument("--num-heads", type=int, default=2)
    # DASDyGFormer v2 specific
    p.add_argument("--das-mode", default="full", choices=DAS_MODES,
                   help="DAS variant: full, untyped (A2), no_decay (A3), static_prior (A4).")
    p.add_argument("--max-events-per-pair", type=int, default=16,
                   help="Max strictly-earlier directed events retained per pair for causal memory.")
    p.add_argument("--shrinkage-weight", type=float, default=1e-2,
                   help="Hierarchical shrinkage L2 penalty weight beta (0 disables).")
    p.add_argument("--no-hierarchical-shrinkage", action="store_true")
    p.add_argument("--max-attn-bias", type=float, default=5.0,
                   help="Soft tanh cap for additive attention bias (<=0 disables).")
    p.add_argument("--no-bidir-neighbor-bias", action="store_true")
    p.add_argument("--no-cold-pair-signals", action="store_true")
    # Static prior (both DAS A4 and fair Late-Fusion baselines)
    p.add_argument("--use-static-prior", action="store_true",
                   help="Wrap DyGFormer/GraphMixer with fair Late-Fusion StaticSocialPrior.")
    p.add_argument("--static-fusion-mode", default="both", choices=["logit_bias", "mlp", "both"])
    p.add_argument("--static-prior-mode", default="snapshot", choices=["snapshot", "prewindow"])
    p.add_argument("--static-keep-ratio", type=float, default=1.0,
                   help="Random fraction of static edges kept (e.g. 0.5 or 0.2 for robustness study).")
    p.add_argument("--prewindow-fraction", type=float, default=0.2,
                   help="Fraction of earliest train interactions used when --static-prior-mode prewindow.")
    p.add_argument("--static-prior-path", default=None,
                   help="Defaults to processed_data/<dataset>/static_social_keys.npy")
    # StaticGAT specific
    p.add_argument("--gat-hidden-dim", type=int, default=128)
    p.add_argument("--gat-heads", type=int, default=4)
    p.add_argument("--gat-max-neighbors", type=int, default=20)
    # Training dynamics (v2)
    p.add_argument("--train-hist-neg-ratio", type=float, default=0.3,
                   help="Fraction of strictly causal historical negatives in each training epoch (0..1).")
    p.add_argument("--no-shuffle-train", action="store_true",
                   help="Disable event shuffling for stateless models (TGN is always chronological).")
    # Evaluation & Selection Protocol
    p.add_argument("--val-strategy", default="random", choices=["random", "historical", "inductive"],
                   help="Primary validation negative strategy (used when selection-metric is random_ap/historical_ap).")
    p.add_argument("--extra-val-strategies", nargs="*", default=["historical"],
                   help="Additional validation negative strategies to log each epoch.")
    p.add_argument("--selection-metric", default="harmonic_ap",
                   choices=["random_ap", "historical_ap", "harmonic_ap", "mean_ap"],
                   help="Checkpoint selection & early-stopping criterion.")
    p.add_argument("--eval-test", action="store_true",
                   help="Evaluate best checkpoint on held-out test split once.")
    p.add_argument("--test-strategies", nargs="+", default=["random", "historical", "inductive"])
    p.add_argument("--ranking-num-negatives", type=int, default=50,
                   help="K negatives per query for MRR / Hits@10 (must match make_ranking_negatives.py).")
    p.add_argument("--ranking-max-events", type=int, default=10000,
                   help="Max stratified chronological test queries for ranking eval (0 = all).")
    p.add_argument("--skip-ranking", action="store_true",
                   help="Skip MRR/Hits@10 ranking evaluation during --eval-test.")
    p.add_argument("--skip-latency-bench", action="store_true",
                   help="Skip inference latency benchmark during --eval-test.")
    p.add_argument("--device", default=None, help="default: cuda:0 if available else cpu")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-root", default=None, help="Defaults to outputs/<dataset>/runs")
    p.add_argument("--ckpt-root", default=None, help="Defaults to checkpoints/<dataset>/runs")
    p.add_argument("--negatives-dir", default=None, help="Defaults to outputs/<dataset>/negatives")
    p.add_argument("--smoke", action="store_true",
                   help="50 train batches, 2000 val events, 1 epoch; output goes to *_smoke")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-eval-events", type=int, default=None)

    a = p.parse_args()
    if a.out_root is None:
        a.out_root = f"outputs/{a.dataset}/runs"
    if a.ckpt_root is None:
        a.ckpt_root = f"checkpoints/{a.dataset}/runs"
    if a.negatives_dir is None:
        a.negatives_dir = f"outputs/{a.dataset}/negatives"
    if a.static_prior_path is None:
        a.static_prior_path = f"processed_data/{a.dataset}/static_social_keys.npy"

    if a.model == "DASDyGFormer" and a.das_mode == "static_prior":
        a.use_static_prior = True

    if a.use_static_prior and a.model in ("TGN", "StaticGAT"):
        raise SystemExit(f"--use-static-prior is supported for DASDyGFormer, DyGFormer, and GraphMixer (not {a.model}).")

    if not (0.0 <= a.train_hist_neg_ratio <= 1.0):
        raise SystemExit("--train-hist-neg-ratio must be in [0.0, 1.0]")

    if a.smoke:
        a.epochs = 1
        a.max_train_batches = a.max_train_batches or 50
        a.max_eval_events = a.max_eval_events or 2000

    if not a.run_name:
        stem = a.model.lower()
        if a.model == "DASDyGFormer" and a.das_mode != "full":
            stem = f"{stem}_{a.das_mode}"
        elif a.model != "DASDyGFormer" and a.use_static_prior:
            stem = f"{stem}_static_prior"
        if a.use_static_prior:
            if a.static_prior_mode == "prewindow":
                stem = f"{stem}_prewin{int(a.prewindow_fraction * 100)}"
            elif a.static_keep_ratio < 1.0:
                stem = f"{stem}_keep{int(a.static_keep_ratio * 100)}"
        a.run_name = f"{stem}_seed{a.seed}" + ("_smoke" if a.smoke else "")
    return a


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def detect_interaction_types(
    dataset: str,
    edge_ids: np.ndarray,
    edge_raw_features: np.ndarray,
) -> tuple[int, tuple[str, ...]]:
    """Detect whether the dataset has 3-channel one-hot interaction types or a single channel."""
    if edge_raw_features.shape[1] >= 3:
        sample = edge_raw_features[edge_ids[: min(4096, len(edge_ids))], :3]
        if np.all(sample.sum(axis=1) > 0.5) and np.all((sample == 0.0) | (sample == 1.0)):
            names = DATASET_TYPE_NAMES.get(dataset.lower(), INTERACTION_TYPES)
            return len(names), names
    return 1, ("ALL",)


def safe_sigmoid_np(logits: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(logits, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def compute_time_shifts(src: np.ndarray, dst: np.ndarray, ts: np.ndarray) -> tuple[float, float, float, float]:
    """Compute DyGLib TGN time-shift statistics (src/dst mean & std) on train split."""
    last_src: dict[int, float] = {}
    last_dst: dict[int, float] = {}
    src_deltas: list[float] = []
    dst_deltas: list[float] = []
    for u, v, t in zip(src.tolist(), dst.tolist(), ts.tolist()):
        if u in last_src:
            src_deltas.append(t - last_src[u])
        if v in last_dst:
            dst_deltas.append(t - last_dst[v])
        last_src[u] = t
        last_dst[v] = t
    s_mean = float(np.mean(src_deltas)) if src_deltas else 0.0
    s_std = float(np.std(src_deltas)) if src_deltas else 1.0
    d_mean = float(np.mean(dst_deltas)) if dst_deltas else 0.0
    d_std = float(np.std(dst_deltas)) if dst_deltas else 1.0
    return s_mean, max(s_std, 1e-6), d_mean, max(d_std, 1e-6)


def move_memory_backup(backup: Any, to_device: str | Any) -> Any:
    """Recursively move TGN backup_memory_bank tensors between CPU and GPU."""
    import torch
    if isinstance(backup, torch.Tensor):
        return backup.detach().to(to_device).clone()
    if isinstance(backup, tuple):
        return tuple(move_memory_backup(x, to_device) for x in backup)
    if isinstance(backup, list):
        return [move_memory_backup(x, to_device) for x in backup]
    if isinstance(backup, dict):
        return {k: move_memory_backup(v, to_device) for k, v in backup.items()}
    return backup


def detach_tgn_memory_fast(memory_bank: Any, active_src: np.ndarray, active_dst: np.ndarray) -> None:
    """O(batch_size) TGN detach avoiding DyGLib's O(|V|) full-dict Python scan per batch."""
    if hasattr(memory_bank, "node_memories") and hasattr(memory_bank.node_memories, "detach_"):
        memory_bank.node_memories.detach_()
    if hasattr(memory_bank, "node_last_updated_times") and hasattr(memory_bank.node_last_updated_times, "detach_"):
        memory_bank.node_last_updated_times.detach_()
    raw_msgs = getattr(memory_bank, "node_raw_messages", None)
    if isinstance(raw_msgs, dict):
        for nid in np.unique(np.concatenate([active_src, active_dst])).tolist():
            entries = raw_msgs.get(nid)
            if entries:
                last = entries[-1]
                if isinstance(last, tuple) and len(last) == 2 and hasattr(last[0], "detach"):
                    raw_msgs[nid] = [(last[0].detach(), last[1])]
                elif hasattr(last, "detach"):
                    raw_msgs[nid] = [last.detach()]


def sample_epoch_train_negatives(
    train: Any,
    train_dst_pool: np.ndarray,
    train_hist: _EdgeHistory | None,
    hist_ratio: float,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate strictly causal mixed (random + historical) training negatives in O(N)."""
    pos_src = np.asarray(train.src_node_ids, dtype=np.int64)
    pos_dst = np.asarray(train.dst_node_ids, dtype=np.int64)
    pos_ts = np.asarray(train.node_interact_times, dtype=np.float64)
    n = len(pos_src)

    neg_src = pos_src.copy()
    neg_dst = train_dst_pool[rng.randint(0, len(train_dst_pool), size=n)].astype(np.int64, copy=False)

    if hist_ratio <= 0.0 or train_hist is None or len(train_hist.first_time) == 0:
        return neg_src, neg_dst

    # Number of unique directed training edges strictly earlier than each event timestamp.
    p_before = np.searchsorted(train_hist.first_time, pos_ts, side="left")
    use_hist = (rng.random_sample(n) < float(hist_ratio)) & (p_before > 0)
    idx = np.flatnonzero(use_hist)
    if len(idx) == 0:
        return neg_src, neg_dst

    # Vectorized uniform draw in [0, p_before[i]) for each selected event.
    picks = (rng.random_sample(len(idx)) * p_before[idx]).astype(np.int64)
    picks = np.minimum(picks, p_before[idx] - 1)
    h_src = train_hist.src[picks]
    h_dst = train_hist.dst[picks]

    # Resolve rare exact collisions with the current positive edge (u, v).
    coll = (h_src == pos_src[idx]) & (h_dst == pos_dst[idx])
    retries = 0
    while np.any(coll) and retries < 4:
        c_loc = np.flatnonzero(coll)
        c_p = p_before[idx[c_loc]]
        rep = (rng.random_sample(len(c_loc)) * c_p).astype(np.int64)
        rep = np.minimum(rep, c_p - 1)
        h_src[c_loc] = train_hist.src[rep]
        h_dst[c_loc] = train_hist.dst[rep]
        coll = (h_src == pos_src[idx]) & (h_dst == pos_dst[idx])
        retries += 1

    valid = ~coll
    if np.any(valid):
        v_idx = idx[valid]
        neg_src[v_idx] = h_src[valid]
        neg_dst[v_idx] = h_dst[valid]
    return neg_src, neg_dst


def build_lr_lambda(total_steps: int, schedule: str, warmup_ratio: float, min_lr_ratio: float):
    """Per-batch learning rate multiplier (linear warmup + cosine annealing)."""
    total = max(int(total_steps), 1)
    warmup = max(0, int(round(total * float(warmup_ratio))))

    def _lr_mult(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if schedule == "constant":
            return 1.0
        denom = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine

    return _lr_mult


def compute_selection_score(val_res: dict[str, Any], args: argparse.Namespace) -> float:
    if args.selection_metric == "random_ap":
        return float(val_res["random"]["all"]["average_precision"])
    if args.selection_metric == "historical_ap":
        return float(val_res["historical"]["all"]["average_precision"])
    r_ap = float(val_res["random"]["all"]["average_precision"])
    h_ap = float(val_res["historical"]["all"]["average_precision"])
    if args.selection_metric == "mean_ap":
        return 0.5 * (r_ap + h_ap)
    # harmonic_ap: penalizes models that collapse on Historical AP while chasing Random AP.
    return float(2.0 * r_ap * h_ap / max(r_ap + h_ap, 1e-12))


# --------------------------------------------------------------------------- #
def build_static_prior_if_needed(args: argparse.Namespace, splits: Any) -> StaticSocialPrior | None:
    if not args.use_static_prior:
        return None
    if args.static_prior_mode == "prewindow":
        sp = StaticSocialPrior.from_prewindow(splits.train, fraction=args.prewindow_fraction)
        print(f"[setup] built leakage-free pre-window static prior ({sp.source_desc}): {sp.num_edges:,} edges")
        return sp

    sp_path = ROOT / args.static_prior_path
    if not sp_path.is_file():
        raise SystemExit(
            f"Missing static prior file {sp_path.relative_to(ROOT)}. "
            "Run: python scripts/build_static_prior.py"
        )
    sp = StaticSocialPrior.from_npy(sp_path)
    if args.static_keep_ratio < 1.0:
        sp = sp.subsample(args.static_keep_ratio, seed=args.seed)
    print(f"[setup] loaded static follower ties ({sp.source_desc}): {sp.num_edges:,} edges (CPU lookup)")
    return sp


def build_model(
    args: argparse.Namespace,
    S: Any,
    sampler: Any,
    device: Any,
    pair_index: CausalDirectedPairIndex | None = None,
    static_prior: StaticSocialPrior | None = None,
    num_interaction_types: int = 3,
    interaction_type_names: tuple[str, ...] = INTERACTION_TYPES,
):
    import torch.nn as nn
    from models.modules import MergeLayer

    nf, ef = S.node_features, S.edge_features
    d = nf.shape[1]

    if args.model == "GraphMixer":
        from models.GraphMixer import GraphMixer
        backbone = GraphMixer(
            node_raw_features=nf, edge_raw_features=ef, neighbor_sampler=sampler,
            time_feat_dim=args.time_feat_dim, num_tokens=args.num_neighbors,
            num_layers=args.num_layers, dropout=args.dropout, device=str(device),
        )
    elif args.model == "DyGFormer":
        from models.DyGFormer import DyGFormer
        backbone = DyGFormer(
            node_raw_features=nf, edge_raw_features=ef, neighbor_sampler=sampler,
            time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_dim,
            patch_size=args.patch_size, num_layers=args.num_layers, num_heads=args.num_heads,
            dropout=args.dropout, max_input_sequence_length=args.max_seq_len, device=str(device),
        )
    elif args.model == "DASDyGFormer":
        from higgs.das_dygformer import DASDyGFormer
        backbone = DASDyGFormer(
            node_raw_features=nf, edge_raw_features=ef, neighbor_sampler=sampler,
            pair_index=pair_index,
            time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_dim,
            patch_size=args.patch_size, num_layers=args.num_layers, num_heads=args.num_heads,
            dropout=args.dropout, max_input_sequence_length=args.max_seq_len, device=str(device),
            das_mode=args.das_mode, max_events_per_pair=args.max_events_per_pair,
            static_prior=static_prior,
            hierarchical_shrinkage=(not args.no_hierarchical_shrinkage),
            shrinkage_weight=args.shrinkage_weight,
            max_attn_bias=(args.max_attn_bias if args.max_attn_bias > 0 else None),
            use_bidirectional_neighbor_bias=(not args.no_bidir_neighbor_bias),
            use_cold_pair_signals=(not args.no_cold_pair_signals),
            num_interaction_types=num_interaction_types,
            interaction_type_names=interaction_type_names,
        )
    elif args.model == "TGN":
        from models.MemoryModel import MemoryModel
        s_mean, s_std, d_mean, d_std = compute_time_shifts(
            S.train.src_node_ids, S.train.dst_node_ids, S.train.node_interact_times
        )
        backbone = MemoryModel(
            node_raw_features=nf, edge_raw_features=ef, neighbor_sampler=sampler,
            time_feat_dim=args.time_feat_dim, model_name="TGN",
            num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
            src_node_mean_time_shift=s_mean, src_node_std_time_shift=s_std,
            dst_node_mean_time_shift_dst=d_mean, dst_node_std_time_shift=d_std,
            device=str(device),
        )
    elif args.model == "StaticGAT":
        from higgs.static_gat import StaticGATBackbone, build_static_train_graph
        feats, nbrs, mask = build_static_train_graph(
            S.train, ef, num_nodes_with_pad=nf.shape[0],
            max_neighbors=args.gat_max_neighbors, seed=args.seed,
        )
        backbone = StaticGATBackbone(
            node_static_features=feats, static_nbrs=nbrs, static_mask=mask,
            out_dim=d, hidden_dim=args.gat_hidden_dim, num_heads=args.gat_heads,
            dropout=args.dropout, device=str(device),
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    # Fair Late-Fusion wrapper for DyGFormer / GraphMixer when --use-static-prior is active.
    if args.use_static_prior and args.model in ("DyGFormer", "GraphMixer"):
        from higgs.static_prior_wrappers import wrap_model_with_static_prior
        return wrap_model_with_static_prior(
            backbone=backbone,
            embed_dim=d,
            static_prior=static_prior,
            fusion_mode=args.static_fusion_mode,
            dropout=args.dropout,
        ).to(device)

    predictor = MergeLayer(input_dim1=d, input_dim2=d, hidden_dim=d, output_dim=1)
    return nn.Sequential(backbone, predictor).to(device)


def set_context(model, model_name: str, sampler, pair_index=None) -> None:
    model[0].set_neighbor_sampler(sampler)
    if model_name == "DASDyGFormer" and pair_index is not None:
        model[0].set_pair_index(pair_index)


def embed_stateless(args, backbone, src, dst, ts):
    if args.model == "GraphMixer":
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=ts,
            num_neighbors=args.num_neighbors, time_gap=args.time_gap,
        )
    return backbone.compute_src_dst_node_temporal_embeddings(
        src_node_ids=src, dst_node_ids=dst, node_interact_times=ts
    )


def score_logits_stateless(args, model, src, dst, ts):
    s, d = embed_stateless(args, model[0], src, dst, ts)
    return model[1](input_1=s, input_2=d).squeeze(-1)


def score_tgn_batch_logits(args, model, src, dst, neg_src, neg_dst, ts, edge_ids):
    """TGN causal scoring returning raw logits: negatives FIRST, positives SECOND."""
    neg_s, neg_d = model[0].compute_src_dst_node_temporal_embeddings(
        src_node_ids=neg_src, dst_node_ids=neg_dst, node_interact_times=ts,
        edge_ids=None, edges_are_positive=False, num_neighbors=args.num_neighbors,
    )
    pos_s, pos_d = model[0].compute_src_dst_node_temporal_embeddings(
        src_node_ids=src, dst_node_ids=dst, node_interact_times=ts,
        edge_ids=edge_ids, edges_are_positive=True, num_neighbors=args.num_neighbors,
    )
    pos_l = model[1](input_1=pos_s, input_2=pos_d).squeeze(-1)
    neg_l = model[1](input_1=neg_s, input_2=neg_d).squeeze(-1)
    return pos_l, neg_l


# --------------------------------------------------------------------------- #
def evaluate_binary(
    args, model, eval_sampler, eval_pair_index, data, new_node_mask, neg, device,
    limit=None, tgn_init_backup=None,
    warm_pair_mask: np.ndarray | None = None,
    interaction_types: np.ndarray | None = None,
    type_names: tuple[str, ...] | None = None,
    cached_pos_logits: np.ndarray | None = None,
) -> tuple[dict[str, Any], Any, np.ndarray]:
    """Pooled 1-vs-1 AP/AUC/BCE + stratified RT/RE/MT, warm/cold, and logit auditing."""
    import torch

    set_context(model, args.model, eval_sampler, eval_pair_index)
    if args.model == "TGN" and tgn_init_backup is not None:
        model[0].memory_bank.reload_memory_bank(move_memory_backup(tgn_init_backup, device))
    model.eval()

    n = len(data.src_node_ids) if limit is None else min(limit, len(data.src_node_ids))
    use_cached_pos = (args.model != "TGN") and (cached_pos_logits is not None) and (len(cached_pos_logits) >= n)
    pos_l = cached_pos_logits[:n].copy() if use_cached_pos else np.empty(n, dtype=np.float64)
    neg_l = np.empty(n, dtype=np.float64)
    t0 = time.perf_counter()

    with torch.no_grad():
        for a in range(0, n, args.eval_batch_size):
            b = min(a + args.eval_batch_size, n)
            src = data.src_node_ids[a:b]
            dst = data.dst_node_ids[a:b]
            ts = data.node_interact_times[a:b]
            ns = neg.neg_src[a:b]
            nd = neg.neg_dst[a:b]
            if args.model == "TGN":
                pl, nl = score_tgn_batch_logits(args, model, src, dst, ns, nd, ts, data.edge_ids[a:b])
                pos_l[a:b] = pl.cpu().numpy()
                neg_l[a:b] = nl.cpu().numpy()
            else:
                if not use_cached_pos:
                    pos_l[a:b] = score_logits_stateless(args, model, src, dst, ts).cpu().numpy()
                neg_l[a:b] = score_logits_stateless(args, model, ns, nd, ts).cpu().numpy()

    end_backup = None
    if args.model == "TGN":
        end_backup = move_memory_backup(model[0].memory_bank.backup_memory_bank(), "cpu")

    pos_p = safe_sigmoid_np(pos_l)
    neg_p = safe_sigmoid_np(neg_l)
    res = stratified_binary_metrics(
        pos_prob=pos_p,
        neg_prob=neg_p,
        new_node_mask=new_node_mask[:n],
        warm_pair_mask=(None if warm_pair_mask is None else warm_pair_mask[:n]),
        interaction_types=(None if interaction_types is None else interaction_types[:n]),
        type_names=type_names,
        pos_logits=pos_l,
        neg_logits=neg_l,
    )
    res["seconds"] = time.perf_counter() - t0
    return res, end_backup, pos_l


def evaluate_ranking(
    args, model, eval_sampler, eval_pair_index, data, new_node_mask, rank_neg, device,
    tgn_init_backup=None,
    warm_pair_mask: np.ndarray | None = None,
    interaction_types: np.ndarray | None = None,
    type_names: tuple[str, ...] | None = None,
    cached_pos_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fixed K-negative ranking evaluation on raw logits (avoids sigmoid saturation ties)."""
    import torch

    set_context(model, args.model, eval_sampler, eval_pair_index)
    model.eval()
    n_total = len(data.src_node_ids)
    sel_idx = select_eval_indices(n_total, args.ranking_max_events)
    sel_set = set(sel_idx.tolist())
    k = rank_neg.neg_dst.shape[1]
    n_sel = len(sel_idx)

    pos_scores = np.empty(n_sel, dtype=np.float64)
    neg_scores = np.empty((n_sel, k), dtype=np.float64)
    t0 = time.perf_counter()

    if args.model == "TGN":
        if tgn_init_backup is not None:
            model[0].memory_bank.reload_memory_bank(move_memory_backup(tgn_init_backup, device))
        out_pos = 0
        with torch.no_grad():
            for a in range(0, n_total, args.eval_batch_size):
                b = min(a + args.eval_batch_size, n_total)
                local_sel = [i for i in range(a, b) if i in sel_set]
                if local_sel:
                    l_arr = np.asarray(local_sel, dtype=np.int64)
                    q_src = np.repeat(data.src_node_ids[l_arr], k)
                    q_dst = rank_neg.neg_dst[l_arr].reshape(-1)
                    q_ts = np.repeat(data.node_interact_times[l_arr], k)
                    flat_scores = np.empty(len(q_src), dtype=np.float64)
                    for na in range(0, len(q_src), args.eval_batch_size):
                        nb = min(na + args.eval_batch_size, len(q_src))
                        ns_e, nd_e = model[0].compute_src_dst_node_temporal_embeddings(
                            src_node_ids=q_src[na:nb], dst_node_ids=q_dst[na:nb],
                            node_interact_times=q_ts[na:nb], edge_ids=None,
                            edges_are_positive=False, num_neighbors=args.num_neighbors,
                        )
                        flat_scores[na:nb] = model[1](input_1=ns_e, input_2=nd_e).squeeze(-1).cpu().numpy()
                    neg_scores[out_pos:out_pos + len(l_arr)] = flat_scores.reshape(len(l_arr), k)

                ps_e, pd_e = model[0].compute_src_dst_node_temporal_embeddings(
                    src_node_ids=data.src_node_ids[a:b], dst_node_ids=data.dst_node_ids[a:b],
                    node_interact_times=data.node_interact_times[a:b],
                    edge_ids=data.edge_ids[a:b], edges_are_positive=True,
                    num_neighbors=args.num_neighbors,
                )
                if local_sel:
                    batch_l = model[1](input_1=ps_e, input_2=pd_e).squeeze(-1).cpu().numpy()
                    offsets = np.asarray(local_sel, dtype=np.int64) - a
                    pos_scores[out_pos:out_pos + len(local_sel)] = batch_l[offsets]
                    out_pos += len(local_sel)
    else:
        src_sel = data.src_node_ids[sel_idx]
        dst_sel = data.dst_node_ids[sel_idx]
        ts_sel = data.node_interact_times[sel_idx]
        neg_sel = rank_neg.neg_dst[sel_idx]

        with torch.no_grad():
            if cached_pos_logits is not None and len(cached_pos_logits) >= n_total:
                pos_scores[:] = cached_pos_logits[sel_idx]
            else:
                for a in range(0, n_sel, args.eval_batch_size):
                    b = min(a + args.eval_batch_size, n_sel)
                    pos_scores[a:b] = score_logits_stateless(
                        args, model, src_sel[a:b], dst_sel[a:b], ts_sel[a:b]
                    ).cpu().numpy()

            flat_src = np.repeat(src_sel, k)
            flat_dst = neg_sel.reshape(-1)
            flat_ts = np.repeat(ts_sel, k)
            flat_neg = np.empty(len(flat_src), dtype=np.float64)
            for a in range(0, len(flat_src), args.eval_batch_size):
                b = min(a + args.eval_batch_size, len(flat_src))
                flat_neg[a:b] = score_logits_stateless(
                    args, model, flat_src[a:b], flat_dst[a:b], flat_ts[a:b]
                ).cpu().numpy()
            neg_scores = flat_neg.reshape(n_sel, k)

    res = stratified_ranking_metrics(
        pos_scores=pos_scores,
        neg_scores=neg_scores,
        new_node_mask=new_node_mask[sel_idx],
        warm_pair_mask=(None if warm_pair_mask is None else warm_pair_mask[sel_idx]),
        interaction_types=(None if interaction_types is None else interaction_types[sel_idx]),
        type_names=type_names,
    )
    res["evaluated_queries"] = int(n_sel)
    res["total_split_events"] = int(n_total)
    res["seconds"] = time.perf_counter() - t0
    return res


def benchmark_inference_latency(
    args, model, eval_sampler, eval_pair_index, data, device,
    tgn_init_backup=None, batch_size: int = 512, num_warmup: int = 3, num_iters: int = 10,
) -> dict[str, Any]:
    """Measure inference latency (ms per 512 pairs) and peak eval VRAM."""
    import torch

    set_context(model, args.model, eval_sampler, eval_pair_index)
    model.eval()
    bs = min(int(batch_size), len(data.src_node_ids))
    src = data.src_node_ids[:bs]
    dst = data.dst_node_ids[:bs]
    ts = data.node_interact_times[:bs]

    if args.model == "TGN" and tgn_init_backup is not None:
        model[0].memory_bank.reload_memory_bank(move_memory_backup(tgn_init_backup, device))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    timings_ms: list[float] = []
    with torch.no_grad():
        for i in range(num_warmup + num_iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if args.model == "TGN":
                ns_e, nd_e = model[0].compute_src_dst_node_temporal_embeddings(
                    src_node_ids=src, dst_node_ids=dst, node_interact_times=ts,
                    edge_ids=None, edges_are_positive=False, num_neighbors=args.num_neighbors,
                )
                _ = model[1](input_1=ns_e, input_2=nd_e)
            else:
                _ = score_logits_stateless(args, model, src, dst, ts)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if i >= num_warmup:
                timings_ms.append(dt_ms)

    mean_ms = float(np.mean(timings_ms))
    return {
        "batch_size": int(bs),
        "mean_ms": mean_ms,
        "std_ms": float(np.std(timings_ms)),
        "ms_per_512_pairs": float(mean_ms * (512.0 / max(bs, 1))),
        "eval_peak_vram_gib": (
            float(torch.cuda.max_memory_allocated(device) / 2**30)
            if device.type == "cuda"
            else None
        ),
    }


def load_split_negatives(args, data, split: str, strategy: str, required: bool = True):
    fp = positives_fingerprint(data.src_node_ids, data.dst_node_ids, data.node_interact_times, data.edge_ids)
    path = negative_path(ROOT / args.negatives_dir, split, strategy, DEFAULT_SEEDS[split])
    if not path.exists():
        if not required:
            print(f"[warn] Skipping missing negative file: {path.relative_to(ROOT)}")
            return None
        raise SystemExit(
            f"Missing {path.relative_to(ROOT)}. "
            f"Run: python scripts/make_higgs_negatives.py --dataset {args.dataset}"
        )
    return load_negatives(path, fp)


# --------------------------------------------------------------------------- #
def main() -> int:
    args = parse_args()
    import torch
    import torch.nn as nn
    from utils.utils import set_random_seed

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    out_dir = ROOT / args.out_root / args.run_name
    ckpt_dir = ROOT / args.ckpt_root / args.run_name
    log_path, ckpt_path = out_dir / "train_log.json", ckpt_dir / "best.pt"
    test_path = out_dir / "test_report.json"

    resume_for_test = args.eval_test and ckpt_path.exists() and log_path.exists()
    if not resume_for_test and (log_path.exists() or ckpt_path.exists()):
        raise FileExistsError(
            f"Run '{args.run_name}' already exists; choose another --run-name "
            f"(or pass --eval-test to only test its best checkpoint)."
        )
    if args.eval_test and test_path.exists():
        raise FileExistsError(f"{test_path} exists; the test set is evaluated once per run.")

    set_random_seed(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    shuffle_train = (not args.no_shuffle_train) and (args.model != "TGN")
    print(
        f"[setup] dataset={args.dataset} model={args.model} "
        f"das_mode={args.das_mode if args.model == 'DASDyGFormer' else '-'} "
        f"static_prior={args.use_static_prior}({args.static_prior_mode}) "
        f"hist_neg={args.train_hist_neg_ratio:.2f} shuffle={shuffle_train} "
        f"sel={args.selection_metric} seed={args.seed} device={device} run={args.run_name}"
    )

    S = load_higgs_splits(args.dataset)
    train, val = S.train, S.val
    num_types, type_names = detect_interaction_types(args.dataset, S.full.edge_ids, S.edge_features)

    # Ensure every validation strategy required by selection-metric is loaded.
    req_val_strats = [args.val_strategy, *args.extra_val_strategies]
    if args.selection_metric in ("harmonic_ap", "mean_ap"):
        req_val_strats.extend(["random", "historical"])
    elif args.selection_metric == "random_ap":
        req_val_strats.append("random")
    elif args.selection_metric == "historical_ap":
        req_val_strats.append("historical")

    val_negs = {}
    for s in dict.fromkeys(req_val_strats):
        ng = load_split_negatives(args, val, "val", s, required=(s in ("random", "historical", args.val_strategy)))
        if ng is not None:
            val_negs[s] = ng

    train_sampler = None
    full_sampler = None
    if args.model != "StaticGAT":
        print("[setup] building neighbour samplers (train-only and full stream)...")
        train_sampler = build_self_loop_safe_sampler(train, args.seed)
        full_sampler = build_self_loop_safe_sampler(S.full, args.seed)

    # Always build full_pair_index when --eval-test is set (for Warm/Cold pair stratification across ALL models).
    train_pair_index = None
    full_pair_index = None
    if args.model == "DASDyGFormer":
        print(f"[setup] building strictly causal pair-history indices (num_types={num_types}: {type_names})...")
        train_pair_index = CausalDirectedPairIndex.from_data(train, S.edge_features, num_types=num_types)
        full_pair_index = CausalDirectedPairIndex.from_data(S.full, S.edge_features, num_types=num_types)
    elif args.eval_test:
        full_pair_index = CausalDirectedPairIndex.from_data(S.full, S.edge_features, num_types=num_types)

    static_prior = build_static_prior_if_needed(args, S)

    model = build_model(
        args, S, train_sampler, device,
        pair_index=train_pair_index,
        static_prior=static_prior,
        num_interaction_types=num_types,
        interaction_type_names=type_names,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[setup] trainable parameters: {n_params:,}")

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "host": platform.node(),
    }

    if resume_for_test:
        log = json.loads(log_path.read_text(encoding="utf-8"))
        print(f"[resume] loaded existing training log for '{args.run_name}' (best epoch {log.get('best_epoch')})")
    else:
        log: dict[str, Any] = {
            "run_name": args.run_name,
            "config": vars(args),
            "environment": env,
            "protocol": {
                "selection_metric": args.selection_metric,
                "metrics": "pooled over split",
                "negatives_dir": args.negatives_dir,
                "train_hist_neg_ratio": float(args.train_hist_neg_ratio),
                "shuffle_train": bool(shuffle_train),
                "lr_schedule": args.lr_schedule,
                "warmup_ratio": float(args.warmup_ratio),
                "num_interaction_types": int(num_types),
                "interaction_type_names": list(type_names),
            },
            "trainable_parameters": n_params,
            "epochs": [],
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        train_dst_pool = np.unique(train.dst_node_ids)
        train_hist = (
            _EdgeHistory(train.src_node_ids, train.dst_node_ids, train.node_interact_times)
            if args.train_hist_neg_ratio > 0.0
            else None
        )

        n_train = len(train.src_node_ids)
        n_batches = -(-n_train // args.batch_size)
        if args.max_train_batches:
            n_batches = min(n_batches, args.max_train_batches)

        total_steps = max(1, args.epochs * n_batches)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=build_lr_lambda(total_steps, args.lr_schedule, args.warmup_ratio, args.min_lr_ratio),
        )

        best_score, best_val_ap, best_epoch, bad = -1.0, -1.0, -1, 0

        for epoch in range(1, args.epochs + 1):
            set_context(model, args.model, train_sampler, train_pair_index)
            if args.model == "TGN":
                model[0].memory_bank.__init_memory_bank__()
            model.train()

            rng = np.random.RandomState(args.seed * 1000 + epoch)
            epoch_neg_src, epoch_neg_dst = sample_epoch_train_negatives(
                train, train_dst_pool, train_hist, args.train_hist_neg_ratio, rng
            )
            if shuffle_train:
                order = rng.permutation(n_train)
            else:
                order = np.arange(n_train, dtype=np.int64)

            bce_losses: list[float] = []
            reg_losses: list[float] = []
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            for bi in range(n_batches):
                a = bi * args.batch_size
                b = min((bi + 1) * args.batch_size, n_train)
                b_idx = order[a:b]
                src = train.src_node_ids[b_idx]
                dst = train.dst_node_ids[b_idx]
                ts = train.node_interact_times[b_idx]
                ns = epoch_neg_src[b_idx]
                nd = epoch_neg_dst[b_idx]

                optimizer.zero_grad(set_to_none=True)
                try:
                    if args.model == "TGN":
                        pos_l, neg_l = score_tgn_batch_logits(
                            args, model, src, dst, ns, nd, ts, train.edge_ids[b_idx]
                        )
                    else:
                        pos_l = score_logits_stateless(args, model, src, dst, ts)
                        neg_l = score_logits_stateless(args, model, ns, nd, ts)
                    bce = loss_fn(
                        torch.cat([pos_l, neg_l]),
                        torch.cat([torch.ones_like(pos_l), torch.zeros_like(neg_l)]),
                    )
                    reg = model[0].regularization_loss() if hasattr(model[0], "regularization_loss") else None
                    loss = bce if reg is None else (bce + reg)
                except torch.cuda.OutOfMemoryError:
                    raise SystemExit(
                        f"CUDA OOM at batch size {args.batch_size}; retry with --batch-size "
                        f"{max(1, args.batch_size // 2)} (record the change)."
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch} batch {bi}")

                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()

                if args.model == "TGN":
                    detach_tgn_memory_fast(model[0].memory_bank, src, dst)

                bce_losses.append(float(bce.item()))
                reg_losses.append(0.0 if reg is None else float(reg.item()))
                if bi % 200 == 0:
                    cur_lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"  epoch {epoch} batch {bi:>5}/{n_batches} "
                        f"bce={bce_losses[-1]:.4f} reg={reg_losses[-1]:.5f} lr={cur_lr:.2e}",
                        flush=True,
                    )

            train_sec = time.perf_counter() - t0
            tgn_train_backup = None
            if args.model == "TGN":
                tgn_train_backup = move_memory_backup(model[0].memory_bank.backup_memory_bank(), "cpu")

            val_res: dict[str, Any] = {}
            tgn_val_backup = None
            cached_val_pos_l = None
            for s_idx, (strat, ng) in enumerate(val_negs.items()):
                v_out, end_bak, pos_l_out = evaluate_binary(
                    args, model, full_sampler, full_pair_index, val, S.val_new_node_mask,
                    ng, device, limit=args.max_eval_events, tgn_init_backup=tgn_train_backup,
                    cached_pos_logits=cached_val_pos_l,
                )
                if args.model != "TGN" and cached_val_pos_l is None:
                    cached_val_pos_l = pos_l_out
                val_res[strat] = v_out
                if s_idx == 0:
                    tgn_val_backup = end_bak

            sel_score = compute_selection_score(val_res, args)
            rand_val_ap = float(val_res.get("random", val_res[args.val_strategy])["all"]["average_precision"])
            improved = sel_score > best_score
            das_snapshot = (
                model[0].export_interpretable_params()
                if args.model == "DASDyGFormer"
                else None
            )
            fusion_snapshot = (
                model[1].export_interpretable_params()
                if hasattr(model[1], "export_interpretable_params")
                else None
            )

            if improved:
                best_score, best_val_ap, best_epoch, bad = sel_score, rand_val_ap, epoch, 0
                payload: dict[str, Any] = {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "config": vars(args),
                    "val": val_res,
                    "selection_score": sel_score,
                }
                if das_snapshot is not None:
                    payload["das_params"] = das_snapshot
                if fusion_snapshot is not None:
                    payload["static_fusion_params"] = fusion_snapshot
                if tgn_val_backup is not None:
                    payload["tgn_val_memory_backup"] = tgn_val_backup
                tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
                torch.save(payload, tmp_ckpt)
                os.replace(tmp_ckpt, ckpt_path)
            else:
                bad += 1

            rec: dict[str, Any] = {
                "epoch": epoch,
                "train_mean_bce": float(np.mean(bce_losses)),
                "train_mean_reg": float(np.mean(reg_losses)),
                "train_batches": len(bce_losses),
                "train_seconds": train_sec,
                "lr_end": float(optimizer.param_groups[0]["lr"]),
                "selection_score": float(sel_score),
                "val": val_res,
                "improved": improved,
                "peak_vram_gib": (
                    torch.cuda.max_memory_allocated(device) / 2**30
                    if device.type == "cuda"
                    else None
                ),
            }
            if das_snapshot is not None:
                rec["das_params"] = das_snapshot
            if fusion_snapshot is not None:
                rec["static_fusion_params"] = fusion_snapshot
            log["epochs"].append(rec)
            log.update(
                best_epoch=best_epoch,
                best_val_ap=best_val_ap,
                best_selection_score=best_score,
            )
            log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

            v_rand = val_res.get("random", val_res[args.val_strategy])
            extra_parts = []
            for st in ("historical", "inductive"):
                if st in val_res:
                    extra_parts.append(
                        f"{st[:4]}_AP={val_res[st]['all']['average_precision']:.4f} "
                        f"(AUC={val_res[st]['all']['roc_auc']:.4f})"
                    )
            extra_str = (" | " + " | ".join(extra_parts)) if extra_parts else ""
            print(
                f"[epoch {epoch}] bce={rec['train_mean_bce']:.4f} ({train_sec:.0f}s) | "
                f"val rand AP={v_rand['all']['average_precision']:.4f} "
                f"trans={v_rand.get('transductive', {}).get('average_precision', float('nan')):.4f} "
                f"new={v_rand.get('new_node', {}).get('average_precision', float('nan')):.4f} "
                f"AUC={v_rand['all']['roc_auc']:.4f}{extra_str} | "
                f"sel({args.selection_metric})={sel_score:.4f} "
                f"{'*best*' if improved else f'(no gain {bad}/{args.patience})'}",
                flush=True,
            )
            if bad >= args.patience:
                print(f"[stop] early stopping at epoch {epoch}; best epoch {best_epoch}")
                break

        log["finished"] = True
        log["efficiency_train"] = {
            "trainable_parameters": int(n_params),
            "epochs_run": int(len(log["epochs"])),
            "mean_epoch_seconds": float(np.mean([e["train_seconds"] for e in log["epochs"]])),
            "total_train_seconds": float(sum(e["train_seconds"] for e in log["epochs"])),
            "peak_train_vram_gib": (
                max((e["peak_vram_gib"] for e in log["epochs"] if e["peak_vram_gib"] is not None), default=None)
            ),
        }
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(
            f"[done] best epoch {best_epoch}, sel={best_score:.4f}, val rand AP={best_val_ap:.4f} "
            f"-> {ckpt_path.relative_to(ROOT)}"
        )

    if args.eval_test:
        if args.smoke:
            raise SystemExit("--eval-test is not allowed with --smoke")
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        tgn_val_backup = state.get("tgn_val_memory_backup")
        test = S.test
        test_fp = positives_fingerprint(
            test.src_node_ids, test.dst_node_ids, test.node_interact_times, test.edge_ids
        )

        # Precompute Warm/Cold pair mask and interaction types on test split.
        _, _, warm_mk = full_pair_index.query_pairs(
            test.src_node_ids, test.dst_node_ids, test.node_interact_times, max_events_per_pair=1
        )
        test_warm_mask = warm_mk[:, 0]
        test_types = decode_interaction_types(test.edge_ids, S.edge_features, num_types=num_types)

        rep: dict[str, Any] = {
            "run_name": args.run_name,
            "dataset": args.dataset,
            "model": args.model,
            "das_mode": args.das_mode if args.model == "DASDyGFormer" else None,
            "use_static_prior": bool(args.use_static_prior),
            "static_prior_source": (static_prior.source_desc if static_prior is not None else None),
            "static_prior_num_edges": (static_prior.num_edges if static_prior is not None else None),
            "train_hist_neg_ratio": float(args.train_hist_neg_ratio),
            "selection_metric": args.selection_metric,
            "seed": int(args.seed),
            "checkpoint": str(ckpt_path.relative_to(ROOT)),
            "best_epoch": int(state["epoch"]),
            "test_events": int(len(test.src_node_ids)),
            "warm_pair_events": int(test_warm_mask.sum()),
            "cold_pair_events": int((~test_warm_mask).sum()),
            "environment": env,
            "results": {},
            "ranking_results": {},
        }
        if args.model == "DASDyGFormer":
            rep["das_params"] = model[0].export_interpretable_params()
        if hasattr(model[1], "export_interpretable_params"):
            rep["static_fusion_params"] = model[1].export_interpretable_params()

        hist_neg_for_diag = None
        cached_test_pos_l = None
        for strategy in args.test_strategies:
            ng = load_split_negatives(
                args, test, "test", strategy, required=(strategy in ("random", "historical"))
            )
            if ng is None:
                continue
            if strategy == "historical":
                hist_neg_for_diag = ng

            r, _, pos_l_out = evaluate_binary(
                args, model, full_sampler, full_pair_index, test, S.test_new_node_mask,
                ng, device, tgn_init_backup=tgn_val_backup,
                warm_pair_mask=test_warm_mask,
                interaction_types=test_types,
                type_names=type_names,
                cached_pos_logits=cached_test_pos_l,
            )
            if args.model != "TGN" and cached_test_pos_l is None:
                cached_test_pos_l = pos_l_out
            rep["results"][strategy] = r
            inv_rate = r["score_distribution"]["paired_inversion_rate"]
            print(
                f"[test/{strategy}] AP all={r['all']['average_precision']:.4f} "
                f"trans={r['transductive']['average_precision']:.4f} "
                f"new={r['new_node']['average_precision']:.4f} "
                f"AUC={r['all']['roc_auc']:.4f} inv={inv_rate:.3f}"
            )

            if not args.skip_ranking:
                rpath = ranking_negative_path(
                    ROOT / args.negatives_dir, "test", strategy,
                    args.ranking_num_negatives, DEFAULT_SEEDS["test"],
                )
                if rpath.exists():
                    rng_obj = load_ranking_negatives(rpath, test_fp)
                    rr = evaluate_ranking(
                        args, model, full_sampler, full_pair_index, test, S.test_new_node_mask,
                        rng_obj, device, tgn_init_backup=tgn_val_backup,
                        warm_pair_mask=test_warm_mask,
                        interaction_types=test_types,
                        type_names=type_names,
                        cached_pos_logits=cached_test_pos_l,
                    )
                    rep["ranking_results"][strategy] = rr
                    print(
                        f"[rank/{strategy}] MRR all={rr['all']['mrr']:.4f} "
                        f"trans={rr['transductive']['mrr']:.4f} new={rr['new_node']['mrr']:.4f} | "
                        f"Hits@10 all={rr['all']['hits@10']:.4f} "
                        f"trans={rr['transductive']['hits@10']:.4f} new={rr['new_node']['hits@10']:.4f}"
                    )
                else:
                    print(
                        f"[warn] Ranking candidate file missing: {rpath.relative_to(ROOT)} "
                        f"(run scripts/make_ranking_negatives.py --dataset {args.dataset})"
                    )

        # Attention entropy & bias-coverage diagnostics for DASDyGFormer.
        if args.model == "DASDyGFormer":
            set_context(model, args.model, full_sampler, full_pair_index)
            diag_idx = select_eval_indices(len(test.src_node_ids), 512)
            diag_out: dict[str, Any] = {
                "positive": model[0].extract_attention_diagnostics(
                    test.src_node_ids[diag_idx],
                    test.dst_node_ids[diag_idx],
                    test.node_interact_times[diag_idx],
                )
            }
            if hist_neg_for_diag is not None:
                diag_out["historical_negative"] = model[0].extract_attention_diagnostics(
                    hist_neg_for_diag.neg_src[diag_idx],
                    hist_neg_for_diag.neg_dst[diag_idx],
                    test.node_interact_times[diag_idx],
                )
            rep["attention_diagnostics"] = diag_out

        # Efficiency & latency benchmark.
        eff: dict[str, Any] = {
            "trainable_parameters": int(n_params),
            **(log.get("efficiency_train", {})),
        }
        if not args.skip_latency_bench:
            eff["inference_latency"] = benchmark_inference_latency(
                args, model, full_sampler, full_pair_index, test, device,
                tgn_init_backup=tgn_val_backup,
            )
            print(
                f"[efficiency] params={n_params:,} | "
                f"infer={eff['inference_latency']['ms_per_512_pairs']:.1f} ms / 512 pairs"
            )
        rep["efficiency"] = eff

        tmp_test = test_path.with_suffix(".json.tmp")
        tmp_test.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        os.replace(tmp_test, test_path)
        print(f"[test] report -> {test_path.relative_to(ROOT)}")

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
