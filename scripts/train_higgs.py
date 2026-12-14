#!/usr/bin/env python3
"""Unified Higgs trainer & evaluator for all baselines, DAS-DyGFormer, and ablations.

Supported models:
  * DyGFormer    : primary temporal baseline (Ablation A1: gamma = 0)
  * GraphMixer   : MLP-Mixer temporal baseline
  * TGN          : stateful memory-bank temporal baseline (DyGLib MemoryModel)
  * StaticGAT    : non-temporal 2-layer multi-head GAT lower bound (train-only static graph)
  * DASDyGFormer : proposed Dynamic Attention Steering DyGFormer, with modes:
                     --das-mode full         (full multi-channel RT/RE/MT + decay + steering)
                     --das-mode untyped      (Ablation A2: shared lambda and uniform w)
                     --das-mode no_decay     (Ablation A3: lambda_r = 0, no forgetting)
                     --das-mode static_prior (Ablation A4: full DAS + static follower prior s_uv)

Protocol (zero-leakage chronological evaluation):
  * Chronological training on DyGLib train split with train-only neighbor/pair history
  * Fresh random training negatives every epoch, seeded by (seed, epoch)
  * Validation EVERY epoch on fixed saved negatives (outputs/higgs/negatives/),
    pooled AP/AUC/BCE on all / transductive / new-node subsets
  * Model selection + early stopping on pooled validation AP (all events)
  * Test split is NEVER touched unless --eval-test is passed; evaluates best.pt ONCE
    under both random & historical negatives for AP, ROC-AUC, BCE, MRR, and Hits@10,
    and refuses to overwrite an existing test_report.json.

Backward compatible with existing checkpoints (e.g., dygformer_seed0_v2):
  python scripts/train_higgs.py --model DyGFormer --seed 0 --run-name dygformer_seed0_v2 --eval-test
"""
from __future__ import annotations

import argparse
import gc
import json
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

from higgs.eval_protocol import (  # noqa: E402
    DEFAULT_SEEDS,
    load_negatives,
    negative_path,
    pooled_metrics,
    positives_fingerprint,
)
from higgs.ranking_metrics import (  # noqa: E402
    compute_ranking_metrics,
    load_ranking_negatives,
    ranking_negative_path,
    select_eval_indices,
)
from higgs.splits import build_self_loop_safe_sampler, load_higgs_splits  # noqa: E402

ALL_MODELS = ("GraphMixer", "DyGFormer", "TGN", "StaticGAT", "DASDyGFormer")
DAS_MODES = ("full", "untyped", "no_decay", "static_prior")


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=ALL_MODELS)
    p.add_argument("--dataset", default="higgs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=200, help="DyGLib default 200")
    p.add_argument("--eval-batch-size", type=int, default=200)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=0.0,
                   help="Optional max gradient norm (e.g. 1.0 to stabilize cold-start epoch boundaries).")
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
    # DASDyGFormer specific
    p.add_argument("--das-mode", default="full", choices=DAS_MODES,
                   help="DAS variant: full, untyped (A2), no_decay (A3), static_prior (A4).")
    p.add_argument("--max-events-per-pair", type=int, default=16,
                   help="Max strictly-earlier directed events retained per pair for causal memory.")
    p.add_argument("--static-prior-path", default="processed_data/higgs/static_social_keys.npy",
                   help="Path to sorted int64 static follower keys (used only for --das-mode static_prior).")
    # StaticGAT specific
    p.add_argument("--gat-hidden-dim", type=int, default=128)
    p.add_argument("--gat-heads", type=int, default=4)
    p.add_argument("--gat-max-neighbors", type=int, default=20)
    # Protocol
    p.add_argument("--val-strategy", default="random", choices=["random", "historical"],
                   help="Negatives used for validation model selection.")
    p.add_argument("--extra-val-strategies", nargs="*", default=[],
                   help="Additional validation negative strategies to log each epoch (not used for selection).")
    p.add_argument("--eval-test", action="store_true",
                   help="Evaluate best checkpoint on held-out test split once.")
    p.add_argument("--test-strategies", nargs="+", default=["random", "historical"])
    p.add_argument("--ranking-num-negatives", type=int, default=50,
                   help="K negatives per query for MRR / Hits@10 (must match make_ranking_negatives.py).")
    p.add_argument("--ranking-max-events", type=int, default=10000,
                   help="Max stratified chronological test queries for ranking eval (0 = all 84,460).")
    p.add_argument("--skip-ranking", action="store_true",
                   help="Skip MRR/Hits@10 ranking evaluation during --eval-test.")
    p.add_argument("--device", default=None, help="default: cuda:0 if available else cpu")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-root", default="outputs/higgs/runs")
    p.add_argument("--ckpt-root", default="checkpoints/higgs/runs")
    p.add_argument("--negatives-dir", default="outputs/higgs/negatives")
    p.add_argument("--smoke", action="store_true",
                   help="50 train batches, 2000 val events, 1 epoch; output goes to *_smoke")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-eval-events", type=int, default=None)
    a = p.parse_args()
    if a.smoke:
        a.epochs = 1
        a.max_train_batches = a.max_train_batches or 50
        a.max_eval_events = a.max_eval_events or 2000
    if not a.run_name:
        stem = a.model.lower()
        if a.model == "DASDyGFormer" and a.das_mode != "full":
            stem = f"{stem}_{a.das_mode}"
        a.run_name = f"{stem}_seed{a.seed}" + ("_smoke" if a.smoke else "")
    return a


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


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


# --------------------------------------------------------------------------- #
def build_model(args, S, sampler, device, pair_index=None, static_prior=None):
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


def score_stateless(args, model, src, dst, ts):
    s, d = embed_stateless(args, model[0], src, dst, ts)
    return model[1](input_1=s, input_2=d).squeeze(-1).sigmoid()


def score_tgn_batch(args, model, src, dst, neg_src, neg_dst, ts, edge_ids):
    """TGN causal scoring: negatives FIRST (edges_are_positive=False), positives SECOND."""
    neg_s, neg_d = model[0].compute_src_dst_node_temporal_embeddings(
        src_node_ids=neg_src, dst_node_ids=neg_dst, node_interact_times=ts,
        edge_ids=None, edges_are_positive=False, num_neighbors=args.num_neighbors,
    )
    pos_s, pos_d = model[0].compute_src_dst_node_temporal_embeddings(
        src_node_ids=src, dst_node_ids=dst, node_interact_times=ts,
        edge_ids=edge_ids, edges_are_positive=True, num_neighbors=args.num_neighbors,
    )
    pos_p = model[1](input_1=pos_s, input_2=pos_d).squeeze(-1).sigmoid()
    neg_p = model[1](input_1=neg_s, input_2=neg_d).squeeze(-1).sigmoid()
    return pos_p, neg_p


# --------------------------------------------------------------------------- #
def evaluate_binary(
    args, model, eval_sampler, eval_pair_index, data, new_node_mask, neg, device,
    limit=None, tgn_init_backup=None,
) -> tuple[dict[str, Any], Any]:
    """Pooled 1-vs-1 AP/AUC/BCE on all / transductive / new-node events."""
    import torch

    set_context(model, args.model, eval_sampler, eval_pair_index)
    if args.model == "TGN" and tgn_init_backup is not None:
        model[0].memory_bank.reload_memory_bank(move_memory_backup(tgn_init_backup, device))
    model.eval()

    n = len(data.src_node_ids) if limit is None else min(limit, len(data.src_node_ids))
    pos_p, neg_p = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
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
                pp, np_ = score_tgn_batch(args, model, src, dst, ns, nd, ts, data.edge_ids[a:b])
                pos_p[a:b] = pp.cpu().numpy()
                neg_p[a:b] = np_.cpu().numpy()
            else:
                pos_p[a:b] = score_stateless(args, model, src, dst, ts).cpu().numpy()
                neg_p[a:b] = score_stateless(args, model, ns, nd, ts).cpu().numpy()

    end_backup = None
    if args.model == "TGN":
        end_backup = move_memory_backup(model[0].memory_bank.backup_memory_bank(), "cpu")

    nn_mask = new_node_mask[:n]
    res: dict[str, Any] = {"all": pooled_metrics(pos_p, neg_p)}
    if (~nn_mask).any():
        res["transductive"] = pooled_metrics(pos_p[~nn_mask], neg_p[~nn_mask])
    if nn_mask.any():
        res["new_node"] = pooled_metrics(pos_p[nn_mask], neg_p[nn_mask])
    res["seconds"] = time.perf_counter() - t0
    return res, end_backup


def evaluate_ranking(
    args, model, eval_sampler, eval_pair_index, data, new_node_mask, rank_neg, device,
    tgn_init_backup=None,
) -> dict[str, Any]:
    """Fixed K-negative ranking evaluation returning MRR, Hits@1, Hits@3, Hits@10."""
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
                # Identify selected queries inside [a, b)
                local_sel = [i for i in range(a, b) if i in sel_set]
                if local_sel:
                    l_arr = np.asarray(local_sel, dtype=np.int64)
                    # Score K negatives for selected queries BEFORE memory update (strict causality)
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
                        flat_scores[na:nb] = model[1](input_1=ns_e, input_2=nd_e).squeeze(-1).sigmoid().cpu().numpy()
                    neg_scores[out_pos:out_pos + len(l_arr)] = flat_scores.reshape(len(l_arr), k)

                # Advance memory chronologically with the full positive batch [a, b)
                ps_e, pd_e = model[0].compute_src_dst_node_temporal_embeddings(
                    src_node_ids=data.src_node_ids[a:b], dst_node_ids=data.dst_node_ids[a:b],
                    node_interact_times=data.node_interact_times[a:b],
                    edge_ids=data.edge_ids[a:b], edges_are_positive=True,
                    num_neighbors=args.num_neighbors,
                )
                if local_sel:
                    batch_p = model[1](input_1=ps_e, input_2=pd_e).squeeze(-1).sigmoid().cpu().numpy()
                    offsets = np.asarray(local_sel, dtype=np.int64) - a
                    pos_scores[out_pos:out_pos + len(local_sel)] = batch_p[offsets]
                    out_pos += len(local_sel)
    else:
        src_sel = data.src_node_ids[sel_idx]
        dst_sel = data.dst_node_ids[sel_idx]
        ts_sel = data.node_interact_times[sel_idx]
        neg_sel = rank_neg.neg_dst[sel_idx]  # (n_sel, k)

        with torch.no_grad():
            for a in range(0, n_sel, args.eval_batch_size):
                b = min(a + args.eval_batch_size, n_sel)
                pos_scores[a:b] = score_stateless(args, model, src_sel[a:b], dst_sel[a:b], ts_sel[a:b]).cpu().numpy()

            flat_src = np.repeat(src_sel, k)
            flat_dst = neg_sel.reshape(-1)
            flat_ts = np.repeat(ts_sel, k)
            flat_neg = np.empty(len(flat_src), dtype=np.float64)
            for a in range(0, len(flat_src), args.eval_batch_size):
                b = min(a + args.eval_batch_size, len(flat_src))
                flat_neg[a:b] = score_stateless(args, model, flat_src[a:b], flat_dst[a:b], flat_ts[a:b]).cpu().numpy()
            neg_scores = flat_neg.reshape(n_sel, k)

    nn_mask = new_node_mask[sel_idx]
    res: dict[str, Any] = {"all": compute_ranking_metrics(pos_scores, neg_scores)}
    if (~nn_mask).any():
        res["transductive"] = compute_ranking_metrics(pos_scores[~nn_mask], neg_scores[~nn_mask])
    if nn_mask.any():
        res["new_node"] = compute_ranking_metrics(pos_scores[nn_mask], neg_scores[nn_mask])
    res["evaluated_queries"] = int(n_sel)
    res["total_split_events"] = int(n_total)
    res["seconds"] = time.perf_counter() - t0
    return res


def load_split_negatives(args, data, split: str, strategy: str):
    fp = positives_fingerprint(data.src_node_ids, data.dst_node_ids, data.node_interact_times, data.edge_ids)
    path = negative_path(ROOT / args.negatives_dir, split, strategy, DEFAULT_SEEDS[split])
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)}. Run: python scripts/make_higgs_negatives.py")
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
    print(f"[setup] model={args.model} das_mode={args.das_mode if args.model == 'DASDyGFormer' else '-'} "
          f"seed={args.seed} device={device} run={args.run_name}")

    S = load_higgs_splits(args.dataset)
    train, val = S.train, S.val
    val_negs = {
        s: load_split_negatives(args, val, "val", s)
        for s in dict.fromkeys([args.val_strategy, *args.extra_val_strategies])
    }

    train_sampler = None
    full_sampler = None
    if args.model != "StaticGAT":
        print("[setup] building neighbour samplers (train-only and full stream)...")
        train_sampler = build_self_loop_safe_sampler(train, args.seed)
        full_sampler = build_self_loop_safe_sampler(S.full, args.seed)

    train_pair_index = None
    full_pair_index = None
    static_prior = None
    if args.model == "DASDyGFormer":
        from higgs.das_memory import CausalDirectedPairIndex, StaticSocialPrior
        print("[setup] building strictly causal directed pair-history indices (train & full)...")
        train_pair_index = CausalDirectedPairIndex.from_data(train, S.edge_features)
        full_pair_index = CausalDirectedPairIndex.from_data(S.full, S.edge_features)
        if args.das_mode == "static_prior":
            sp_path = ROOT / args.static_prior_path
            if not sp_path.is_file():
                raise SystemExit(
                    f"Missing static prior file {sp_path.relative_to(ROOT)}. "
                    "Run: python scripts/build_static_prior.py"
                )
            static_prior = StaticSocialPrior.from_npy(sp_path)
            print(f"[setup] loaded {len(static_prior.sorted_keys):,} static follower ties (CPU lookup)")

    model = build_model(
        args, S, train_sampler, device,
        pair_index=train_pair_index, static_prior=static_prior,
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
                "selection_metric": f"val/{args.val_strategy}/all/average_precision",
                "metrics": "pooled over split",
                "negatives_dir": args.negatives_dir,
                "train_negatives": "random destination from train destinations, RandomState(seed*1000+epoch)",
            },
            "trainable_parameters": n_params,
            "epochs": [],
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        loss_fn = nn.BCELoss()
        train_dst_pool = np.unique(train.dst_node_ids)
        n_train = len(train.src_node_ids)
        n_batches = -(-n_train // args.batch_size)
        if args.max_train_batches:
            n_batches = min(n_batches, args.max_train_batches)
        best_ap, best_epoch, bad = -1.0, -1, 0

        for epoch in range(1, args.epochs + 1):
            set_context(model, args.model, train_sampler, train_pair_index)
            if args.model == "TGN":
                model[0].memory_bank.__init_memory_bank__()
            model.train()
            rng = np.random.RandomState(args.seed * 1000 + epoch)
            losses: list[float] = []
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            for bi in range(n_batches):
                a = bi * args.batch_size
                b = min((bi + 1) * args.batch_size, n_train)
                src = train.src_node_ids[a:b]
                dst = train.dst_node_ids[a:b]
                ts = train.node_interact_times[a:b]
                neg_dst = train_dst_pool[rng.randint(0, len(train_dst_pool), size=b - a)]

                optimizer.zero_grad(set_to_none=True)
                try:
                    if args.model == "TGN":
                        pos, neg = score_tgn_batch(
                            args, model, src, dst, src, neg_dst, ts, train.edge_ids[a:b]
                        )
                    else:
                        pos = score_stateless(args, model, src, dst, ts)
                        neg = score_stateless(args, model, src, neg_dst, ts)
                    loss = loss_fn(
                        torch.cat([pos, neg]),
                        torch.cat([torch.ones_like(pos), torch.zeros_like(neg)]),
                    )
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
                if args.model == "TGN":
                    mb = model[0].memory_bank
                    mb.detach_memory_bank()
                    raw_msgs = getattr(mb, "node_raw_messages", None)
                    if isinstance(raw_msgs, dict):
                        for nid in np.unique(np.concatenate([src, dst])).tolist():
                            entries = raw_msgs.get(nid)
                            if entries:
                                last = entries[-1]
                                if isinstance(last, tuple) and len(last) == 2 and hasattr(last[0], "detach"):
                                    raw_msgs[nid] = [(last[0].detach(), last[1])]
                                elif hasattr(last, "detach"):
                                    raw_msgs[nid] = [last.detach()]
                losses.append(float(loss.item()))
                if bi % 200 == 0:
                    print(f"  epoch {epoch} batch {bi:>5}/{n_batches} loss={losses[-1]:.4f}", flush=True)

            train_sec = time.perf_counter() - t0
            tgn_train_backup = None
            if args.model == "TGN":
                tgn_train_backup = move_memory_backup(model[0].memory_bank.backup_memory_bank(), "cpu")

            val_res: dict[str, Any] = {}
            tgn_val_backup = None
            for s_idx, (strat, ng) in enumerate(val_negs.items()):
                v_out, end_bak = evaluate_binary(
                    args, model, full_sampler, full_pair_index, val, S.val_new_node_mask,
                    ng, device, limit=args.max_eval_events, tgn_init_backup=tgn_train_backup,
                )
                val_res[strat] = v_out
                if s_idx == 0:
                    tgn_val_backup = end_bak

            sel = val_res[args.val_strategy]["all"]["average_precision"]
            improved = sel > best_ap
            das_snapshot = (
                model[0].export_interpretable_params()
                if args.model == "DASDyGFormer"
                else None
            )
            if improved:
                best_ap, best_epoch, bad = sel, epoch, 0
                payload: dict[str, Any] = {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "config": vars(args),
                    "val": val_res,
                }
                if das_snapshot is not None:
                    payload["das_params"] = das_snapshot
                if tgn_val_backup is not None:
                    payload["tgn_val_memory_backup"] = tgn_val_backup
                tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
                torch.save(payload, tmp_ckpt)
                os.replace(tmp_ckpt, ckpt_path)
            else:
                bad += 1

            rec: dict[str, Any] = {
                "epoch": epoch,
                "train_mean_bce": float(np.mean(losses)),
                "train_batches": len(losses),
                "train_seconds": train_sec,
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
            log["epochs"].append(rec)
            log.update(best_epoch=best_epoch, best_val_ap=best_ap)
            log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

            v = val_res[args.val_strategy]
            extra_str = ""
            if "historical" in val_res and args.val_strategy != "historical":
                extra_str = f" | hist_AP={val_res['historical']['all']['average_precision']:.4f}"
            print(
                f"[epoch {epoch}] train_bce={rec['train_mean_bce']:.4f} ({train_sec:.0f}s) | "
                f"val AP all={v['all']['average_precision']:.4f} "
                f"trans={v.get('transductive', {}).get('average_precision', float('nan')):.4f} "
                f"new={v.get('new_node', {}).get('average_precision', float('nan')):.4f} "
                f"AUC={v['all']['roc_auc']:.4f}{extra_str} "
                f"{'*best*' if improved else f'(no gain {bad}/{args.patience})'}",
                flush=True,
            )
            if bad >= args.patience:
                print(f"[stop] early stopping at epoch {epoch}; best epoch {best_epoch}")
                break

        log["finished"] = True
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"[done] best epoch {best_epoch}, val AP {best_ap:.4f} -> {ckpt_path.relative_to(ROOT)}")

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

        rep: dict[str, Any] = {
            "run_name": args.run_name,
            "model": args.model,
            "das_mode": args.das_mode if args.model == "DASDyGFormer" else None,
            "seed": int(args.seed),
            "checkpoint": str(ckpt_path.relative_to(ROOT)),
            "best_epoch": int(state["epoch"]),
            "environment": env,
            "results": {},
            "ranking_results": {},
        }
        if args.model == "DASDyGFormer":
            rep["das_params"] = model[0].export_interpretable_params()

        for strategy in args.test_strategies:
            ng = load_split_negatives(args, test, "test", strategy)
            r, _ = evaluate_binary(
                args, model, full_sampler, full_pair_index, test, S.test_new_node_mask,
                ng, device, tgn_init_backup=tgn_val_backup,
            )
            rep["results"][strategy] = r
            print(
                f"[test/{strategy}] AP all={r['all']['average_precision']:.4f} "
                f"trans={r['transductive']['average_precision']:.4f} "
                f"new={r['new_node']['average_precision']:.4f} "
                f"AUC={r['all']['roc_auc']:.4f}"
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
                    )
                    rep["ranking_results"][strategy] = rr
                    print(
                        f"[rank/{strategy}] MRR all={rr['all']['mrr']:.4f} "
                        f"trans={rr['transductive']['mrr']:.4f} new={rr['new_node']['mrr']:.4f} | "
                        f"Hits@10 all={rr['all']['hits@10']:.4f} "
                        f"trans={rr['transductive']['hits@10']:.4f} new={rr['new_node']['hits@10']:.4f}"
                    )
                else:
                    print(f"[warn] Ranking candidate file missing: {rpath.relative_to(ROOT)} "
                          "(run scripts/make_ranking_negatives.py to enable MRR/Hits@10)")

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
