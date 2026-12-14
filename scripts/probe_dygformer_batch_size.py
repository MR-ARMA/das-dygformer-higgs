#!/usr/bin/env python3
"""Conservative DyGFormer batch-capacity probe for the Higgs dataset.

This is NOT the trainer. It executes one FP32 positive/negative batch and one
in-memory Adam update at the requested batch size. It writes no files.

Default is batch size 2. Increase manually only after reviewing the result.
"""
from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def available_ram_gib() -> float:
    """Return Linux MemAvailable in GiB without requiring an extra package."""
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / (1024 ** 3)
    raise RuntimeError("Could not read MemAvailable from /proc/meminfo")




def build_self_loop_safe_sampler(train_data, NeighborSampler):
    """Construct the same strict-history-compatible, self-loop-safe sampler
    used by the passing one-pair smoke test, without editing DyGLib source.
    """
    max_node_id = int(max(train_data.src_node_ids.max(), train_data.dst_node_ids.max()))
    adj_list = [[] for _ in range(max_node_id + 1)]
    for src, dst, edge_id, timestamp in zip(
        train_data.src_node_ids, train_data.dst_node_ids,
        train_data.edge_ids, train_data.node_interact_times,
    ):
        s, d = int(src), int(dst)
        adj_list[s].append((d, int(edge_id), float(timestamp)))
        if s != d:
            adj_list[d].append((s, int(edge_id), float(timestamp)))
    sampler = NeighborSampler(
        adj_list=adj_list,
        sample_neighbor_strategy="recent",
        time_scaling_factor=1e-6,
        seed=0,
    )
    del adj_list
    gc.collect()
    return sampler


def select_events_with_history(train_data, count: int) -> np.ndarray:
    """Pick at most one non-self-loop event per timestamp, with strict history."""
    seen: set[int] = set()
    times = train_data.node_interact_times
    src = train_data.src_node_ids
    dst = train_data.dst_node_ids
    chosen: list[int] = []
    start = 0
    while start < len(times) and len(chosen) < count:
        end = start + 1
        while end < len(times) and times[end] == times[start]:
            end += 1

        for idx in range(start, end):
            s, d = int(src[idx]), int(dst[idx])
            if s != d and s in seen and d in seen:
                chosen.append(idx)
                break

        # All events at this timestamp become historical only for later times.
        for idx in range(start, end):
            seen.add(int(src[idx]))
            seen.add(int(dst[idx]))
        start = end

    if len(chosen) < count:
        raise RuntimeError(f"Found only {len(chosen)} eligible events; requested {count}")
    return np.asarray(chosen, dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Number of positive edges (and the same number of negatives); default: 2")
    parser.add_argument("--min-host-ram-gib", type=float, default=4.0,
                        help="Minimum MemAvailable before starting; default: 4.0 GiB")
    parser.add_argument("--min-free-vram-gib", type=float, default=1.5,
                        help="Minimum free GPU memory before starting; default: 1.5 GiB")
    args = parser.parse_args()

    if args.batch_size < 1 or args.batch_size > 16:
        parser.error("--batch-size must be between 1 and 16 for this conservative probe")

    try:
        import torch
        import torch.nn as nn
        from models.DyGFormer import DyGFormer
        from models.modules import MergeLayer
        from utils.DataLoader import get_link_prediction_data
        from utils.utils import NeighborSampler, NegativeEdgeSampler, set_random_seed
    except Exception as exc:
        print(f"IMPORT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print("=" * 72)
    print("DYGLIB HIGGS: CONTROLLED BATCH-CAPACITY PROBE")
    print(f"Requested batch size: {args.batch_size} positive + {args.batch_size} negative edges")
    print("No train_link_prediction.py call; no checkpoint or output files.")
    print("=" * 72)

    if not torch.cuda.is_available():
        print("STOP: CUDA is unavailable.", file=sys.stderr)
        return 2
    if not torch.__version__.startswith("2.14.1") or torch.version.cuda != "13.2":
        print(f"STOP: unexpected PyTorch/CUDA: {torch.__version__}, {torch.version.cuda}", file=sys.stderr)
        return 2

    ram_before = available_ram_gib()
    print(f"Available host RAM before loading: {ram_before:.2f} GiB")
    if ram_before < args.min_host_ram_gib:
        print(f"STOP: need at least {args.min_host_ram_gib:.2f} GiB available host RAM.", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    print(f"GPU: {props.name}; capability={torch.cuda.get_device_capability(device)}")
    print(f"VRAM free/total before loading: {free_vram / 2**30:.2f}/{total_vram / 2**30:.2f} GiB")
    if free_vram < int(args.min_free_vram_gib * (1024 ** 3)):
        print(f"STOP: need at least {args.min_free_vram_gib:.2f} GiB free VRAM.", file=sys.stderr)
        return 2

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_random_seed(2020)
    random.seed(2020)
    np.random.seed(2020)

    print("\n[1/5] Loading Higgs with the DyGLib DataLoader...")
    (node_features, edge_features, full_data, train_data, val_data,
     test_data, new_node_val_data, new_node_test_data) = get_link_prediction_data(
        dataset_name="higgs", val_ratio=0.15, test_ratio=0.15
    )
    if not np.all(np.diff(full_data.node_interact_times) >= 0):
        raise RuntimeError("Full event stream is not chronologically sorted")
    if node_features.dtype != np.float32 or edge_features.dtype != np.float32:
        raise RuntimeError("Feature arrays must be float32")
    if node_features.shape[1] != 172 or edge_features.shape[1] != 172:
        raise RuntimeError("Expected 172-dimensional node and edge features")
    print(f"Train events: {len(train_data.src_node_ids):,}; nodes: {node_features.shape[0]-1:,}")

    print("\n[2/5] Building causal neighbor sampler and selecting events...")
    sampler = build_self_loop_safe_sampler(train_data, NeighborSampler)
    selected = select_events_with_history(train_data, args.batch_size)
    src = train_data.src_node_ids[selected].astype(np.int64, copy=False)
    dst = train_data.dst_node_ids[selected].astype(np.int64, copy=False)
    times = train_data.node_interact_times[selected].astype(np.float64, copy=False)

    hist_nodes, _, hist_times = sampler.get_all_first_hop_neighbors(
        node_ids=np.concatenate([src, dst]),
        node_interact_times=np.concatenate([times, times]),
    )
    for pos, query_time in enumerate(np.concatenate([times, times])):
        if len(hist_nodes[pos]) == 0:
            raise RuntimeError(f"Selected endpoint {pos} has no prior history")
        if not np.all(hist_times[pos] < query_time):
            raise RuntimeError("Temporal causality check failed")

    negative_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
        negative_sample_strategy="random",
        seed=2020,
    )
    _, neg_dst = negative_sampler.sample(size=args.batch_size)
    neg_src = src.copy()
    print("Selected training rows:", selected.tolist())
    print("All queried endpoints have strictly earlier history.")

    ram_after_load = available_ram_gib()
    print(f"Available host RAM after data/sampler load: {ram_after_load:.2f} GiB")
    if ram_after_load < args.min_host_ram_gib:
        print("STOP: host RAM fell below the configured safety threshold after loading.", file=sys.stderr)
        return 2

    print("\n[3/5] Initializing DyGFormer (FP32, sequence length 32)...")
    model_backbone = DyGFormer(
        node_raw_features=node_features,
        edge_raw_features=edge_features,
        neighbor_sampler=sampler,
        time_feat_dim=100,
        channel_embedding_dim=50,
        patch_size=1,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        max_input_sequence_length=32,
        device=str(device),
    )
    predictor = MergeLayer(
        input_dim1=node_features.shape[1],
        input_dim2=node_features.shape[1],
        hidden_dim=node_features.shape[1],
        output_dim=1,
    )
    model = nn.Sequential(model_backbone, predictor).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
    loss_func = nn.BCELoss()
    torch.cuda.synchronize(device)
    allocated_init = torch.cuda.memory_allocated(device) / 2**20
    print(f"GPU allocated after model/optimizer initialization: {allocated_init:.1f} MiB")

    print("\n[4/5] One forward/backward/update at requested batch size...")
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    start_time = time.perf_counter()

    pos_src_emb, pos_dst_emb = model_backbone.compute_src_dst_node_temporal_embeddings(
        src_node_ids=src, dst_node_ids=dst, node_interact_times=times
    )
    neg_src_emb, neg_dst_emb = model_backbone.compute_src_dst_node_temporal_embeddings(
        src_node_ids=neg_src, dst_node_ids=neg_dst, node_interact_times=times
    )
    pos_prob = predictor(input_1=pos_src_emb, input_2=pos_dst_emb).squeeze(-1).sigmoid()
    neg_prob = predictor(input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(-1).sigmoid()
    predictions = torch.cat([pos_prob, neg_prob], dim=0)
    labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
    loss = loss_func(predictions, labels)
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite BCE loss: {loss.item()}")

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all().item() for g in grads):
        raise RuntimeError("Missing or non-finite gradients")
    tracked = next((p for p in model.parameters()
                    if p.grad is not None and torch.count_nonzero(p.grad).item() > 0), None)
    if tracked is None:
        raise RuntimeError("All gradients are zero")
    before = tracked.detach().clone()
    optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start_time
    if torch.equal(before, tracked.detach()):
        raise RuntimeError("Adam did not update the tracked parameter")

    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    free_after, total_after = torch.cuda.mem_get_info(device)
    print(f"BCE loss: {loss.detach().item():.6f}")
    print(f"Gradient tensors: {len(grads)}")
    print(f"Tracked parameter updated: True")
    print(f"Elapsed forward/backward/update: {elapsed:.2f} s")
    print(f"Peak allocated VRAM: {peak_alloc:.3f} GiB")
    print(f"Peak reserved VRAM: {peak_reserved:.3f} GiB")
    print(f"Free VRAM after update: {free_after / 2**30:.3f}/{total_after / 2**30:.2f} GiB")
    print(f"Available host RAM after update: {available_ram_gib():.2f} GiB")

    del optimizer, loss_func, loss, predictions, labels
    del pos_src_emb, pos_dst_emb, neg_src_emb, neg_dst_emb
    del model, model_backbone, predictor
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    gc.collect()

    if free_after < int(1.0 * (1024 ** 3)):
        print("\nPROBE COMPLETED, BUT SAFETY RESERVE IS LOW; DO NOT INCREASE BATCH SIZE.")
        return 1
    print("\nBATCH PROBE PASSED.")
    print("This establishes execution capacity at this batch size only, not model quality or a full-training recommendation.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        try:
            import torch
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                print("CUDA OUT OF MEMORY: stop here; do not retry with a larger batch.", file=sys.stderr)
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"BATCH PROBE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
