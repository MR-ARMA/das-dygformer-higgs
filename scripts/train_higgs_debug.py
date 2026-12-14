#!/usr/bin/env python3
"""Run a bounded, reproducible DyGFormer training-prefix test on Higgs.

This is NOT a full benchmark and does NOT call train_link_prediction.py.
It uses the actual DyGLib DataLoader, DyGFormer, MergeLayer, negative sampler,
BCE objective, and the same positive/negative construction as the stock
DyGFormer training loop. It trains only the first N chronological batches,
then computes a one-batch validation loss without updating model weights.

No checkpoints, logs, metrics files, or dataset files are written.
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
    with open('/proc/meminfo', 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024 / (1024 ** 3)
    raise RuntimeError('Could not read MemAvailable from /proc/meminfo')


def build_self_loop_safe_sampler(data, NeighborSampler, seed: int):
    """Construct an undirected temporal adjacency without duplicating self-loops.

    DyGLib's get_neighbor_sampler inserts both directions unconditionally.
    For src==dst that duplicates a self-loop in the same adjacency list.
    This local builder preserves the events but inserts each self-loop once.
    """
    max_node_id = int(max(data.src_node_ids.max(), data.dst_node_ids.max()))
    adj_list = [[] for _ in range(max_node_id + 1)]
    for src, dst, edge_id, timestamp in zip(
        data.src_node_ids,
        data.dst_node_ids,
        data.edge_ids,
        data.node_interact_times,
    ):
        s, d = int(src), int(dst)
        adj_list[s].append((d, int(edge_id), float(timestamp)))
        if s != d:
            adj_list[d].append((s, int(edge_id), float(timestamp)))
    sampler = NeighborSampler(
        adj_list=adj_list,
        sample_neighbor_strategy='recent',
        time_scaling_factor=1e-6,
        seed=seed,
    )
    del adj_list
    gc.collect()
    return sampler


def causal_check(sampler, src: np.ndarray, dst: np.ndarray, times: np.ndarray) -> None:
    """Assert every retrieved first-hop history is strictly before query time."""
    all_nodes = np.concatenate([src, dst])
    all_times = np.concatenate([times, times])
    _, _, hist_times = sampler.get_all_first_hop_neighbors(
        node_ids=all_nodes,
        node_interact_times=all_times,
    )
    for idx, query_time in enumerate(all_times):
        if len(hist_times[idx]) and not np.all(hist_times[idx] < query_time):
            raise RuntimeError('Temporal causality violation: found history at/after query time')


def make_predictions(backbone, predictor, src, dst, times, neg_src, neg_dst):
    pos_src_emb, pos_dst_emb = backbone.compute_src_dst_node_temporal_embeddings(
        src_node_ids=src, dst_node_ids=dst, node_interact_times=times
    )
    neg_src_emb, neg_dst_emb = backbone.compute_src_dst_node_temporal_embeddings(
        src_node_ids=neg_src, dst_node_ids=neg_dst, node_interact_times=times
    )
    pos_prob = predictor(input_1=pos_src_emb, input_2=pos_dst_emb).squeeze(-1).sigmoid()
    neg_prob = predictor(input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(-1).sigmoid()
    predictions = torch.cat([pos_prob, neg_prob], dim=0)
    labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
    return predictions, labels, pos_prob, neg_prob


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-size', type=int, default=8,
                   help='Positive edges per micro-batch (and the same number of negatives); maximum 16')
    p.add_argument('--max-batches', type=int, default=25,
                   help='Maximum chronological training batches to update on; default 25')
    p.add_argument('--seed', type=int, default=2020)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--min-host-ram-gib', type=float, default=4.0)
    p.add_argument('--min-free-vram-gib', type=float, default=1.5)
    return p.parse_args()


def main() -> int:
    global torch
    args = parse_args()
    if not (1 <= args.batch_size <= 16):
        raise SystemExit('--batch-size must be between 1 and 16 for this conservative local run')
    if not (1 <= args.max_batches <= 100):
        raise SystemExit('--max-batches must be between 1 and 100')
    if args.learning_rate <= 0:
        raise SystemExit('--learning-rate must be positive')

    try:
        import torch
        import torch.nn as nn
        from models.DyGFormer import DyGFormer
        from models.modules import MergeLayer
        from utils.DataLoader import get_link_prediction_data, get_idx_data_loader
        from utils.utils import NegativeEdgeSampler, NeighborSampler, set_random_seed
    except Exception as exc:
        print(f'IMPORT FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

    print('=' * 76)
    print('DYGLIB HIGGS: BOUNDED MULTI-BATCH DEBUG TRAINING RUN')
    print(f'Batch size: {args.batch_size} positive + {args.batch_size} negative edges')
    print(f'Maximum updates: {args.max_batches}')
    print('Chronological prefix only; one small validation batch; no test evaluation.')
    print('No stock trainer, checkpoint, log file, or dataset write.')
    print('=' * 76)

    if not torch.cuda.is_available():
        print('STOP: CUDA is unavailable.', file=sys.stderr)
        return 2
    if not torch.__version__.startswith('2.14.1') or torch.version.cuda != '13.2':
        print(f'STOP: expected torch 2.14.1+cu132, got {torch.__version__} / {torch.version.cuda}', file=sys.stderr)
        return 2

    device = torch.device('cuda:0')
    props = torch.cuda.get_device_properties(device)
    host_ram = available_ram_gib()
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    print(f'Python: {sys.version.split()[0]}')
    print(f'PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}')
    print(f'GPU: {props.name}; capability={torch.cuda.get_device_capability(device)}')
    print(f'Host MemAvailable: {host_ram:.2f} GiB')
    print(f'GPU free/total: {free_vram / 2**30:.2f}/{total_vram / 2**30:.2f} GiB')
    if host_ram < args.min_host_ram_gib:
        print(f'STOP: need at least {args.min_host_ram_gib:.2f} GiB available host RAM.', file=sys.stderr)
        return 2
    if free_vram < int(args.min_free_vram_gib * 2**30):
        print(f'STOP: need at least {args.min_free_vram_gib:.2f} GiB free VRAM.', file=sys.stderr)
        return 2

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_random_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    print('\n[1/6] Load actual Higgs splits with DyGLib DataLoader...')
    (node_features, edge_features, full_data, train_data, val_data,
     test_data, new_node_val_data, new_node_test_data) = get_link_prediction_data(
        dataset_name='higgs', val_ratio=0.15, test_ratio=0.15
    )
    if not np.all(np.diff(full_data.node_interact_times) >= 0):
        raise RuntimeError('Full event stream is not chronological')
    if not np.all(np.diff(train_data.node_interact_times) >= 0):
        raise RuntimeError('Training split is not chronological')
    if len(train_data.src_node_ids) < args.batch_size or len(val_data.src_node_ids) < args.batch_size:
        raise RuntimeError('Train or validation split is smaller than requested batch size')
    if node_features.dtype != np.float32 or edge_features.dtype != np.float32:
        raise RuntimeError('Expected float32 node and edge features')
    if node_features.shape[1] != 172 or edge_features.shape[1] != 172:
        raise RuntimeError('Expected 172-dimensional node and edge features')
    if int(train_data.edge_ids.min()) < 1 or int(train_data.edge_ids.max()) >= edge_features.shape[0]:
        raise RuntimeError('Training edge IDs do not index edge features')
    max_node_id = int(max(full_data.src_node_ids.max(), full_data.dst_node_ids.max()))
    if max_node_id >= node_features.shape[0]:
        raise RuntimeError('Node IDs do not index node features')
    print(f'Events: full={len(full_data.src_node_ids):,}; train={len(train_data.src_node_ids):,}; validation={len(val_data.src_node_ids):,}')
    print(f'Feature matrices: nodes={node_features.shape}, edges={edge_features.shape}')

    print('\n[2/6] Build self-loop-safe temporal samplers and real train index loader...')
    train_sampler = build_self_loop_safe_sampler(train_data, NeighborSampler, args.seed)
    train_negative_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
        negative_sample_strategy='random',
        seed=args.seed,
    )
    val_negative_sampler = NegativeEdgeSampler(
        src_node_ids=full_data.src_node_ids,
        dst_node_ids=full_data.dst_node_ids,
        negative_sample_strategy='random',
        seed=args.seed + 2,
    )
    train_loader = get_idx_data_loader(
        indices_list=list(range(len(train_data.src_node_ids))),
        batch_size=args.batch_size,
        shuffle=False,
    )
    causal_check(
        train_sampler,
        train_data.src_node_ids[:args.batch_size],
        train_data.dst_node_ids[:args.batch_size],
        train_data.node_interact_times[:args.batch_size],
    )
    print('Train loader: chronological, shuffle=False; strict-history check passed.')

    ram_after_data = available_ram_gib()
    print(f'Host MemAvailable after data/samplers: {ram_after_data:.2f} GiB')
    if ram_after_data < args.min_host_ram_gib:
        raise RuntimeError('Host RAM fell below safety threshold after loading data/samplers')

    print('\n[3/6] Initialize DyGFormer with stock parser defaults...')
    backbone = DyGFormer(
        node_raw_features=node_features,
        edge_raw_features=edge_features,
        neighbor_sampler=train_sampler,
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
    model = nn.Sequential(backbone, predictor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    loss_func = nn.BCELoss()
    model.train()
    torch.cuda.synchronize(device)
    print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    print(f'GPU allocated after initialization: {torch.cuda.memory_allocated(device) / 2**20:.1f} MiB')

    print('\n[4/6] Execute a bounded chronological prefix of actual trainer batches...')
    torch.cuda.reset_peak_memory_stats(device)
    losses: list[float] = []
    update_times: list[float] = []
    updates = 0
    for batch_idx, batch_indices in enumerate(train_loader):
        if batch_idx >= args.max_batches:
            break
        indices = batch_indices.numpy().astype(np.int64, copy=False)
        src = train_data.src_node_ids[indices].astype(np.int64, copy=False)
        dst = train_data.dst_node_ids[indices].astype(np.int64, copy=False)
        times = train_data.node_interact_times[indices].astype(np.float64, copy=False)

        _, neg_dst = train_negative_sampler.sample(size=len(src))
        neg_src = src.copy()  # same construction used by stock DyGFormer trainer

        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        predictions, labels, pos_prob, neg_prob = make_predictions(
            backbone, predictor, src, dst, times, neg_src, neg_dst
        )
        loss = loss_func(predictions, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'Non-finite training loss at batch {batch_idx}: {loss.item()}')
        loss.backward()
        grad_tensors = [p.grad for p in model.parameters() if p.grad is not None]
        if not grad_tensors or not all(torch.isfinite(g).all().item() for g in grad_tensors):
            raise RuntimeError(f'Missing or non-finite gradients at batch {batch_idx}')
        optimizer.step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        value = float(loss.detach().item())
        losses.append(value)
        update_times.append(elapsed)
        updates += 1

        if batch_idx == 0 or (batch_idx + 1) % 5 == 0 or batch_idx + 1 == args.max_batches:
            print(
                f'  batch {batch_idx + 1:>3}/{args.max_batches}: '
                f'loss={value:.6f}; pos_mean={pos_prob.detach().mean().item():.4f}; '
                f'neg_mean={neg_prob.detach().mean().item():.4f}; update={elapsed:.3f}s'
            )
        del predictions, labels, pos_prob, neg_prob, loss, grad_tensors

    if updates == 0:
        raise RuntimeError('No training batches were executed')

    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    print(f'Train updates completed: {updates}')
    print(f'Mean train-prefix loss: {float(np.mean(losses)):.6f} (diagnostic only)')
    print(f'Median train-prefix loss: {float(np.median(losses)):.6f} (diagnostic only)')
    print(f'Mean update time: {float(np.mean(update_times)):.3f}s')
    print(f'Peak allocated/reserved VRAM: {peak_alloc:.3f}/{peak_reserved:.3f} GiB')

    print('\n[5/6] Release the training sampler and build a full-history validation sampler...')
    # The stock trainer retains both samplers. For this bounded laptop run,
    # release the train sampler before constructing the larger full-graph one.
    backbone.neighbor_sampler = None
    del train_sampler
    gc.collect()
    full_sampler = build_self_loop_safe_sampler(full_data, NeighborSampler, args.seed + 1)
    backbone.set_neighbor_sampler(full_sampler)
    model.eval()
    val_src = val_data.src_node_ids[:args.batch_size].astype(np.int64, copy=False)
    val_dst = val_data.dst_node_ids[:args.batch_size].astype(np.int64, copy=False)
    val_times = val_data.node_interact_times[:args.batch_size].astype(np.float64, copy=False)
    _, val_neg_dst = val_negative_sampler.sample(size=len(val_src))
    val_neg_src = val_src.copy()  # stock DyGFormer validation construction
    causal_check(full_sampler, val_src, val_dst, val_times)
    with torch.no_grad():
        val_predictions, val_labels, val_pos_prob, val_neg_prob = make_predictions(
            backbone, predictor, val_src, val_dst, val_times, val_neg_src, val_neg_dst
        )
        val_loss = loss_func(val_predictions, val_labels)
    if not torch.isfinite(val_loss).item():
        raise RuntimeError('Validation loss is non-finite')
    print(f'Validation batch size: {len(val_src)} positive + {len(val_neg_dst)} negative')
    print(f'Validation BCE loss: {val_loss.item():.6f} (one batch; not a reported metric)')
    print(f'Validation mean probabilities: positive={val_pos_prob.mean().item():.4f}, negative={val_neg_prob.mean().item():.4f}')

    print('\n[6/6] Final resource and integrity summary...')
    torch.cuda.synchronize(device)
    free_after, total_after = torch.cuda.mem_get_info(device)
    print(f'Host MemAvailable: {available_ram_gib():.2f} GiB')
    print(f'GPU free/total: {free_after / 2**30:.2f}/{total_after / 2**30:.2f} GiB')
    print(f'Peak allocated VRAM: {peak_alloc:.3f} GiB')

    del optimizer, loss_func, model, backbone, predictor
    del full_sampler, train_negative_sampler, val_negative_sampler
    torch.cuda.empty_cache()
    gc.collect()

    print('\nDEBUG TRAINING RUN PASSED')
    print(f'Completed {updates} real chronological training updates and one validation forward pass.')
    print('No test data was evaluated. No checkpoint or output file was written.')
    print('This verifies the repeated training/evaluation code path, not model quality.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        try:
            import torch
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                print('CUDA OUT OF MEMORY: stop; do not retry with a larger batch.', file=sys.stderr)
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f'DEBUG RUN FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
