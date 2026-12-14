#!/usr/bin/env python3
"""One-epoch GraphMixer Higgs baseline and one held-out random-negative test.

This is an initial-comparison experiment, not a tuned benchmark. It trains one
chronological epoch on the canonical DyGLib Higgs training split, then evaluates
the held-out test split once. It does not run validation, does not call the stock
train_link_prediction.py entry point, and never modifies raw/processed data.

The training setup follows DyGLib's GraphMixer path: recent temporal neighbors,
num_neighbors=20, time_gap=2000, two mixer layers, 100-D time encoding,
dropout=0.1, Adam at 1e-4, random destination replacement negatives.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def available_ram_gib() -> float:
    with open('/proc/meminfo', 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024 / (1024 ** 3)
    raise RuntimeError('Cannot read MemAvailable from /proc/meminfo')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def build_self_loop_safe_sampler(data, NeighborSampler, seed: int):
    """DyGLib recent-neighbor sampler; insert each self-loop exactly once."""
    max_node_id = int(max(data.src_node_ids.max(), data.dst_node_ids.max()))
    adj_list = [[] for _ in range(max_node_id + 1)]
    for src, dst, edge_id, timestamp in zip(
        data.src_node_ids, data.dst_node_ids, data.edge_ids, data.node_interact_times
    ):
        src_id, dst_id = int(src), int(dst)
        adj_list[src_id].append((dst_id, int(edge_id), float(timestamp)))
        if src_id != dst_id:
            adj_list[dst_id].append((src_id, int(edge_id), float(timestamp)))
    sampler = NeighborSampler(
        adj_list=adj_list,
        sample_neighbor_strategy='recent',
        time_scaling_factor=1e-6,
        seed=seed,
    )
    del adj_list
    gc.collect()
    return sampler


def make_data_like(data, mask: np.ndarray):
    return type(data)(
        src_node_ids=data.src_node_ids[mask],
        dst_node_ids=data.dst_node_ids[mask],
        node_interact_times=data.node_interact_times[mask],
        edge_ids=data.edge_ids[mask],
        labels=data.labels[mask],
    )


def evaluate_subset(
    *, name: str, data, negative_pool_data, negative_seed: int,
    model, neighbor_sampler, batch_size: int, num_neighbors: int, time_gap: int,
    device, torch, get_idx_data_loader, NegativeEdgeSampler,
    get_link_prediction_metrics,
) -> dict[str, Any]:
    """Evaluate one chronological split and compute pooled as well as batch metrics."""
    n_events = len(data.src_node_ids)
    if n_events == 0:
        raise RuntimeError(f'{name}: refusing to evaluate an empty subset')
    if not np.all(np.diff(data.node_interact_times) >= 0):
        raise RuntimeError(f'{name}: events are not chronologically sorted')

    index_loader = get_idx_data_loader(
        indices_list=list(range(n_events)), batch_size=batch_size, shuffle=False
    )
    negative_sampler = NegativeEdgeSampler(
        src_node_ids=negative_pool_data.src_node_ids,
        dst_node_ids=negative_pool_data.dst_node_ids,
        negative_sample_strategy='random',
        seed=negative_seed,
    )
    negative_sampler.reset_random_state()
    model[0].set_neighbor_sampler(neighbor_sampler)
    model.eval()

    all_predictions: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    batch_bces: list[float] = []
    batch_metrics: list[dict[str, float]] = []
    total_bce = 0.0
    total_count = 0
    pos_probability_sum = 0.0
    neg_probability_sum = 0.0
    started = time.perf_counter()

    with torch.no_grad():
        for batch_no, batch_indices in enumerate(index_loader, start=1):
            idx = batch_indices.numpy().astype(np.int64, copy=False)
            src = data.src_node_ids[idx].astype(np.int64, copy=False)
            dst = data.dst_node_ids[idx].astype(np.int64, copy=False)
            times = data.node_interact_times[idx].astype(np.float64, copy=False)
            _, neg_dst = negative_sampler.sample(size=len(src))

            pos_src_emb, pos_dst_emb = model[0].compute_src_dst_node_temporal_embeddings(
                src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
                num_neighbors=num_neighbors, time_gap=time_gap,
            )
            neg_src_emb, neg_dst_emb = model[0].compute_src_dst_node_temporal_embeddings(
                src_node_ids=src, dst_node_ids=neg_dst.astype(np.int64, copy=False),
                node_interact_times=times, num_neighbors=num_neighbors, time_gap=time_gap,
            )
            pos_prob = model[1](input_1=pos_src_emb, input_2=pos_dst_emb).squeeze(-1).sigmoid()
            neg_prob = model[1](input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(-1).sigmoid()
            predictions = torch.cat([pos_prob, neg_prob], dim=0)
            labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
            bce = torch.nn.functional.binary_cross_entropy(predictions, labels)
            if not torch.isfinite(bce).item():
                raise RuntimeError(f'{name}: non-finite BCE at batch {batch_no}')

            batch_bces.append(float(bce.item()))
            batch_metrics.append(get_link_prediction_metrics(predictions, labels))
            pred_cpu = predictions.detach().cpu().numpy().astype(np.float32, copy=False)
            labels_cpu = labels.detach().cpu().numpy().astype(np.int8, copy=False)
            all_predictions.append(pred_cpu)
            all_labels.append(labels_cpu)
            total_bce += float(torch.nn.functional.binary_cross_entropy(
                predictions, labels, reduction='sum'
            ).item())
            total_count += int(labels.numel())
            pos_probability_sum += float(pos_prob.sum().item())
            neg_probability_sum += float(neg_prob.sum().item())

            if batch_no == 1 or batch_no % 1000 == 0 or batch_no == len(index_loader):
                print(
                    f'  {name}: batch {batch_no:,}/{len(index_loader):,}; '
                    f'BCE={bce.item():.5f}; RAM={available_ram_gib():.2f} GiB; '
                    f'VRAM={torch.cuda.memory_allocated(device) / 2**30:.3f} GiB'
                )
            del pos_src_emb, pos_dst_emb, neg_src_emb, neg_dst_emb
            del pos_prob, neg_prob, predictions, labels, bce

    predictions_np = np.concatenate(all_predictions)
    labels_np = np.concatenate(all_labels)
    pooled_metrics = get_link_prediction_metrics(
        torch.from_numpy(predictions_np), torch.from_numpy(labels_np)
    )
    mean_batch_metrics = {
        key: float(np.mean([m[key] for m in batch_metrics]))
        for key in batch_metrics[0]
    }
    result = {
        'events': int(n_events),
        'positive_examples': int(n_events),
        'negative_examples': int(n_events),
        'negative_sampling': 'DyGLib random destination replacement; source retained',
        'negative_sampler_seed': int(negative_seed),
        'global_bce': float(total_bce / total_count),
        'mean_batch_bce': float(np.mean(batch_bces)),
        'global_metrics': {k: float(v) for k, v in pooled_metrics.items()},
        'mean_batch_metrics': mean_batch_metrics,
        'mean_positive_probability': float(pos_probability_sum / n_events),
        'mean_negative_probability': float(neg_probability_sum / n_events),
        'batches': int(len(batch_bces)),
        'elapsed_seconds': float(time.perf_counter() - started),
    }
    del predictions_np, labels_np, all_predictions, all_labels
    gc.collect()
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--seed', type=int, default=2020)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--num-neighbors', type=int, default=20)
    p.add_argument('--time-gap', type=int, default=2000)
    p.add_argument('--min-host-ram-gib', type=float, default=4.0)
    p.add_argument('--min-free-vram-gib', type=float, default=1.5)
    p.add_argument('--checkpoint-dir', default='checkpoints/higgs/graphmixer_local')
    p.add_argument('--output-dir', default='outputs/higgs/graphmixer_local')
    p.add_argument('--run-name', default='graphmixer_higgs_seed2020_epoch001')
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not 1 <= args.batch_size <= 16:
        raise SystemExit('--batch-size must be between 1 and 16 for this local run')
    if args.num_neighbors <= 0 or args.time_gap <= 0:
        raise SystemExit('--num-neighbors and --time-gap must be positive')
    if args.learning_rate <= 0:
        raise SystemExit('--learning-rate must be positive')
    if not args.run_name or any(c in args.run_name for c in '/\\'):
        raise SystemExit('--run-name must be a simple filename stem')

    try:
        import torch
        import torch.nn as nn
        from models.GraphMixer import GraphMixer
        from models.modules import MergeLayer
        from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
        from utils.metrics import get_link_prediction_metrics
        from utils.utils import NegativeEdgeSampler, NeighborSampler, set_random_seed
    except Exception as exc:
        raise RuntimeError(f'Could not import required components: {exc}') from exc

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; refusing to run GraphMixer on CPU.')
    if not torch.__version__.startswith('2.14.1') or torch.version.cuda != '13.2':
        raise RuntimeError(f'Unexpected PyTorch build: {torch.__version__}, CUDA={torch.version.cuda}')

    device = torch.device('cuda:0')
    props = torch.cuda.get_device_properties(device)
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    host_ram = available_ram_gib()
    print('=' * 88)
    print('DYGLIB HIGGS: GRAPHMIXER ONE-EPOCH BASELINE + ONE HELD-OUT TEST')
    print(f'Batch size: {args.batch_size} positive + {args.batch_size} negative')
    print(f'GraphMixer: num_neighbors={args.num_neighbors}, time_gap={args.time_gap}, '
          f'layers=2, time_feat_dim=100, dropout=0.1')
    print('Training: one full chronological epoch | Validation: skipped | Test: once after training')
    print('Negative sampling: random destination replacement; test seeds match DyGLib (2 and 3)')
    print('Stock trainer: NOT CALLED | Existing DyGFormer checkpoint: NOT TOUCHED')
    print('=' * 88)
    print(f'Python: {sys.version.split()[0]}')
    print(f'PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}')
    print(f'GPU: {props.name}; capability={torch.cuda.get_device_capability(device)}')
    print(f'Host MemAvailable: {host_ram:.2f} GiB')
    print(f'GPU free/total: {free_vram / 2**30:.2f}/{total_vram / 2**30:.2f} GiB')
    if host_ram < args.min_host_ram_gib:
        raise RuntimeError(f'Need at least {args.min_host_ram_gib:.2f} GiB available host RAM.')
    if free_vram < int(args.min_free_vram_gib * 2**30):
        raise RuntimeError(f'Need at least {args.min_free_vram_gib:.2f} GiB free GPU memory.')

    checkpoint_dir = (ROOT / args.checkpoint_dir).resolve()
    output_dir = (ROOT / args.output_dir).resolve()
    checkpoint_path = checkpoint_dir / f'{args.run_name}.pt'
    report_path = output_dir / f'{args.run_name}_test_random.json'
    if checkpoint_path.exists() or report_path.exists():
        raise FileExistsError(
            f'Refusing to overwrite {checkpoint_path} or {report_path}; choose another --run-name.'
        )

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_random_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    raw_path = ROOT / 'data/raw/higgs-activity_time.txt.gz'
    manifest_path = ROOT / 'processed_data/higgs/preprocessing_manifest.json'
    with manifest_path.open('r', encoding='utf-8') as f:
        manifest = json.load(f)
    raw_sha = sha256_file(raw_path)
    recorded_sha = (manifest.get('input_sha256') or manifest.get('raw_sha256')
                    or manifest.get('raw_file_sha256'))
    if recorded_sha and raw_sha != recorded_sha:
        raise RuntimeError('Raw dataset SHA-256 does not match preprocessing manifest.')

    print('\n[1/5] Load canonical Higgs splits...')
    node_features, edge_features, full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data = \
        get_link_prediction_data(dataset_name='higgs', val_ratio=0.15, test_ratio=0.15)
    del val_data, new_node_val_data
    if not np.all(np.diff(full_data.node_interact_times) >= 0):
        raise RuntimeError('Full event stream is not chronological.')
    if not np.all(np.diff(train_data.node_interact_times) >= 0):
        raise RuntimeError('Training split is not chronological.')
    if not np.all(np.diff(test_data.node_interact_times) >= 0):
        raise RuntimeError('Test split is not chronological.')
    if node_features.shape != (304692, 172) or edge_features.shape != (563070, 172):
        raise RuntimeError('Unexpected Higgs feature dimensions.')
    print(f'Events: full={len(full_data.src_node_ids):,}; train={len(train_data.src_node_ids):,}; '
          f'test={len(test_data.src_node_ids):,}; new-node test={len(new_node_test_data.src_node_ids):,}')
    print(f'Host MemAvailable: {available_ram_gib():.2f} GiB')

    print('\n[2/5] Build training temporal sampler and chronological index loader...')
    train_sampler = build_self_loop_safe_sampler(train_data, NeighborSampler, args.seed)
    train_negative_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
        negative_sample_strategy='random',
    )
    train_loader = get_idx_data_loader(
        indices_list=list(range(len(train_data.src_node_ids))),
        batch_size=args.batch_size,
        shuffle=False,
    )
    print(f'Training batches: {len(train_loader):,}; chronological order preserved')
    if available_ram_gib() < args.min_host_ram_gib:
        raise RuntimeError('Host RAM fell below threshold after building training sampler.')

    print('\n[3/5] Initialize GraphMixer and MergeLayer...')
    backbone = GraphMixer(
        node_raw_features=node_features,
        edge_raw_features=edge_features,
        neighbor_sampler=train_sampler,
        time_feat_dim=100,
        num_tokens=args.num_neighbors,
        num_layers=2,
        dropout=0.1,
        device=str(device),
    )
    predictor = MergeLayer(
        input_dim1=node_features.shape[1], input_dim2=node_features.shape[1],
        hidden_dim=node_features.shape[1], output_dim=1,
    )
    model = nn.Sequential(backbone, predictor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    loss_func = nn.BCELoss()
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {parameter_count:,}')
    print(f'GPU allocated after init: {torch.cuda.memory_allocated(device) / 2**20:.1f} MiB')

    print('\n[4/5] Train one complete chronological epoch...')
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    train_losses: list[float] = []
    step_times: list[float] = []
    epoch_start = time.perf_counter()
    for batch_no, batch_indices in enumerate(train_loader, start=1):
        indices = batch_indices.numpy().astype(np.int64, copy=False)
        src = train_data.src_node_ids[indices].astype(np.int64, copy=False)
        dst = train_data.dst_node_ids[indices].astype(np.int64, copy=False)
        times = train_data.node_interact_times[indices].astype(np.float64, copy=False)
        _, neg_dst = train_negative_sampler.sample(size=len(src))

        optimizer.zero_grad(set_to_none=True)
        step_start = time.perf_counter()
        pos_src_emb, pos_dst_emb = backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
            num_neighbors=args.num_neighbors, time_gap=args.time_gap,
        )
        neg_src_emb, neg_dst_emb = backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=neg_dst.astype(np.int64, copy=False),
            node_interact_times=times, num_neighbors=args.num_neighbors, time_gap=args.time_gap,
        )
        pos_prob = predictor(input_1=pos_src_emb, input_2=pos_dst_emb).squeeze(-1).sigmoid()
        neg_prob = predictor(input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(-1).sigmoid()
        predictions = torch.cat([pos_prob, neg_prob], dim=0)
        labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
        loss = loss_func(predictions, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'Non-finite training loss at batch {batch_no}.')
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError(f'Missing or non-finite gradients at batch {batch_no}.')
        optimizer.step()
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - step_start)
        train_losses.append(float(loss.detach().item()))

        if batch_no == 1 or batch_no % 1000 == 0 or batch_no == len(train_loader):
            print(
                f'  batch {batch_no:>6}/{len(train_loader)} '
                f'loss={train_losses[-1]:.6f} step={step_times[-1]:.3f}s '
                f'RAM={available_ram_gib():.2f}GiB '
                f'VRAM={torch.cuda.memory_allocated(device) / 2**30:.3f}GiB'
            )
        del pos_src_emb, pos_dst_emb, neg_src_emb, neg_dst_emb
        del pos_prob, neg_prob, predictions, labels, loss, gradients
        if batch_no % 500 == 0:
            if available_ram_gib() < args.min_host_ram_gib:
                raise RuntimeError('Host RAM crossed safety threshold during GraphMixer training.')
            free_now, _ = torch.cuda.mem_get_info(device)
            if free_now < int(args.min_free_vram_gib * 2**30):
                raise RuntimeError('GPU free memory crossed safety threshold during GraphMixer training.')

    torch.cuda.synchronize(device)
    epoch_seconds = time.perf_counter() - epoch_start
    train_summary = {
        'updates': len(train_losses),
        'mean_batch_bce': float(np.mean(train_losses)),
        'median_batch_bce': float(np.median(train_losses)),
        'first_batch_bce': float(train_losses[0]),
        'last_batch_bce': float(train_losses[-1]),
        'mean_update_seconds': float(np.mean(step_times)),
        'epoch_seconds': float(epoch_seconds),
    }
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    print('Training summary:', json.dumps(train_summary, indent=2))
    print(f'Peak GPU memory: allocated={peak_alloc:.3f} GiB; reserved={peak_reserved:.3f} GiB')

    # Persist trained weights before beginning the test evaluation.
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_tmp = checkpoint_path.with_suffix('.pt.tmp')
    checkpoint_payload = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': {
            'dataset': 'higgs', 'model': 'GraphMixer', 'seed': args.seed,
            'epochs': 1, 'batch_size': args.batch_size,
            'negative_sampling': 'random destination replacement; source retained',
            'neighbor_sampling': 'recent', 'num_neighbors': args.num_neighbors,
            'time_gap': args.time_gap, 'time_feat_dim': 100,
            'num_tokens': args.num_neighbors, 'num_layers': 2, 'dropout': 0.1,
            'optimizer': 'Adam', 'learning_rate': args.learning_rate,
            'weight_decay': 0.0, 'precision': 'FP32',
        },
        'training_summary': train_summary,
        'raw_dataset_sha256': raw_sha,
    }
    torch.save(checkpoint_payload, checkpoint_tmp)
    os.replace(checkpoint_tmp, checkpoint_path)
    print(f'Checkpoint saved: {checkpoint_path.relative_to(ROOT)}')

    print('\n[5/5] Evaluate held-out test split once (no validation, no retraining)...')
    backbone.neighbor_sampler = None
    del train_sampler
    gc.collect()
    full_sampler = build_self_loop_safe_sampler(full_data, NeighborSampler, args.seed + 1)
    backbone.set_neighbor_sampler(full_sampler)

    train_nodes = np.unique(np.concatenate([train_data.src_node_ids, train_data.dst_node_ids]))
    trans_mask = np.isin(test_data.src_node_ids, train_nodes) & np.isin(test_data.dst_node_ids, train_nodes)
    trans_test_data = make_data_like(test_data, trans_mask)
    if len(trans_test_data.src_node_ids) + len(new_node_test_data.src_node_ids) != len(test_data.src_node_ids):
        raise RuntimeError('Transductive and new-node test subsets do not partition the test split.')

    all_test = evaluate_subset(
        name='ALL TEST', data=test_data, negative_pool_data=full_data, negative_seed=2,
        model=model, neighbor_sampler=full_sampler, batch_size=args.batch_size,
        num_neighbors=args.num_neighbors, time_gap=args.time_gap, device=device, torch=torch,
        get_idx_data_loader=get_idx_data_loader, NegativeEdgeSampler=NegativeEdgeSampler,
        get_link_prediction_metrics=get_link_prediction_metrics,
    )
    trans_test = evaluate_subset(
        name='TRANSDUCTIVE TEST (additional subset analysis)', data=trans_test_data,
        negative_pool_data=full_data, negative_seed=4, model=model,
        neighbor_sampler=full_sampler, batch_size=args.batch_size,
        num_neighbors=args.num_neighbors, time_gap=args.time_gap, device=device, torch=torch,
        get_idx_data_loader=get_idx_data_loader, NegativeEdgeSampler=NegativeEdgeSampler,
        get_link_prediction_metrics=get_link_prediction_metrics,
    )
    inductive_test = evaluate_subset(
        name='NEW-NODE INDUCTIVE TEST', data=new_node_test_data,
        negative_pool_data=new_node_test_data, negative_seed=3, model=model,
        neighbor_sampler=full_sampler, batch_size=args.batch_size,
        num_neighbors=args.num_neighbors, time_gap=args.time_gap, device=device, torch=torch,
        get_idx_data_loader=get_idx_data_loader, NegativeEdgeSampler=NegativeEdgeSampler,
        get_link_prediction_metrics=get_link_prediction_metrics,
    )

    torch.cuda.synchronize(device)
    free_after, total_after = torch.cuda.mem_get_info(device)
    report = {
        'status': 'completed',
        'experiment': 'single-seed, one-epoch GraphMixer initial baseline; one random-negative test evaluation',
        'git': {'branch': git_value('branch', '--show-current'), 'commit': git_value('rev-parse', 'HEAD')},
        'checkpoint': str(checkpoint_path.relative_to(ROOT)),
        'dataset': {
            'name': 'SNAP Higgs activity_time', 'raw_sha256': raw_sha,
            'full_events': int(len(full_data.src_node_ids)),
            'train_events': int(len(train_data.src_node_ids)),
            'test_events': int(len(test_data.src_node_ids)),
            'test_transductive_events': int(len(trans_test_data.src_node_ids)),
            'test_new_node_inductive_events': int(len(new_node_test_data.src_node_ids)),
        },
        'config': checkpoint_payload['config'],
        'training': train_summary,
        'test_random_negative': {
            'all_test': all_test,
            'transductive_test_additional_subset_analysis': trans_test,
            'new_node_inductive_test': inductive_test,
        },
        'resources': {
            'host_mem_available_gib': available_ram_gib(),
            'gpu_free_gib_after_test': free_after / 2**30,
            'gpu_total_gib': total_after / 2**30,
            'peak_allocated_gib': peak_alloc,
            'peak_reserved_gib': peak_reserved,
        },
        'notes': [
            'One complete chronological epoch; no validation was run by user preference.',
            'One held-out random-negative test evaluation after the training configuration was fixed.',
            'All-test and new-node-negative seeds match DyGLib conventions (2 and 3).',
            'Transductive-only subset is an additional diagnostic with a separate fixed seed (4).',
            'This is an initial one-epoch comparison, not a tuned multi-seed benchmark.',
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_tmp = report_path.with_suffix('.json.tmp')
    report_tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    os.replace(report_tmp, report_path)

    print('\n' + '=' * 88)
    print('GRAPHMIXER HELD-OUT TEST RESULTS')
    for key, label in [
        ('all_test', 'ALL TEST'),
        ('transductive_test_additional_subset_analysis', 'TRANSDUCTIVE'),
        ('new_node_inductive_test', 'NEW-NODE INDUCTIVE'),
    ]:
        result = report['test_random_negative'][key]
        metrics = result['global_metrics']
        print(
            f'{label:24s} events={result["events"]:>7,} '
            f'BCE={result["global_bce"]:.6f} '
            f'AP={metrics["average_precision"]:.6f} '
            f'AUC={metrics["roc_auc"]:.6f}'
        )
    print(f'Peak allocated VRAM: {peak_alloc:.3f} GiB')
    print(f'Report: {report_path.relative_to(ROOT)}')
    print('GraphMixer checkpoint and report saved; DyGFormer checkpoint untouched.')
    print('Raw and processed dataset files were not modified.')

    del model, backbone, predictor, optimizer, full_sampler
    torch.cuda.empty_cache()
    gc.collect()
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
        print(f'GRAPHMIXER RUN FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
