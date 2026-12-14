#!/usr/bin/env python3
"""One-epoch, validation-only DyGFormer baseline run for the SNAP Higgs stream.

This script intentionally does NOT call train_link_prediction.py. The upstream
entry point currently rejects dataset_name='higgs' and performs test evaluation
unconditionally after training. This runner reproduces its DyGFormer training
objective and validation functions while keeping the held-out test split unused.

It writes one checkpoint and one JSON report under checkpoints/ and outputs/.
It does not modify processed data, raw data, notebooks, or DyGLib source files.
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
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def build_self_loop_safe_sampler(data, NeighborSampler, seed: int):
    """Use DyGLib's undirected temporal adjacency, inserting self-loops once."""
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


def aggregate_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        raise RuntimeError('Evaluation returned no metrics')
    return {key: float(np.mean([item[key] for item in metrics])) for key in metrics[0]}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-size', type=int, default=16,
                   help='Positive edges per batch; 16 is the largest batch size measured so far.')
    p.add_argument('--seed', type=int, default=2020)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--min-host-ram-gib', type=float, default=4.0)
    p.add_argument('--min-free-vram-gib', type=float, default=1.5)
    p.add_argument('--checkpoint-dir', default='checkpoints/higgs/dygformer_local')
    p.add_argument('--output-dir', default='outputs/higgs/dygformer_local')
    p.add_argument('--run-name', default='dygformer_higgs_seed2020_epoch001')
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not (1 <= args.batch_size <= 16):
        raise SystemExit('For this first full-epoch run, --batch-size must be between 1 and 16.')
    if args.learning_rate <= 0:
        raise SystemExit('--learning-rate must be positive')
    if not args.run_name or any(c in args.run_name for c in '/\\'):
        raise SystemExit('--run-name must be a simple filename stem')

    try:
        import torch
        import torch.nn as nn
        from models.DyGFormer import DyGFormer
        from models.modules import MergeLayer
        from utils.DataLoader import Data, get_idx_data_loader, get_link_prediction_data
        from utils.utils import NegativeEdgeSampler, NeighborSampler, set_random_seed
        from evaluate_models_utils import evaluate_model_link_prediction
    except Exception as exc:
        print(f'IMPORT FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; refusing to run the local GPU baseline.')
    if not torch.__version__.startswith('2.14.1') or torch.version.cuda != '13.2':
        raise RuntimeError(f'Unexpected PyTorch build: {torch.__version__}, CUDA={torch.version.cuda}')

    device = torch.device('cuda:0')
    props = torch.cuda.get_device_properties(device)
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    host_ram = available_ram_gib()
    print('=' * 84)
    print('DYGLIB HIGGS: ONE-EPOCH DyGFormer BASELINE (VALIDATION ONLY)')
    print(f'Batch size: {args.batch_size} positive + {args.batch_size} negative')
    print('Epochs: 1 | Sequence length: 32 | Precision: FP32 | Optimizer: Adam')
    print('Validation: full transductive + full new-node validation')
    print('Test split: NOT EVALUATED')
    print('Stock train_link_prediction.py: NOT CALLED')
    print('=' * 84)
    print(f'Python: {sys.version.split()[0]}')
    print(f'PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}')
    print(f'GPU: {props.name}; capability={torch.cuda.get_device_capability(device)}')
    print(f'Host MemAvailable: {host_ram:.2f} GiB')
    print(f'GPU free/total: {free_vram / 2**30:.2f}/{total_vram / 2**30:.2f} GiB')
    if host_ram < args.min_host_ram_gib:
        raise RuntimeError(f'Need at least {args.min_host_ram_gib:.2f} GiB available host RAM.')
    if free_vram < int(args.min_free_vram_gib * 2**30):
        raise RuntimeError(f'Need at least {args.min_free_vram_gib:.2f} GiB free GPU memory.')

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_random_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    raw_path = ROOT / 'data/raw/higgs-activity_time.txt.gz'
    manifest_path = ROOT / 'processed_data/higgs/preprocessing_manifest.json'
    expected_paths = [
        raw_path,
        manifest_path,
        ROOT / 'processed_data/higgs/ml_higgs.csv',
        ROOT / 'processed_data/higgs/ml_higgs.npy',
        ROOT / 'processed_data/higgs/ml_higgs_node.npy',
    ]
    missing = [str(p.relative_to(ROOT)) for p in expected_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing expected Higgs artifact(s): {missing}')

    with manifest_path.open('r', encoding='utf-8') as f:
        preprocess_manifest: dict[str, Any] = json.load(f)
    raw_sha = sha256_file(raw_path)
    recorded_sha = (preprocess_manifest.get('input_sha256') or
                    preprocess_manifest.get('raw_sha256') or
                    preprocess_manifest.get('raw_file_sha256'))
    if recorded_sha and raw_sha != recorded_sha:
        raise RuntimeError('Raw dataset SHA-256 does not match the preprocessing manifest.')

    print('\n[1/5] Load actual Higgs splits through DyGLib DataLoader...')
    (node_features, edge_features, full_data, train_data, val_data, test_data,
     new_node_val_data, new_node_test_data) = get_link_prediction_data(
        dataset_name='higgs', val_ratio=0.15, test_ratio=0.15
    )
    del test_data, new_node_test_data  # loaded by the shared loader, never evaluated here
    if not np.all(np.diff(full_data.node_interact_times) >= 0):
        raise RuntimeError('Full event stream is not chronological.')
    if not np.all(np.diff(train_data.node_interact_times) >= 0):
        raise RuntimeError('Training split is not chronological.')
    if not np.all(np.diff(val_data.node_interact_times) >= 0):
        raise RuntimeError('Validation split is not chronological.')
    if node_features.dtype != np.float32 or edge_features.dtype != np.float32:
        raise RuntimeError('Expected float32 feature arrays.')
    if node_features.shape != (304692, 172) or edge_features.shape != (563070, 172):
        raise RuntimeError(f'Unexpected feature shapes: nodes={node_features.shape}, edges={edge_features.shape}')
    if int(train_data.edge_ids.min()) < 1 or int(train_data.edge_ids.max()) >= edge_features.shape[0]:
        raise RuntimeError('Training edge IDs do not index the edge feature matrix.')
    max_node_id = int(max(full_data.src_node_ids.max(), full_data.dst_node_ids.max()))
    if max_node_id >= node_features.shape[0]:
        raise RuntimeError('Node IDs do not index the node feature matrix.')
    print(f'Full events: {len(full_data.src_node_ids):,}')
    print(f'Train events: {len(train_data.src_node_ids):,}')
    print(f'Validation events: {len(val_data.src_node_ids):,}')
    print(f'New-node validation events: {len(new_node_val_data.src_node_ids):,}')
    print(f'Features: nodes={node_features.shape}, edges={edge_features.shape}')

    print('\n[2/5] Build training temporal sampler and chronological loader...')
    train_sampler = build_self_loop_safe_sampler(train_data, NeighborSampler, args.seed)
    train_negative_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
        negative_sample_strategy='random',
        seed=args.seed,
    )
    train_loader = get_idx_data_loader(
        indices_list=list(range(len(train_data.src_node_ids))),
        batch_size=args.batch_size,
        shuffle=False,
    )
    print(f'Training batches: {len(train_loader):,}')
    print(f'Host MemAvailable: {available_ram_gib():.2f} GiB')
    if available_ram_gib() < args.min_host_ram_gib:
        raise RuntimeError('Host RAM fell below threshold after building training data/sampler.')

    print('\n[3/5] Initialize the stock DyGFormer architecture and Adam optimizer...')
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
    print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    print(f'GPU allocated: {torch.cuda.memory_allocated(device) / 2**20:.1f} MiB')

    print('\n[4/5] Train exactly one complete chronological epoch...')
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    train_losses: list[float] = []
    update_seconds: list[float] = []
    epoch_start = time.perf_counter()
    for batch_idx, batch_indices in enumerate(train_loader, start=1):
        indices = batch_indices.numpy().astype(np.int64, copy=False)
        src = train_data.src_node_ids[indices].astype(np.int64, copy=False)
        dst = train_data.dst_node_ids[indices].astype(np.int64, copy=False)
        times = train_data.node_interact_times[indices].astype(np.float64, copy=False)
        _, neg_dst = train_negative_sampler.sample(size=len(src))
        neg_src = src

        optimizer.zero_grad(set_to_none=True)
        step_start = time.perf_counter()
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
        loss = loss_func(predictions, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'Non-finite training loss at batch {batch_idx}.')
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads):
            raise RuntimeError(f'Missing or non-finite gradients at batch {batch_idx}.')
        optimizer.step()
        torch.cuda.synchronize(device)
        step_seconds = time.perf_counter() - step_start
        update_seconds.append(step_seconds)
        train_losses.append(float(loss.detach().item()))

        if batch_idx == 1 or batch_idx % 1000 == 0 or batch_idx == len(train_loader):
            print(
                f'  batch {batch_idx:>6}/{len(train_loader)} '
                f'loss={train_losses[-1]:.6f} '
                f'pos={pos_prob.detach().mean().item():.4f} '
                f'neg={neg_prob.detach().mean().item():.4f} '
                f'step={step_seconds:.3f}s '
                f'RAM={available_ram_gib():.2f}GiB '
                f'VRAM={torch.cuda.memory_allocated(device) / 2**30:.3f}GiB'
            )
        del pos_src_emb, pos_dst_emb, neg_src_emb, neg_dst_emb
        del pos_prob, neg_prob, predictions, labels, loss, grads

        if batch_idx % 1000 == 0 and available_ram_gib() < args.min_host_ram_gib:
            raise RuntimeError('Host RAM crossed the safety threshold during training.')

    torch.cuda.synchronize(device)
    epoch_seconds = time.perf_counter() - epoch_start
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    train_summary = {
        'updates': len(train_losses),
        'mean_batch_bce': float(np.mean(train_losses)),
        'median_batch_bce': float(np.median(train_losses)),
        'first_batch_bce': float(train_losses[0]),
        'last_batch_bce': float(train_losses[-1]),
        'mean_update_seconds': float(np.mean(update_seconds)),
        'epoch_seconds': float(epoch_seconds),
    }
    print('Training summary:', json.dumps(train_summary, indent=2))
    print(f'Peak GPU memory: allocated={peak_alloc:.3f} GiB; reserved={peak_reserved:.3f} GiB')

    print('\n[5/5] Full validation and new-node validation (no test evaluation)...')
    # Release the train adjacency before constructing the full temporal context.
    backbone.neighbor_sampler = None
    del train_sampler
    gc.collect()
    full_sampler = build_self_loop_safe_sampler(full_data, NeighborSampler, args.seed + 1)
    backbone.set_neighbor_sampler(full_sampler)

    # The upstream loader's val_data contains ALL validation-period events.
    # Its new_node_val_data is a subset involving at least one node absent from
    # train_data. Construct the disjoint transductive complement explicitly.
    train_node_ids = np.unique(np.concatenate([train_data.src_node_ids, train_data.dst_node_ids]))
    transductive_mask = (
        np.isin(val_data.src_node_ids, train_node_ids)
        & np.isin(val_data.dst_node_ids, train_node_ids)
    )
    transductive_val_data = Data(
        src_node_ids=val_data.src_node_ids[transductive_mask],
        dst_node_ids=val_data.dst_node_ids[transductive_mask],
        node_interact_times=val_data.node_interact_times[transductive_mask],
        edge_ids=val_data.edge_ids[transductive_mask],
        labels=val_data.labels[transductive_mask],
    )
    if len(transductive_val_data.src_node_ids) + len(new_node_val_data.src_node_ids) != len(val_data.src_node_ids):
        raise RuntimeError('Transductive and new-node validation partitions do not cover validation exactly.')
    if len(transductive_val_data.src_node_ids) == 0 or len(new_node_val_data.src_node_ids) == 0:
        raise RuntimeError('One of the validation partitions is empty.')

    all_val_loader = get_idx_data_loader(
        indices_list=list(range(len(val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False
    )
    transductive_val_loader = get_idx_data_loader(
        indices_list=list(range(len(transductive_val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False
    )
    new_node_val_loader = get_idx_data_loader(
        indices_list=list(range(len(new_node_val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False
    )
    all_val_negative_sampler = NegativeEdgeSampler(
        src_node_ids=full_data.src_node_ids, dst_node_ids=full_data.dst_node_ids,
        negative_sample_strategy='random', seed=0,
    )
    transductive_negative_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids, dst_node_ids=train_data.dst_node_ids,
        negative_sample_strategy='random', seed=7,
    )
    new_node_val_negative_sampler = NegativeEdgeSampler(
        src_node_ids=new_node_val_data.src_node_ids, dst_node_ids=new_node_val_data.dst_node_ids,
        negative_sample_strategy='random', seed=1,
    )

    all_val_losses, all_val_metrics = evaluate_model_link_prediction(
        model_name='DyGFormer', model=model, neighbor_sampler=full_sampler,
        evaluate_idx_data_loader=all_val_loader,
        evaluate_neg_edge_sampler=all_val_negative_sampler,
        evaluate_data=val_data, loss_func=loss_func,
        num_neighbors=20, time_gap=2000,
    )
    model[0].set_neighbor_sampler(full_sampler)
    trans_val_losses, trans_val_metrics = evaluate_model_link_prediction(
        model_name='DyGFormer', model=model, neighbor_sampler=full_sampler,
        evaluate_idx_data_loader=transductive_val_loader,
        evaluate_neg_edge_sampler=transductive_negative_sampler,
        evaluate_data=transductive_val_data, loss_func=loss_func,
        num_neighbors=20, time_gap=2000,
    )
    model[0].set_neighbor_sampler(full_sampler)
    new_val_losses, new_val_metrics = evaluate_model_link_prediction(
        model_name='DyGFormer', model=model, neighbor_sampler=full_sampler,
        evaluate_idx_data_loader=new_node_val_loader,
        evaluate_neg_edge_sampler=new_node_val_negative_sampler,
        evaluate_data=new_node_val_data, loss_func=loss_func,
        num_neighbors=20, time_gap=2000,
    )
    val_summary = {
        'all_validation_upstream_protocol': {
            'mean_batch_bce': float(np.mean(all_val_losses)),
            'metrics_mean_over_batches': aggregate_metrics(all_val_metrics),
            'evaluated_events': int(len(val_data.src_node_ids)),
        },
        'transductive_only': {
            'definition': 'Both endpoints appeared in the training split.',
            'mean_batch_bce': float(np.mean(trans_val_losses)),
            'metrics_mean_over_batches': aggregate_metrics(trans_val_metrics),
            'evaluated_events': int(len(transductive_val_data.src_node_ids)),
        },
        'new_node_inductive': {
            'definition': 'At least one endpoint did not appear in the training split.',
            'mean_batch_bce': float(np.mean(new_val_losses)),
            'metrics_mean_over_batches': aggregate_metrics(new_val_metrics),
            'evaluated_events': int(len(new_node_val_data.src_node_ids)),
        },
    }
    print('Validation summary:', json.dumps(val_summary, indent=2))

    torch.cuda.synchronize(device)
    free_after, total_after = torch.cuda.mem_get_info(device)
    resource_summary = {
        'host_mem_available_gib': available_ram_gib(),
        'gpu_free_gib': free_after / 2**30,
        'gpu_total_gib': total_after / 2**30,
        'peak_allocated_gib': peak_alloc,
        'peak_reserved_gib': peak_reserved,
    }
    if resource_summary['host_mem_available_gib'] < args.min_host_ram_gib:
        raise RuntimeError('Host RAM below threshold after validation.')

    checkpoint_dir = ROOT / args.checkpoint_dir
    output_dir = ROOT / args.output_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f'{args.run_name}.pt'
    report_path = output_dir / f'{args.run_name}.json'
    if checkpoint_path.exists() or report_path.exists():
        raise FileExistsError(
            f'Refusing to overwrite existing run artifacts: {checkpoint_path} or {report_path}. '
            'Choose a new --run-name.'
        )

    config = {
        'dataset': 'higgs', 'model': 'DyGFormer', 'seed': args.seed,
        'epochs': 1, 'batch_size': args.batch_size,
        'negative_sampling': 'random destination replacement; source retained',
        'neighbor_sampling': 'recent', 'sequence_length': 32,
        'time_feat_dim': 100, 'channel_embedding_dim': 50,
        'patch_size': 1, 'num_layers': 2, 'num_heads': 2, 'dropout': 0.1,
        'optimizer': 'Adam', 'learning_rate': args.learning_rate,
        'weight_decay': 0.0, 'precision': 'FP32',
        'validation': 'all-validation upstream protocol plus disjoint transductive-only and new-node inductive subsets',
        'test_evaluation': False,
    }
    report = {
        'status': 'completed',
        'config': config,
        'git': {'branch': git_value('branch', '--show-current'), 'commit': git_value('rev-parse', 'HEAD')},
        'raw_dataset_sha256': raw_sha,
        'preprocessing_manifest_path': str(manifest_path.relative_to(ROOT)),
        'split_sizes': {
            'full': int(len(full_data.src_node_ids)),
            'train': int(len(train_data.src_node_ids)),
            'validation': int(len(val_data.src_node_ids)),
            'new_node_validation': int(len(new_node_val_data.src_node_ids)),
        },
        'training': train_summary,
        'validation': val_summary,
        'resources': resource_summary,
        'notes': [
            'One complete chronological training epoch.',
            'Metrics are means of per-batch metrics, matching the upstream evaluator aggregation style.',
            'Held-out test split was not evaluated.',
            'This is a local baseline execution, not a three-seed benchmark.',
        ],
    }

    checkpoint_tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + '.tmp')
    report_tmp = report_path.with_suffix(report_path.suffix + '.tmp')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'training_summary': train_summary,
        'validation_summary': val_summary,
        'raw_dataset_sha256': raw_sha,
    }, checkpoint_tmp)
    report_tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    os.replace(checkpoint_tmp, checkpoint_path)
    os.replace(report_tmp, report_path)

    print('\nONE-EPOCH BASELINE RUN PASSED')
    print(f'Checkpoint: {checkpoint_path.relative_to(ROOT)}')
    print(f'Report:     {report_path.relative_to(ROOT)}')
    print('Test split was not evaluated.')
    print('Raw and processed dataset files were not modified.')

    del optimizer, loss_func, model, backbone, predictor, full_sampler
    del train_negative_sampler, all_val_negative_sampler, transductive_negative_sampler, new_node_val_negative_sampler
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
        print(f'ONE-EPOCH RUN FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
