#!/usr/bin/env python3
"""Evaluate a saved one-epoch DyGFormer Higgs checkpoint on the held-out test split.

This script does NOT train, tune, or modify the checkpoint. It evaluates the full
chronological test split once under DyGLib's random-negative protocol, plus its
transductive complement and the official new-node inductive subset. It reports
both pooled/global AP and ROC-AUC (the primary aggregate) and mean per-batch
metrics (for comparison with the existing validation report).

The full-graph temporal neighbor sampler is used as in DyGLib. Neighbor lookup
uses searchsorted(left), therefore only events with timestamp strictly less than
the query timestamp can enter the history. Same-timestamp events are excluded.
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
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def build_self_loop_safe_sampler(data, NeighborSampler, seed: int):
    """DyGLib recent-neighbor sampler, with each self-loop inserted once."""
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


def evaluate_subset(
    *, name: str, data, negative_pool_data, negative_seed: int,
    model, neighbor_sampler, batch_size: int, device, torch,
    get_idx_data_loader, NegativeEdgeSampler, get_link_prediction_metrics,
    loss_func,
) -> dict[str, Any]:
    """Evaluate a chronological subset, retaining all scores for pooled metrics."""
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
    total_bce_sum = 0.0
    total_label_count = 0
    pos_probability_sum = 0.0
    neg_probability_sum = 0.0
    started = time.perf_counter()

    with torch.no_grad():
        for batch_no, batch_indices in enumerate(index_loader, start=1):
            idx = batch_indices.numpy().astype(np.int64, copy=False)
            src = data.src_node_ids[idx].astype(np.int64, copy=False)
            dst = data.dst_node_ids[idx].astype(np.int64, copy=False)
            times = data.node_interact_times[idx].astype(np.float64, copy=False)

            # Match DyGLib's random-negative protocol: retain the positive source
            # node and replace its destination with a randomly sampled destination.
            _, sampled_neg_dst = negative_sampler.sample(size=len(src))
            neg_src = src

            pos_src_emb, pos_dst_emb = model[0].compute_src_dst_node_temporal_embeddings(
                src_node_ids=src, dst_node_ids=dst, node_interact_times=times
            )
            neg_src_emb, neg_dst_emb = model[0].compute_src_dst_node_temporal_embeddings(
                src_node_ids=neg_src, dst_node_ids=sampled_neg_dst.astype(np.int64, copy=False),
                node_interact_times=times,
            )
            pos_prob = model[1](input_1=pos_src_emb, input_2=pos_dst_emb).squeeze(-1).sigmoid()
            neg_prob = model[1](input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(-1).sigmoid()
            predictions = torch.cat([pos_prob, neg_prob], dim=0)
            labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
            bce = loss_func(predictions, labels)
            if not torch.isfinite(bce).item():
                raise RuntimeError(f'{name}: non-finite BCE at batch {batch_no}')

            batch_bces.append(float(bce.item()))
            batch_metrics.append(get_link_prediction_metrics(predictions, labels))
            pred_cpu = predictions.detach().cpu().numpy().astype(np.float32, copy=False)
            labels_cpu = labels.detach().cpu().numpy().astype(np.int8, copy=False)
            all_predictions.append(pred_cpu)
            all_labels.append(labels_cpu)
            total_bce_sum += float(torch.nn.functional.binary_cross_entropy(
                predictions, labels, reduction='sum'
            ).item())
            total_label_count += int(labels.numel())
            pos_probability_sum += float(pos_prob.sum().item())
            neg_probability_sum += float(neg_prob.sum().item())

            if batch_no == 1 or batch_no % 1000 == 0 or batch_no == len(index_loader):
                print(
                    f'  {name}: batch {batch_no:,}/{len(index_loader):,}; '
                    f'BCE={bce.item():.5f}; '
                    f'RAM={available_ram_gib():.2f} GiB; '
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
    elapsed = time.perf_counter() - started

    result = {
        'events': int(n_events),
        'positive_examples': int(n_events),
        'negative_examples': int(n_events),
        'negative_sampling': 'DyGLib random destination replacement; source retained',
        'negative_sampler_seed': int(negative_seed),
        'global_bce': float(total_bce_sum / total_label_count),
        'mean_batch_bce': float(np.mean(batch_bces)),
        'global_metrics': {k: float(v) for k, v in pooled_metrics.items()},
        'mean_batch_metrics': mean_batch_metrics,
        'mean_positive_probability': float(pos_probability_sum / n_events),
        'mean_negative_probability': float(neg_probability_sum / n_events),
        'batches': int(len(batch_bces)),
        'elapsed_seconds': float(elapsed),
    }
    del predictions_np, labels_np, all_predictions, all_labels
    gc.collect()
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--checkpoint',
        default='checkpoints/higgs/dygformer_local/dygformer_higgs_seed2020_epoch001.pt',
    )
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--min-host-ram-gib', type=float, default=4.0)
    p.add_argument('--min-free-vram-gib', type=float, default=1.5)
    p.add_argument('--output-dir', default='outputs/higgs/dygformer_local')
    p.add_argument(
        '--run-name',
        default='dygformer_higgs_seed2020_epoch001_test_random_neg_seed2',
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.batch_size > 64:
        raise SystemExit('--batch-size must be between 1 and 64')
    if not args.run_name or any(c in args.run_name for c in '/\\'):
        raise SystemExit('--run-name must be a simple filename stem')

    checkpoint_path = (ROOT / args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    try:
        import torch
        import torch.nn as nn
        from models.DyGFormer import DyGFormer
        from models.modules import MergeLayer
        from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
        from utils.metrics import get_link_prediction_metrics
        from utils.utils import NegativeEdgeSampler, NeighborSampler, set_random_seed
    except Exception as exc:
        raise RuntimeError(f'Could not import required DyGLib/PyTorch components: {exc}') from exc

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; refusing to run test evaluation.')
    if not torch.__version__.startswith('2.14.1') or torch.version.cuda != '13.2':
        raise RuntimeError(f'Unexpected PyTorch build: {torch.__version__}, CUDA={torch.version.cuda}')

    device = torch.device('cuda:0')
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    host_ram = available_ram_gib()
    props = torch.cuda.get_device_properties(device)

    print('=' * 84)
    print('DYGLIB HIGGS: HELD-OUT TEST EVALUATION')
    print(f'Checkpoint: {checkpoint_path.relative_to(ROOT)}')
    print(f'Batch size: {args.batch_size}')
    print('Training: NOT RUN | Validation: NOT RUN | Test: ONCE')
    print('Protocol: DyGLib random negatives; global pooled AP/AUC plus mean-batch metrics')
    print('=' * 84)
    print(f'PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}')
    print(f'GPU: {props.name}; capability={torch.cuda.get_device_capability(device)}')
    print(f'Host MemAvailable: {host_ram:.2f} GiB')
    print(f'GPU free/total: {free_vram / 2**30:.2f}/{total_vram / 2**30:.2f} GiB')
    if host_ram < args.min_host_ram_gib:
        raise RuntimeError(f'Need at least {args.min_host_ram_gib:.2f} GiB available host RAM.')
    if free_vram < int(args.min_free_vram_gib * 2**30):
        raise RuntimeError(f'Need at least {args.min_free_vram_gib:.2f} GiB free GPU memory.')

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_random_seed(2020)
    random.seed(2020)
    np.random.seed(2020)

    raw_path = ROOT / 'data/raw/higgs-activity_time.txt.gz'
    manifest_path = ROOT / 'processed_data/higgs/preprocessing_manifest.json'
    with manifest_path.open('r', encoding='utf-8') as f:
        manifest = json.load(f)
    raw_sha = sha256_file(raw_path)
    recorded_sha = (
        manifest.get('input_sha256') or manifest.get('raw_sha256')
        or manifest.get('raw_file_sha256')
    )
    if recorded_sha and raw_sha != recorded_sha:
        raise RuntimeError('Raw dataset SHA-256 does not match the preprocessing manifest.')

    # weights_only=True avoids unpickling arbitrary Python objects from a checkpoint.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint.get('config', {})
    if config.get('dataset') != 'higgs' or config.get('model') != 'DyGFormer':
        raise RuntimeError(f'Unexpected checkpoint config: {config}')
    if checkpoint.get('raw_dataset_sha256') != raw_sha:
        raise RuntimeError('Checkpoint raw-dataset checksum does not match current raw data.')
    if config.get('precision') != 'FP32':
        raise RuntimeError('Checkpoint is not the expected FP32 baseline.')
    if int(config.get('sequence_length', -1)) != 32:
        raise RuntimeError('Checkpoint sequence length is not 32; refusing architecture mismatch.')

    print('\n[1/4] Load canonical Higgs splits...')
    node_features, edge_features, full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data = \
        get_link_prediction_data(dataset_name='higgs', val_ratio=0.15, test_ratio=0.15)
    del val_data, new_node_val_data
    if len(test_data.src_node_ids) == 0 or len(new_node_test_data.src_node_ids) == 0:
        raise RuntimeError('Test or new-node test split is empty.')
    if not np.all(np.diff(test_data.node_interact_times) >= 0):
        raise RuntimeError('Test split is not chronologically sorted.')
    if node_features.shape != (304692, 172) or edge_features.shape != (563070, 172):
        raise RuntimeError('Feature dimensions do not match the verified Higgs preprocessing.')

    train_nodes = np.unique(np.concatenate([train_data.src_node_ids, train_data.dst_node_ids]))
    trans_mask = (
        np.isin(test_data.src_node_ids, train_nodes)
        & np.isin(test_data.dst_node_ids, train_nodes)
    )
    trans_test_data = type(test_data)(
        src_node_ids=test_data.src_node_ids[trans_mask],
        dst_node_ids=test_data.dst_node_ids[trans_mask],
        node_interact_times=test_data.node_interact_times[trans_mask],
        edge_ids=test_data.edge_ids[trans_mask],
        labels=test_data.labels[trans_mask],
    )
    if len(trans_test_data.src_node_ids) + len(new_node_test_data.src_node_ids) != len(test_data.src_node_ids):
        raise RuntimeError('Transductive and new-node test partitions do not cover the test split exactly.')
    if len(trans_test_data.src_node_ids) == 0:
        raise RuntimeError('Transductive test partition is empty.')
    print(f'Full test events: {len(test_data.src_node_ids):,}')
    print(f'Transductive test events: {len(trans_test_data.src_node_ids):,}')
    print(f'New-node inductive test events: {len(new_node_test_data.src_node_ids):,}')
    print(f'Host MemAvailable: {available_ram_gib():.2f} GiB')

    print('\n[2/4] Build full-history temporal sampler...')
    full_sampler = build_self_loop_safe_sampler(full_data, NeighborSampler, seed=1)
    if available_ram_gib() < args.min_host_ram_gib:
        raise RuntimeError('Host RAM fell below threshold after building the full-history sampler.')

    print('\n[3/4] Reconstruct model and load trained checkpoint...')
    backbone = DyGFormer(
        node_raw_features=node_features,
        edge_raw_features=edge_features,
        neighbor_sampler=full_sampler,
        time_feat_dim=int(config['time_feat_dim']),
        channel_embedding_dim=int(config['channel_embedding_dim']),
        patch_size=int(config['patch_size']),
        num_layers=int(config['num_layers']),
        num_heads=int(config['num_heads']),
        dropout=float(config['dropout']),
        max_input_sequence_length=int(config['sequence_length']),
        device=str(device),
    )
    predictor = MergeLayer(
        input_dim1=node_features.shape[1], input_dim2=node_features.shape[1],
        hidden_dim=node_features.shape[1], output_dim=1,
    )
    model = nn.Sequential(backbone, predictor).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    print(f'GPU allocated: {torch.cuda.memory_allocated(device) / 2**20:.1f} MiB')

    print('\n[4/4] Evaluate the held-out test split (each subset once)...')
    loss_func = nn.BCELoss()
    torch.cuda.reset_peak_memory_stats(device)
    test_all = evaluate_subset(
        name='ALL TEST', data=test_data, negative_pool_data=full_data,
        negative_seed=2, model=model, neighbor_sampler=full_sampler,
        batch_size=args.batch_size, device=device, torch=torch,
        get_idx_data_loader=get_idx_data_loader, NegativeEdgeSampler=NegativeEdgeSampler,
        get_link_prediction_metrics=get_link_prediction_metrics, loss_func=loss_func,
    )
    test_transductive = evaluate_subset(
        name='TRANSDUCTIVE TEST', data=trans_test_data, negative_pool_data=full_data,
        negative_seed=4, model=model, neighbor_sampler=full_sampler,
        batch_size=args.batch_size, device=device, torch=torch,
        get_idx_data_loader=get_idx_data_loader, NegativeEdgeSampler=NegativeEdgeSampler,
        get_link_prediction_metrics=get_link_prediction_metrics, loss_func=loss_func,
    )
    test_inductive = evaluate_subset(
        name='NEW-NODE INDUCTIVE TEST', data=new_node_test_data,
        negative_pool_data=new_node_test_data, negative_seed=3,
        model=model, neighbor_sampler=full_sampler,
        batch_size=args.batch_size, device=device, torch=torch,
        get_idx_data_loader=get_idx_data_loader, NegativeEdgeSampler=NegativeEdgeSampler,
        get_link_prediction_metrics=get_link_prediction_metrics, loss_func=loss_func,
    )

    torch.cuda.synchronize(device)
    free_after, total_after = torch.cuda.mem_get_info(device)
    results = {
        'status': 'completed',
        'experiment': 'single-seed, one-epoch vanilla DyGFormer preliminary test evaluation',
        'checkpoint': str(checkpoint_path.relative_to(ROOT)),
        'checkpoint_training_config': config,
        'dataset': {
            'name': 'SNAP Higgs activity_time',
            'raw_sha256': raw_sha,
            'full_events': int(len(full_data.src_node_ids)),
            'train_events': int(len(train_data.src_node_ids)),
            'test_events': int(len(test_data.src_node_ids)),
            'test_transductive_events': int(len(trans_test_data.src_node_ids)),
            'test_new_node_inductive_events': int(len(new_node_test_data.src_node_ids)),
            'split': 'DyGLib 70/15/15 temporal quantile split with held-out 10% new-node set',
        },
        'evaluation_protocol': {
            'model': 'DyGFormer',
            'batch_size': int(args.batch_size),
            'neighbor_sampler': 'recent, self-loops inserted once',
            'history': 'full event graph with strict timestamp < query_time neighbor lookup',
            'negative_sampling': 'DyGLib random destination replacement, positive source retained',
            'negative_seeds': {'all_test': 2, 'transductive_test': 4, 'new_node_inductive_test': 3},
            'metrics': 'global pooled AP/ROC-AUC and global BCE; mean per-batch values also reported',
            'test_evaluated_once': True,
            'training_or_validation_run': False,
        },
        'test_results': {
            'all_test': test_all,
            'transductive_only': test_transductive,
            'new_node_inductive': test_inductive,
        },
        'resources': {
            'host_mem_available_gib_after': available_ram_gib(),
            'gpu_free_gib_after': free_after / 2**30,
            'gpu_total_gib': total_after / 2**30,
            'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30,
            'gpu_peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30,
        },
        'git': {'branch': git_value('branch', '--show-current'), 'commit': git_value('rev-parse', 'HEAD')},
        'interpretation': [
            'This is a preliminary test result from a one-epoch checkpoint, not a tuned or multi-seed benchmark.',
            'Global pooled AP and ROC-AUC are the primary reported metrics; mean per-batch metrics are included only for comparability with the prior validation report.',
            'The random-negative protocol follows DyGLib; random destinations are not filtered against every observed positive edge at every time.',
            'No test score should be used to select hyperparameters or epochs.',
        ],
    }

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{args.run_name}.json'
    if output_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing test report: {output_path}')
    tmp_path = output_path.with_suffix('.json.tmp')
    tmp_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    os.replace(tmp_path, output_path)

    print('\n' + '=' * 84)
    print('HELD-OUT TEST RESULTS')
    print('=' * 84)
    for label, item in [
        ('ALL TEST', test_all),
        ('TRANSDUCTIVE', test_transductive),
        ('NEW-NODE INDUCTIVE', test_inductive),
    ]:
        gm = item['global_metrics']
        print(
            f'{label:20s} events={item["events"]:>7,} '
            f'BCE={item["global_bce"]:.6f} '
            f'AP={gm["average_precision"]:.6f} '
            f'AUC={gm["roc_auc"]:.6f}'
        )
    print(f'Peak allocated VRAM: {results["resources"]["gpu_peak_allocated_gib"]:.3f} GiB')
    print(f'Report saved: {output_path.relative_to(ROOT)}')
    print('Checkpoint and dataset files were not modified.')

    del model, backbone, predictor, full_sampler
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
        print(f'TEST EVALUATION FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
