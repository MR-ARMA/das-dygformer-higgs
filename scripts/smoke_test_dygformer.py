#!/usr/bin/env python3
"""One-positive/one-negative DyGFormer GPU smoke test for the Higgs dataset.

Save as scripts/smoke_test_dygformer.py and run from the repository root:
    python scripts/smoke_test_dygformer.py

This is deliberately NOT train_link_prediction.py. It performs exactly one
forward/loss/backward/Adam update using DyGLib's actual Higgs data loader,
DyGFormer implementation, MergeLayer, and negative-edge sampler. It writes no
checkpoint, log, prediction file, or dataset artifact.

Initial fixed configuration is intentionally small:
    batch size = 1 positive edge + 1 sampled negative edge
    sequence length = 32; patch size = 1
    layers = 2; heads = 2; channel embedding = 50
    FP32; no autocast; no gradient accumulation
"""
from __future__ import annotations

import gc
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def select_event_with_history(train_data):
    """Select the earliest non-self-loop edge whose endpoints both have
    at least one interaction at a strictly earlier timestamp.
    """
    seen: set[int] = set()
    times = train_data.node_interact_times
    src = train_data.src_node_ids
    dst = train_data.dst_node_ids
    start = 0
    while start < len(times):
        end = start + 1
        while end < len(times) and times[end] == times[start]:
            end += 1
        for idx in range(start, end):
            s, d = int(src[idx]), int(dst[idx])
            if s != d and s in seen and d in seen:
                return idx
        # All events at a timestamp become historical only after evaluating
        # the complete timestamp group.
        for idx in range(start, end):
            seen.add(int(src[idx]))
            seen.add(int(dst[idx]))
        start = end
    raise RuntimeError("Could not find a non-self-loop training edge with prior history on both endpoints")


def build_self_loop_safe_sampler(train_data, NeighborSampler):
    """Use DyGLib's NeighborSampler class but avoid adding self-loops twice.

    Upstream get_neighbor_sampler appends both directions unconditionally;
    for source==destination this duplicates that event in the same list.
    This local adjacency builder avoids changing upstream source files.
    """
    max_node_id = int(max(train_data.src_node_ids.max(), train_data.dst_node_ids.max()))
    adj_list = [[] for _ in range(max_node_id + 1)]
    for src, dst, edge_id, timestamp in zip(
        train_data.src_node_ids,
        train_data.dst_node_ids,
        train_data.edge_ids,
        train_data.node_interact_times,
    ):
        s, d = int(src), int(dst)
        item_forward = (d, int(edge_id), float(timestamp))
        adj_list[s].append(item_forward)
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


def main() -> int:
    try:
        import torch
        import torch.nn as nn

        from models.DyGFormer import DyGFormer
        from models.modules import MergeLayer
        from utils.DataLoader import get_link_prediction_data
        from utils.utils import NeighborSampler, NegativeEdgeSampler, set_random_seed
    except Exception as exc:
        print("IMPORT FAILED:", repr(exc), file=sys.stderr)
        return 2

    print("=" * 72)
    print("DYGLIB HIGGS: SINGLE-BATCH GPU SMOKE TEST")
    print("Project root:", ROOT)
    print("No trainer entry point will be called.")
    print("=" * 72)

    if not torch.cuda.is_available():
        print("STOP: torch.cuda.is_available() is False. No model was created.", file=sys.stderr)
        return 2
    if not torch.__version__.startswith("2.14.1"):
        print(f"STOP: expected PyTorch 2.14.1, found {torch.__version__}.", file=sys.stderr)
        return 2
    if torch.version.cuda != "13.2":
        print(f"STOP: expected CUDA runtime 13.2, found {torch.version.cuda}.", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("GPU:", props.name)
    print("Compute capability:", torch.cuda.get_device_capability(device))
    print(f"VRAM total/free: {total_bytes / 2**30:.2f} / {free_bytes / 2**30:.2f} GiB")

    # Keep a generous reserve for the desktop, CUDA context, and model workspace.
    min_free_bytes = int(1.5 * (1024 ** 3))
    if free_bytes < min_free_bytes:
        print("STOP: less than 1.5 GiB GPU memory is free. Close GPU-heavy applications and rerun.", file=sys.stderr)
        return 2

    # Prevent uncontrolled CPU thread oversubscription on the laptop.
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_random_seed(2020)
    random.seed(2020)
    np.random.seed(2020)

    print("\n[1/6] Loading the real Higgs data through DyGLib DataLoader...")
    (
        node_raw_features,
        edge_raw_features,
        full_data,
        train_data,
        val_data,
        test_data,
        new_node_val_data,
        new_node_test_data,
    ) = get_link_prediction_data(dataset_name="higgs", val_ratio=0.15, test_ratio=0.15)

    if min(len(train_data.src_node_ids), len(val_data.src_node_ids), len(test_data.src_node_ids)) == 0:
        raise RuntimeError("At least one chronological split is empty")
    if not np.all(np.diff(full_data.node_interact_times) >= 0):
        raise RuntimeError("Full event stream is not chronologically sorted")
    if int(full_data.edge_ids.min()) < 1 or int(full_data.edge_ids.max()) >= edge_raw_features.shape[0]:
        raise RuntimeError("Edge IDs do not index the edge feature matrix")
    max_node_id = int(max(full_data.src_node_ids.max(), full_data.dst_node_ids.max()))
    if max_node_id >= node_raw_features.shape[0]:
        raise RuntimeError("Node IDs do not index the node feature matrix")
    if node_raw_features.dtype != np.float32 or edge_raw_features.dtype != np.float32:
        raise RuntimeError("Expected float32 node and edge feature arrays")
    if node_raw_features.shape[1] != 172 or edge_raw_features.shape[1] != 172:
        raise RuntimeError("Expected 172-dimensional node and edge feature arrays")

    print("Feature arrays:", node_raw_features.shape, edge_raw_features.shape)
    print("Split counts:", {
        "train": len(train_data.src_node_ids),
        "validation": len(val_data.src_node_ids),
        "test": len(test_data.src_node_ids),
        "new_node_validation": len(new_node_val_data.src_node_ids),
        "new_node_test": len(new_node_test_data.src_node_ids),
    })

    print("\n[2/6] Building the temporal training neighbor sampler...")
    neighbor_sampler = build_self_loop_safe_sampler(train_data, NeighborSampler)

    print("\n[3/6] Selecting one causal training interaction and sampling one negative...")
    selected = select_event_with_history(train_data)
    batch_src = train_data.src_node_ids[selected:selected + 1].astype(np.int64, copy=False)
    batch_dst = train_data.dst_node_ids[selected:selected + 1].astype(np.int64, copy=False)
    batch_times = train_data.node_interact_times[selected:selected + 1].astype(np.float64, copy=False)
    batch_edge_ids = train_data.edge_ids[selected:selected + 1].astype(np.int64, copy=False)

    # Confirm the queried endpoints have only strictly earlier history.
    hist_nodes, hist_edges, hist_times = neighbor_sampler.get_all_first_hop_neighbors(
        node_ids=np.concatenate([batch_src, batch_dst]),
        node_interact_times=np.concatenate([batch_times, batch_times]),
    )
    if not hist_nodes[0].size or not hist_nodes[1].size:
        raise RuntimeError("Selected event unexpectedly has an empty endpoint history")
    if not np.all(hist_times[0] < batch_times[0]) or not np.all(hist_times[1] < batch_times[0]):
        raise RuntimeError("Causality check failed: a neighbor is not strictly earlier than the query")

    negative_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
        negative_sample_strategy="random",
        seed=2020,
    )
    _, batch_neg_dst = negative_sampler.sample(size=1)
    batch_neg_src = batch_src.copy()  # matches the stock DyGFormer trainer's negative-pair construction

    print("Selected train row:", selected)
    print("Timestamp:", int(batch_times[0]))
    print("Positive edge:", int(batch_src[0]), "->", int(batch_dst[0]))
    print("Negative edge:", int(batch_neg_src[0]), "->", int(batch_neg_dst[0]))
    print("Strictly historical neighbors (src/dst):", len(hist_nodes[0]), len(hist_nodes[1]))
    print("Event edge feature row:", int(batch_edge_ids[0]))

    print("\n[4/6] Initializing the actual DyGFormer + link predictor on CUDA...")
    torch.cuda.reset_peak_memory_stats(device)
    dynamic_backbone = DyGFormer(
        node_raw_features=node_raw_features,
        edge_raw_features=edge_raw_features,
        neighbor_sampler=neighbor_sampler,
        time_feat_dim=100,
        channel_embedding_dim=50,
        patch_size=1,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        max_input_sequence_length=32,
        device=str(device),
    )
    link_predictor = MergeLayer(
        input_dim1=node_raw_features.shape[1],
        input_dim2=node_raw_features.shape[1],
        hidden_dim=node_raw_features.shape[1],
        output_dim=1,
    )
    model = nn.Sequential(dynamic_backbone, link_predictor).to(device)
    model.train()
    torch.cuda.synchronize(device)
    print(f"GPU allocated after model init: {torch.cuda.memory_allocated(device) / 2**20:.1f} MiB")

    print("\n[5/6] Running one positive/negative forward pass and BCE loss...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
    loss_func = nn.BCELoss()

    src_emb, dst_emb = model[0].compute_src_dst_node_temporal_embeddings(
        src_node_ids=batch_src,
        dst_node_ids=batch_dst,
        node_interact_times=batch_times,
    )
    neg_src_emb, neg_dst_emb = model[0].compute_src_dst_node_temporal_embeddings(
        src_node_ids=batch_neg_src,
        dst_node_ids=batch_neg_dst,
        node_interact_times=batch_times,
    )
    pos_prob = model[1](input_1=src_emb, input_2=dst_emb).squeeze(dim=-1).sigmoid()
    neg_prob = model[1](input_1=neg_src_emb, input_2=neg_dst_emb).squeeze(dim=-1).sigmoid()
    predicts = torch.cat([pos_prob, neg_prob], dim=0)
    labels = torch.cat([torch.ones_like(pos_prob), torch.zeros_like(neg_prob)], dim=0)
    loss = loss_func(input=predicts, target=labels)

    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss: {loss.item()}")
    print("Positive probability:", float(pos_prob.detach().cpu().item()))
    print("Negative probability:", float(neg_prob.detach().cpu().item()))
    print("BCE loss:", float(loss.detach().cpu().item()))

    print("\n[6/6] Running backward propagation and exactly one Adam update...")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    grad_tensors = [param.grad for param in model.parameters() if param.grad is not None]
    if not grad_tensors:
        raise RuntimeError("No gradients were produced")
    if not all(torch.isfinite(grad).all().item() for grad in grad_tensors):
        raise RuntimeError("A gradient contains NaN or Inf")
    nonzero_grad_params = [
        param for param in model.parameters()
        if param.grad is not None and torch.count_nonzero(param.grad).item() > 0
    ]
    if not nonzero_grad_params:
        raise RuntimeError("All gradients are exactly zero; optimizer update would be uninformative")
    grad_param_count = len(grad_tensors)
    tracked_parameter = nonzero_grad_params[0]
    tracked_before = tracked_parameter.detach().clone()
    optimizer.step()
    torch.cuda.synchronize(device)
    changed = not torch.equal(tracked_before, tracked_parameter.detach())
    if not changed:
        raise RuntimeError("Tracked parameter did not change after optimizer.step()")

    peak_allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    free_after, total_after = torch.cuda.mem_get_info(device)
    print("Parameters with gradients:", grad_param_count)
    print("Tracked parameter updated:", changed)
    print(f"Peak allocated VRAM: {peak_allocated:.3f} GiB")
    print(f"Peak reserved VRAM:  {peak_reserved:.3f} GiB")
    print(f"Free VRAM after step: {free_after / (1024 ** 3):.3f} / {total_after / (1024 ** 3):.2f} GiB")

    del optimizer, loss, predicts, labels, src_emb, dst_emb, neg_src_emb, neg_dst_emb
    del model, dynamic_backbone, link_predictor
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    gc.collect()

    print("\nSMOKE TEST PASSED")
    print("Exactly one positive/negative batch and one optimizer update completed.")
    print("No checkpoint, log, processed dataset, or repository source file was written.")
    print("This verifies execution only; it says nothing about model quality.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        try:
            import torch
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                print("CUDA OUT OF MEMORY: do not increase batch size.", file=sys.stderr)
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"SMOKE TEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
