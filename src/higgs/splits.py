"""Canonical Higgs splits via DyGLib, plus subset masks and neighbour samplers.

Must be imported with the repository root as the working directory, because
DyGLib's loader reads ./processed_data/higgs/.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass

import numpy as np


@dataclass
class HiggsSplits:
    node_features: np.ndarray
    edge_features: np.ndarray
    full: object
    train: object
    val: object
    test: object
    val_new_node_mask: np.ndarray   # True = event touches a node unseen in training
    test_new_node_mask: np.ndarray


def load_higgs_splits(dataset_name: str = "higgs") -> HiggsSplits:
    from utils.DataLoader import get_link_prediction_data

    nf, ef, full, train, val, test, nn_val, nn_test = get_link_prediction_data(
        dataset_name=dataset_name, val_ratio=0.15, test_ratio=0.15)
    for name, d in [("full", full), ("train", train), ("val", val), ("test", test)]:
        if not np.all(np.diff(d.node_interact_times) >= 0):
            raise RuntimeError(f"{name} split is not chronological")
    val_nn = np.isin(val.edge_ids, nn_val.edge_ids)
    test_nn = np.isin(test.edge_ids, nn_test.edge_ids)
    if val_nn.sum() != len(nn_val.edge_ids) or test_nn.sum() != len(nn_test.edge_ids):
        raise RuntimeError("new-node subsets are not contained in val/test")
    return HiggsSplits(nf, ef, full, train, val, test, val_nn, test_nn)


def build_self_loop_safe_sampler(data, seed: int):
    """DyGLib 'recent' neighbour sampler over an undirected temporal adjacency.

    Identical to utils.utils.get_neighbor_sampler except that a self-loop (u, u)
    is inserted once instead of twice (same helper as the earlier pilot scripts).
    Lookup is strictly before the query time (np.searchsorted, side='left').
    """
    from utils.utils import NeighborSampler

    max_node_id = int(max(data.src_node_ids.max(), data.dst_node_ids.max()))
    adj = [[] for _ in range(max_node_id + 1)]
    for s, d, e, t in zip(data.src_node_ids.tolist(), data.dst_node_ids.tolist(),
                          data.edge_ids.tolist(), data.node_interact_times.tolist()):
        adj[s].append((d, e, t))
        if s != d:
            adj[d].append((s, e, t))
    sampler = NeighborSampler(adj_list=adj, sample_neighbor_strategy="recent",
                              time_scaling_factor=1e-6, seed=seed)
    del adj
    gc.collect()
    return sampler
