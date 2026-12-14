#!/usr/bin/env python3
"""Read-only validation of the generated SNAP Higgs / DyGLib artifacts.

Requires only the already-installed NumPy and pandas packages.
Run from any directory after saving this file as scripts/validate_higgs_processed.py.
It does not modify any files and does not import PyTorch.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ["u", "i", "ts", "label", "idx"]
EXPECTED_INTERACTIONS = ("RT", "RE", "MT")
FEATURE_DIM = 172
CHUNK_ROWS = 65_536


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "processed_data" / "higgs"
    raw_path = root / "data" / "raw" / "higgs-activity_time.txt.gz"
    graph_path = data_dir / "ml_higgs.csv"
    edge_path = data_dir / "ml_higgs.npy"
    node_path = data_dir / "ml_higgs_node.npy"
    mapping_path = data_dir / "node_mapping.csv"
    manifest_path = data_dir / "preprocessing_manifest.json"

    required_files = [raw_path, graph_path, edge_path, node_path, mapping_path, manifest_path]
    missing = [str(p) for p in required_files if not p.is_file()]
    require(not missing, "Missing required files:\n  " + "\n  ".join(missing))

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("Loading graph CSV...")
    graph = pd.read_csv(graph_path)
    mapping = pd.read_csv(mapping_path)
    edge_features = np.load(edge_path, mmap_mode="r", allow_pickle=False)
    node_features = np.load(node_path, mmap_mode="r", allow_pickle=False)

    n_events = int(manifest["num_events"])
    n_nodes = int(manifest["num_unique_nodes"])
    require(list(graph.columns) == EXPECTED_COLUMNS,
            f"CSV columns mismatch: expected {EXPECTED_COLUMNS}, got {list(graph.columns)}")
    require(len(graph) == n_events, f"CSV event count mismatch: {len(graph)} != {n_events}")
    require(len(mapping) == n_nodes, f"Node mapping row count mismatch: {len(mapping)} != {n_nodes}")
    require(edge_features.shape == (n_events + 1, FEATURE_DIM),
            f"Edge feature shape mismatch: {edge_features.shape}")
    require(node_features.shape == (n_nodes + 1, FEATURE_DIM),
            f"Node feature shape mismatch: {node_features.shape}")
    require(edge_features.dtype == np.float32, f"Edge feature dtype is {edge_features.dtype}, not float32")
    require(node_features.dtype == np.float32, f"Node feature dtype is {node_features.dtype}, not float32")

    u = graph["u"].to_numpy(dtype=np.int64, copy=False)
    i = graph["i"].to_numpy(dtype=np.int64, copy=False)
    ts = graph["ts"].to_numpy(dtype=np.int64, copy=False)
    idx = graph["idx"].to_numpy(dtype=np.int64, copy=False)
    labels = graph["label"].to_numpy(copy=False)

    require(np.all(u >= 1) and np.all(i >= 1), "Node IDs must be one-based (zero is padding)")
    require(int(u.max()) <= n_nodes and int(i.max()) <= n_nodes,
            "Graph contains a node ID outside the node-feature matrix")
    require(np.array_equal(idx, np.arange(1, n_events + 1, dtype=np.int64)),
            "Event IDs are not exactly 1..N in row order")
    require(np.all(np.diff(ts) >= 0), "Timestamps are not in non-decreasing order")
    require(np.all(labels == 0), "Expected zero placeholder labels in the graph CSV")
    require(int(ts.min()) == int(manifest["timestamp_min"]), "Minimum timestamp differs from manifest")
    require(int(ts.max()) == int(manifest["timestamp_max"]), "Maximum timestamp differs from manifest")

    require(list(mapping.columns) == ["original_node_id", "internal_node_id"],
            f"Unexpected node mapping columns: {list(mapping.columns)}")
    internal_ids = mapping["internal_node_id"].to_numpy(dtype=np.int64, copy=False)
    original_ids = mapping["original_node_id"].to_numpy(dtype=np.int64, copy=False)
    require(np.array_equal(internal_ids, np.arange(1, n_nodes + 1, dtype=np.int64)),
            "Node mapping internal IDs are not exactly 1..N in row order")
    require(len(np.unique(original_ids)) == n_nodes, "Original node IDs are not unique in node mapping")

    require(not np.any(edge_features[0]), "Edge feature padding row 0 is not all zeros")
    require(not np.any(node_features[0]), "Node feature padding row 0 is not all zeros")

    # Verify one-hot interaction features and zero-filled remaining dimensions
    # in bounded chunks to avoid allocating another full-size matrix in RAM.
    feature_totals = np.zeros(len(EXPECTED_INTERACTIONS), dtype=np.int64)
    for start in range(1, n_events + 1, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, n_events + 1)
        block = edge_features[start:stop]
        one_hot = block[:, :3]
        require(np.all((one_hot == 0) | (one_hot == 1)),
                f"Non-binary interaction feature found in edge rows {start}:{stop}")
        require(np.all(one_hot.sum(axis=1) == 1),
                f"Interaction features are not one-hot in edge rows {start}:{stop}")
        require(not np.any(block[:, 3:]),
                f"Unexpected non-zero edge feature beyond the first three columns in rows {start}:{stop}")
        feature_totals += one_hot.sum(axis=0).astype(np.int64)

    expected_counts = manifest["interaction_counts"]
    for col, name in enumerate(EXPECTED_INTERACTIONS):
        require(int(feature_totals[col]) == int(expected_counts[name]),
                f"{name} feature count does not match manifest")

    # Node attributes are absent in the source dataset; all node feature rows
    # are expected to remain zero. Check in chunks for bounded temporary memory.
    for start in range(0, n_nodes + 1, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, n_nodes + 1)
        require(not np.any(node_features[start:stop]),
                f"Unexpected non-zero node feature found in rows {start}:{stop}")

    self_loops = int(np.count_nonzero(u == i))
    require(self_loops == int(manifest["self_loop_events"]), "Self-loop count differs from manifest")

    # Confirm that the manifest corresponds to the raw compressed source file.
    actual_hash = sha256_file(raw_path)
    require(actual_hash == manifest["input_sha256"], "Raw dataset SHA-256 differs from manifest")

    print("\nVALIDATION PASSED")
    print(f"Events:                {n_events:,}")
    print(f"Unique nodes:          {n_nodes:,}")
    print(f"Timestamp range:       {int(ts.min())} .. {int(ts.max())}")
    print(f"Edge features:         {edge_features.shape}, {edge_features.dtype}")
    print(f"Node features:         {node_features.shape}, {node_features.dtype}")
    print(f"Interaction features:  {dict(zip(EXPECTED_INTERACTIONS, feature_totals.tolist()))}")
    print(f"Self-loop events:      {self_loops:,}")
    print(f"Raw SHA-256:           {actual_hash}")
    print("No files were modified. PyTorch was not imported.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
