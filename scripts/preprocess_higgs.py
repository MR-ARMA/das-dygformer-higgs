#!/usr/bin/env python3
"""Convert the SNAP Higgs activity-time dataset into DyGLib's processed format.

Expected input rows (whitespace-separated, optionally gzip-compressed):
    original_source_id original_target_id unix_timestamp interaction_type

Outputs (DyGLib's existing DataLoader layout):
    processed_data/higgs/ml_higgs.csv
    processed_data/higgs/ml_higgs.npy
    processed_data/higgs/ml_higgs_node.npy

Additional provenance outputs:
    processed_data/higgs/node_mapping.csv
    processed_data/higgs/preprocessing_manifest.json

This dataset is a homogeneous directed graph. Source and target IDs therefore
share ONE compact node-ID space; do not apply DyGLib's bipartite offset.
The script does not modify the raw dataset, notebooks, or DyGLib source files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_VERSION = "1.0.0"
EXPECTED_INTERACTIONS = ("RT", "RE", "MT")
EDGE_FEATURE_DIM = 172
NODE_FEATURE_DIM = 172


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_processed_data(
    input_path: Path,
    output_dir: Path,
    *,
    node_feature_dim: int = NODE_FEATURE_DIM,
    edge_feature_dim: int = EDGE_FEATURE_DIM,
    force: bool = False,
) -> dict[str, Any]:
    """Validate the raw file and create DyGLib-compatible artifacts."""
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset does not exist: {input_path}")
    if node_feature_dim < 1:
        raise ValueError("node_feature_dim must be at least 1")
    if edge_feature_dim < len(EXPECTED_INTERACTIONS):
        raise ValueError(
            f"edge_feature_dim must be at least {len(EXPECTED_INTERACTIONS)}"
        )

    output_names = (
        "ml_higgs.csv",
        "ml_higgs.npy",
        "ml_higgs_node.npy",
        "node_mapping.csv",
        "preprocessing_manifest.json",
    )
    existing = [output_dir / name for name in output_names if (output_dir / name).exists()]
    if existing and not force:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Processed output already exists. Nothing was overwritten. "
            "Review it, or rerun with --force to replace these files:\n" + formatted
        )

    print(f"Reading raw dataset: {input_path}")
    raw = pd.read_csv(
        input_path,
        sep=r"\s+",
        header=None,
        names=["source_original", "target_original", "ts", "interaction"],
        dtype={
            "source_original": "int64",
            "target_original": "int64",
            "ts": "int64",
            "interaction": "string",
        },
        compression="infer",
        engine="c",
    )

    if raw.empty:
        raise ValueError("The input dataset contains no events")
    if raw.isna().any().any():
        bad_columns = raw.columns[raw.isna().any()].tolist()
        raise ValueError(f"Missing values found in columns: {bad_columns}")

    observed_interactions = set(raw["interaction"].unique().tolist())
    expected_interactions = set(EXPECTED_INTERACTIONS)
    if observed_interactions != expected_interactions:
        raise ValueError(
            "Unexpected interaction labels. "
            f"Expected {sorted(expected_interactions)}, got {sorted(observed_interactions)}"
        )

    timestamps = raw["ts"].to_numpy(dtype=np.int64, copy=False)
    if np.any(np.diff(timestamps) < 0):
        raise ValueError("Input events are not in non-decreasing timestamp order")

    # Deterministic homogeneous-graph mapping: one shared node namespace for
    # IDs appearing in either the source or target column. IDs are compacted
    # to 1..N, reserving zero for DyGLib padding.
    source_original = raw["source_original"].to_numpy(dtype=np.int64, copy=False)
    target_original = raw["target_original"].to_numpy(dtype=np.int64, copy=False)
    original_node_ids = np.unique(np.concatenate((source_original, target_original)))
    source_internal = np.searchsorted(original_node_ids, source_original).astype(np.int64) + 1
    target_internal = np.searchsorted(original_node_ids, target_original).astype(np.int64) + 1

    num_events = len(raw)
    num_nodes = len(original_node_ids)
    edge_ids = np.arange(1, num_events + 1, dtype=np.int64)

    # DyGLib's DataLoader expects columns u, i, ts, label, idx. The label
    # field is a placeholder for this link-prediction dataset, not the target.
    graph_df = pd.DataFrame(
        {
            "u": source_internal,
            "i": target_internal,
            "ts": timestamps,
            "label": np.zeros(num_events, dtype=np.float32),
            "idx": edge_ids,
        }
    )

    # One 172-dimensional raw edge feature vector per event, plus a zero row
    # at index 0. Feature order is fixed and recorded in the manifest.
    edge_features = np.zeros(
        (num_events + 1, edge_feature_dim), dtype=np.float32
    )
    interaction_to_column = {name: index for index, name in enumerate(EXPECTED_INTERACTIONS)}
    interaction_codes = raw["interaction"].map(interaction_to_column).to_numpy(dtype=np.int64)
    edge_features[edge_ids, interaction_codes] = 1.0

    # No node attributes are supplied by the SNAP source file. Create zero
    # node features and reserve row 0 for DyGLib's padding index.
    node_features = np.zeros(
        (num_nodes + 1, node_feature_dim), dtype=np.float32
    )

    node_mapping = pd.DataFrame(
        {
            "original_node_id": original_node_ids,
            "internal_node_id": np.arange(1, num_nodes + 1, dtype=np.int64),
        }
    )

    # Validate in-memory invariants before writing anything.
    if graph_df["u"].min() < 1 or graph_df["i"].min() < 1:
        raise AssertionError("Node IDs must start at 1")
    if graph_df["u"].max() > num_nodes or graph_df["i"].max() > num_nodes:
        raise AssertionError("Node IDs exceed the node-feature matrix")
    if not np.array_equal(graph_df["idx"].to_numpy(), edge_ids):
        raise AssertionError("Event IDs do not align with edge-feature rows")
    if edge_features.shape[0] != num_events + 1 or node_features.shape[0] != num_nodes + 1:
        raise AssertionError("Feature matrix row count is inconsistent")
    if edge_features[0].any() or node_features[0].any():
        raise AssertionError("Padding row 0 must contain only zeros")
    if not np.all(edge_features[1:, : len(EXPECTED_INTERACTIONS)].sum(axis=1) == 1):
        raise AssertionError("Each event must have exactly one interaction feature")
    if not graph_df["ts"].is_monotonic_increasing:
        raise AssertionError("Processed events lost chronological order")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "script_version": SCRIPT_VERSION,
        "input_file": input_path.name,
        "input_sha256": sha256_file(input_path),
        "num_events": int(num_events),
        "num_unique_nodes": int(num_nodes),
        "timestamp_min": int(timestamps.min()),
        "timestamp_max": int(timestamps.max()),
        "chronologically_sorted": True,
        "node_id_policy": "shared homogeneous namespace; sorted unique original IDs mapped to 1..N",
        "edge_id_policy": "event-order IDs mapped to 1..E; row 0 reserved for padding",
        "label_policy": "all zeros; placeholder only, not a supervised edge label",
        "edge_feature_order": list(EXPECTED_INTERACTIONS),
        "edge_feature_dim": int(edge_feature_dim),
        "node_feature_dim": int(node_feature_dim),
        "edge_feature_dtype": str(edge_features.dtype),
        "node_feature_dtype": str(node_features.dtype),
        "interaction_counts": {
            str(key): int(value)
            for key, value in raw["interaction"].value_counts().reindex(EXPECTED_INTERACTIONS).items()
        },
        "self_loop_events": int(np.count_nonzero(source_internal == target_internal)),
        "unique_timestamps": int(pd.Series(timestamps).nunique()),
        "timestamp_groups_with_multiple_events": int(
            (pd.Series(timestamps).value_counts() > 1).sum()
        ),
        "files": list(output_names),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": sys.version.split()[0],
    }

    # Stage all outputs in a temporary directory, then atomically replace the
    # final files. Existing outputs are not touched unless --force is passed.
    temp_dir = Path(tempfile.mkdtemp(prefix=".higgs-preprocess-", dir=output_dir.parent))
    try:
        graph_df.to_csv(temp_dir / "ml_higgs.csv", index=False)
        np.save(temp_dir / "ml_higgs.npy", edge_features, allow_pickle=False)
        np.save(temp_dir / "ml_higgs_node.npy", node_features, allow_pickle=False)
        node_mapping.to_csv(temp_dir / "node_mapping.csv", index=False)
        (temp_dir / "preprocessing_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        for name in output_names:
            os.replace(temp_dir / name, output_dir / name)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # Reload the files as the framework will, and verify their shapes/indexes.
    saved_graph = pd.read_csv(output_dir / "ml_higgs.csv")
    saved_edge_features = np.load(output_dir / "ml_higgs.npy", allow_pickle=False, mmap_mode="r")
    saved_node_features = np.load(output_dir / "ml_higgs_node.npy", allow_pickle=False, mmap_mode="r")

    assert list(saved_graph.columns) == ["u", "i", "ts", "label", "idx"]
    assert len(saved_graph) == num_events
    assert saved_edge_features.shape == (num_events + 1, edge_feature_dim)
    assert saved_node_features.shape == (num_nodes + 1, node_feature_dim)
    assert saved_edge_features.dtype == np.float32
    assert saved_node_features.dtype == np.float32
    assert int(saved_graph["u"].min()) >= 1 and int(saved_graph["i"].min()) >= 1
    assert int(saved_graph["u"].max()) <= num_nodes and int(saved_graph["i"].max()) <= num_nodes
    assert int(saved_graph["idx"].min()) == 1 and int(saved_graph["idx"].max()) == num_events

    print("\nPREPROCESSING COMPLETED")
    print(f"Events:             {num_events:,}")
    print(f"Unique nodes:       {num_nodes:,}")
    print(f"Timestamp range:    {int(timestamps.min())} .. {int(timestamps.max())}")
    print(f"Graph CSV:          {output_dir / 'ml_higgs.csv'}")
    print(f"Edge features:      {output_dir / 'ml_higgs.npy'} {saved_edge_features.shape} {saved_edge_features.dtype}")
    print(f"Node features:      {output_dir / 'ml_higgs_node.npy'} {saved_node_features.shape} {saved_node_features.dtype}")
    print(f"Node mapping:       {output_dir / 'node_mapping.csv'}")
    print(f"Manifest:           {output_dir / 'preprocessing_manifest.json'}")
    print("\nNo raw file, notebook, or DyGLib source file was modified.")

    return manifest


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build DyGLib-compatible processed files for SNAP Higgs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "data" / "raw" / "higgs-activity_time.txt.gz",
        help="Path to the original SNAP .txt or .txt.gz file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "processed_data" / "higgs",
        help="DyGLib processed-data directory (default: processed_data/higgs).",
    )
    parser.add_argument(
        "--node-feature-dim",
        type=int,
        default=NODE_FEATURE_DIM,
        help="Node feature dimension (default: 172).",
    )
    parser.add_argument(
        "--edge-feature-dim",
        type=int,
        default=EDGE_FEATURE_DIM,
        help="Edge feature dimension (default: 172; first 3 encode RT/RE/MT).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing generated files. Without this flag, existing outputs are protected.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        build_processed_data(
            input_path=args.input,
            output_dir=args.output_dir,
            node_feature_dim=args.node_feature_dim,
            edge_feature_dim=args.edge_feature_dim,
            force=args.force,
        )
    except (FileNotFoundError, FileExistsError, ValueError, AssertionError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
