#!/usr/bin/env python3
"""Preprocess SNAP higgs-social_network.edgelist.gz into a compact CPU lookup array (Ablation A4).

Streams the 14.85M-edge static follower graph in bounded chunks, keeps only
directed edges whose both endpoints appear in processed_data/higgs/node_mapping.csv,
packs each (u_internal, v_internal) into a single sorted int64 key, and saves:
    processed_data/higgs/static_social_keys.npy

Memory footprint: < 250 MB during build, < 100 MB at runtime.
Does not modify any existing raw or processed files.

Download static graph first if not yet present:
    wget -c -P data/raw https://snap.stanford.edu/data/higgs-social_network.edgelist.gz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from higgs.das_memory import PAIR_SHIFT  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/raw/higgs-social_network.edgelist.gz")
    p.add_argument("--mapping", default="processed_data/higgs/node_mapping.csv")
    p.add_argument("--output", default="processed_data/higgs/static_social_keys.npy")
    p.add_argument("--chunk-size", type=int, default=500_000)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    in_path = ROOT / args.input
    map_path = ROOT / args.mapping
    out_path = ROOT / args.output

    if out_path.exists() and not args.force:
        print(f"[skip] {out_path.relative_to(ROOT)} already exists (pass --force to rebuild).")
        return 0
    if not in_path.is_file():
        raise FileNotFoundError(
            f"Missing static social graph: {in_path}. Download it with:\n"
            f"  wget -c -P data/raw https://snap.stanford.edu/data/higgs-social_network.edgelist.gz"
        )
    if not map_path.is_file():
        raise FileNotFoundError(f"Missing node mapping: {map_path}")

    t0 = time.perf_counter()
    mapping = pd.read_csv(map_path)
    orig_ids = mapping["original_node_id"].to_numpy(dtype=np.int64)
    int_ids = mapping["internal_node_id"].to_numpy(dtype=np.int64)
    order = np.argsort(orig_ids)
    orig_sorted = orig_ids[order]
    int_sorted = int_ids[order]
    n_active = len(orig_sorted)
    print(f"Loaded {n_active:,} active Higgs nodes from {map_path.relative_to(ROOT)}")

    total_edges = 0
    kept_chunks: list[np.ndarray] = []

    reader = pd.read_csv(
        in_path,
        sep=r"\s+",
        header=None,
        names=["u", "v"],
        dtype={"u": "int64", "v": "int64"},
        compression="infer",
        chunksize=args.chunk_size,
    )
    for chunk_idx, chunk in enumerate(reader, start=1):
        u_raw = chunk["u"].to_numpy(dtype=np.int64, copy=False)
        v_raw = chunk["v"].to_numpy(dtype=np.int64, copy=False)
        total_edges += len(u_raw)

        pu = np.searchsorted(orig_sorted, u_raw)
        pv = np.searchsorted(orig_sorted, v_raw)
        valid = (pu < n_active) & (pv < n_active)
        if np.any(valid):
            idx = np.flatnonzero(valid)
            pu_v = pu[idx]
            pv_v = pv[idx]
            exact = (orig_sorted[pu_v] == u_raw[idx]) & (orig_sorted[pv_v] == v_raw[idx])
            if np.any(exact):
                u_int = int_sorted[pu_v[exact]]
                v_int = int_sorted[pv_v[exact]]
                keys = (u_int << PAIR_SHIFT) | v_int
                kept_chunks.append(keys)
        if chunk_idx % 10 == 0:
            print(f"  processed {total_edges:,} static edges...")

    if kept_chunks:
        all_keys = np.unique(np.concatenate(kept_chunks))
    else:
        all_keys = np.empty(0, dtype=np.int64)

    tmp_path = out_path.with_suffix(".tmp.npy")
    np.save(tmp_path, all_keys, allow_pickle=False)
    os.replace(tmp_path, out_path)

    meta_path = out_path.with_suffix(".json")
    meta = {
        "source_file": str(in_path.relative_to(ROOT)),
        "total_static_edges_scanned": int(total_edges),
        "retained_active_node_directed_edges": int(len(all_keys)),
        "size_mb": float(out_path.stat().st_size / (1024 ** 2)),
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ok] Saved {len(all_keys):,} / {total_edges:,} active static ties -> {out_path.relative_to(ROOT)} "
        f"({meta['size_mb']:.1f} MB, {meta['elapsed_seconds']:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
