#!/usr/bin/env python3
"""Download and preprocess complementary directed temporal benchmarks into DyGLib format.

Supported datasets:
  * mathoverflow : SNAP sx-mathoverflow (3-channel directed: a2q=0, c2q=1, c2a=2; ~506k events)
  * uci          : SNAP CollegeMsg / DyGLib UCI (1-channel directed messages; ~59.8k events)
  * askubuntu    : SNAP sx-askubuntu (3-channel directed: a2q=0, c2q=1, c2a=2; ~964k events)

Outputs per dataset under processed_data/<dataset>/:
  * ml_<dataset>.csv             (columns: u,i,ts,label,idx; 1-based node & edge IDs)
  * ml_<dataset>.npy             (float32 shape (E+1, 172); cols [:3] one-hot for 3-channel sets)
  * ml_<dataset>_node.npy        (float32 shape (N+1, 172); zero-initialized unattributed nodes)
  * node_mapping.csv             (original_node_id -> internal_node_id)
  * preprocessing_manifest.json  (checksums, channel counts, split diagnostics)

By default, also validates loading via DyGLib's DataLoader and generates fixed
random / historical / inductive binary & K=50 ranking negatives under:
  outputs/<dataset>/negatives/
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from higgs.eval_protocol import (  # noqa: E402
    DEFAULT_SEEDS,
    STRATEGIES,
    historical_negatives,
    inductive_negatives,
    negative_path,
    positives_fingerprint,
    random_negatives,
    save_negatives,
)
from higgs.ranking_metrics import (  # noqa: E402
    generate_historical_ranking_negatives,
    generate_inductive_ranking_negatives,
    generate_random_ranking_negatives,
    ranking_negative_path,
    save_ranking_negatives,
)
from higgs.splits import load_higgs_splits  # noqa: E402

FEAT_DIM = 172

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "mathoverflow": {
        "description": "SNAP sx-mathoverflow 3-channel directed Q&A temporal graph",
        "channels": [
            ("a2q", "sx-mathoverflow-a2q.txt.gz", "https://snap.stanford.edu/data/sx-mathoverflow-a2q.txt.gz"),
            ("c2q", "sx-mathoverflow-c2q.txt.gz", "https://snap.stanford.edu/data/sx-mathoverflow-c2q.txt.gz"),
            ("c2a", "sx-mathoverflow-c2a.txt.gz", "https://snap.stanford.edu/data/sx-mathoverflow-c2a.txt.gz"),
        ],
    },
    "uci": {
        "description": "SNAP CollegeMsg (DyGLib UCI) directed temporal messaging graph",
        "channels": [
            ("ALL", "CollegeMsg.txt.gz", "https://snap.stanford.edu/data/CollegeMsg.txt.gz"),
        ],
    },
    "askubuntu": {
        "description": "SNAP sx-askubuntu 3-channel directed Q&A temporal graph",
        "channels": [
            ("a2q", "sx-askubuntu-a2q.txt.gz", "https://snap.stanford.edu/data/sx-askubuntu-a2q.txt.gz"),
            ("c2q", "sx-askubuntu-c2q.txt.gz", "https://snap.stanford.edu/data/sx-askubuntu-c2q.txt.gz"),
            ("c2a", "sx-askubuntu-c2a.txt.gz", "https://snap.stanford.edu/data/sx-askubuntu-c2a.txt.gz"),
        ],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"  [skip download] {dst.relative_to(ROOT)} exists ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"  [download] {url} -> {dst.relative_to(ROOT)}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "DAS-DyGFormer-Research/2.0"})
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        os.replace(tmp, dst)
        print(f"  [ok] downloaded {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            f"Failed to download {url}: {exc}\n"
            f"You can download it manually with:\n"
            f"  wget -c -P {dst.parent.relative_to(ROOT)} {url}"
        ) from exc


def read_edge_stream(gz_path: Path, type_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read whitespace-separated `u v ts` lines from a .txt.gz file."""
    df = pd.read_csv(
        gz_path,
        sep=r"\s+",
        header=None,
        names=["u", "v", "ts"],
        comment="#",
        dtype={"u": "int64", "v": "int64", "ts": "int64"},
        compression="infer",
    )
    u = df["u"].to_numpy(dtype=np.int64, copy=False)
    v = df["v"].to_numpy(dtype=np.int64, copy=False)
    ts = df["ts"].to_numpy(dtype=np.int64, copy=False)
    t_arr = np.full(len(u), int(type_id), dtype=np.int8)
    return u, v, ts, t_arr


def preprocess_dataset(
    dataset: str,
    raw_root: Path,
    proc_root: Path,
    force: bool = False,
    drop_self_loops: bool = False,
) -> Path:
    spec = DATASET_SPECS[dataset]
    raw_dir = raw_root / dataset
    proc_dir = proc_root / dataset
    csv_path = proc_dir / f"ml_{dataset}.csv"
    edge_npy = proc_dir / f"ml_{dataset}.npy"
    node_npy = proc_dir / f"ml_{dataset}_node.npy"
    map_csv = proc_dir / "node_mapping.csv"
    manifest_json = proc_dir / "preprocessing_manifest.json"

    if csv_path.is_file() and edge_npy.is_file() and node_npy.is_file() and not force:
        print(f"[skip preprocess] {proc_dir.relative_to(ROOT)} already complete (pass --force to rebuild)")
        return proc_dir

    t0 = time.perf_counter()
    print(f"\n=== Preparing dataset: {dataset} ({spec['description']}) ===")
    channels = spec["channels"]
    raw_meta: list[dict[str, Any]] = []
    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    ty_parts: list[np.ndarray] = []

    for r_id, (ch_name, fname, url) in enumerate(channels):
        fpath = raw_dir / fname
        download_file(url, fpath)
        u, v, ts, ty = read_edge_stream(fpath, type_id=r_id)
        u_parts.append(u)
        v_parts.append(v)
        ts_parts.append(ts)
        ty_parts.append(ty)
        raw_meta.append({
            "channel": ch_name,
            "type_id": r_id,
            "file": str(fpath.relative_to(ROOT)),
            "sha256": sha256_file(fpath),
            "events": int(len(u)),
        })
        print(f"  [read] channel={ch_name} (id={r_id}): {len(u):,} interactions")

    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)
    ts_all = np.concatenate(ts_parts)
    ty_all = np.concatenate(ty_parts)

    n_self_loops = int(np.sum(u_all == v_all))
    if drop_self_loops and n_self_loops > 0:
        keep = u_all != v_all
        u_all, v_all, ts_all, ty_all = u_all[keep], v_all[keep], ts_all[keep], ty_all[keep]
        print(f"  [filter] dropped {n_self_loops:,} self-loop interactions")

    # Deterministic 1-based contiguous node ID remapping (0 reserved for padding).
    uniq_nodes = np.unique(np.concatenate([u_all, v_all]))
    n_nodes = len(uniq_nodes)
    u_int = np.searchsorted(uniq_nodes, u_all).astype(np.int64) + 1
    v_int = np.searchsorted(uniq_nodes, v_all).astype(np.int64) + 1

    # Strict chronological sort with deterministic tie-breaking by (type, u, v).
    order = np.lexsort((v_int, u_int, ty_all, ts_all))
    u_int = u_int[order]
    v_int = v_int[order]
    ts_sorted = ts_all[order]
    ty_sorted = ty_all[order]

    n_edges = len(u_int)
    idx_1based = np.arange(1, n_edges + 1, dtype=np.int64)

    proc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write ml_<dataset>.csv matching exact Higgs / DyGLib column schema.
    out_df = pd.DataFrame({
        "u": u_int,
        "i": v_int,
        "ts": ts_sorted,
        "label": np.zeros(n_edges, dtype=np.float64),
        "idx": idx_1based,
    })
    out_df.to_csv(csv_path, index=False)

    # 2. Write ml_<dataset>.npy (E+1, 172) float32; row 0 is padding zeros.
    edge_feats = np.zeros((n_edges + 1, FEAT_DIM), dtype=np.float32)
    num_types = len(channels)
    if num_types > 1:
        edge_feats[idx_1based, ty_sorted] = 1.0
    np.save(edge_npy, edge_feats, allow_pickle=False)

    # 3. Write ml_<dataset>_node.npy (N+1, 172) float32; row 0 is padding zeros.
    node_feats = np.zeros((n_nodes + 1, FEAT_DIM), dtype=np.float32)
    np.save(node_npy, node_feats, allow_pickle=False)

    # 4. Write node_mapping.csv.
    map_df = pd.DataFrame({
        "original_node_id": uniq_nodes,
        "internal_node_id": np.arange(1, n_nodes + 1, dtype=np.int64),
    })
    map_df.to_csv(map_csv, index=False)

    # 5. Write manifest.
    ch_counts = {
        ch_name: int(np.sum(ty_sorted == r_id))
        for r_id, (ch_name, _, _) in enumerate(channels)
    }
    span_days = float((ts_sorted[-1] - ts_sorted[0]) / 86400.0) if n_edges > 1 else 0.0
    manifest = {
        "dataset": dataset,
        "description": spec["description"],
        "num_nodes": int(n_nodes),
        "num_interactions": int(n_edges),
        "num_channels": int(num_types),
        "channel_counts": ch_counts,
        "self_loops_in_raw": n_self_loops,
        "drop_self_loops": bool(drop_self_loops),
        "min_timestamp": int(ts_sorted[0]),
        "max_timestamp": int(ts_sorted[-1]),
        "time_span_days": span_days,
        "edge_features_shape": list(edge_feats.shape),
        "node_features_shape": list(node_feats.shape),
        "raw_files": raw_meta,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ok] Preprocessed {dataset}: {n_edges:,} events, {n_nodes:,} nodes, "
        f"{num_types} channel(s) {ch_counts}, span={span_days:.1f} days "
        f"({manifest['elapsed_seconds']:.1f}s)"
    )
    return proc_dir


def generate_all_negatives(
    dataset: str,
    historical_batch_size: int = 200,
    ranking_k: int = 50,
) -> None:
    """Validate DyGLib loading and generate fixed random/historical/inductive negatives."""
    print(f"\n[validate & negatives] Loading {dataset} via DyGLib DataLoader...")
    S = load_higgs_splits(dataset_name=dataset)
    full = S.full
    train = S.train
    neg_dir = ROOT / "outputs" / dataset / "negatives"
    neg_dir.mkdir(parents=True, exist_ok=True)

    full_pos_set = set(zip(full.src_node_ids.tolist(), full.dst_node_ids.tolist()))
    train_pos_set = set(zip(train.src_node_ids.tolist(), train.dst_node_ids.tolist()))

    # 1. Binary negatives for val and test across all 3 strategies.
    for split in ("val", "test"):
        d = getattr(S, split)
        fp = positives_fingerprint(d.src_node_ids, d.dst_node_ids, d.node_interact_times, d.edge_ids)
        seed = DEFAULT_SEEDS[split]
        for strategy in STRATEGIES:
            path = negative_path(neg_dir, split, strategy, seed)
            if path.exists():
                print(f"  [skip] {path.relative_to(ROOT)} exists")
                continue
            t0 = time.perf_counter()
            if strategy == "random":
                ns, nd = random_negatives(d.src_node_ids, full.dst_node_ids, seed)
            elif strategy == "historical":
                ns, nd = historical_negatives(
                    d.src_node_ids, d.dst_node_ids, d.node_interact_times,
                    full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                    batch_size=historical_batch_size, seed=seed,
                )
            else:
                ns, nd = inductive_negatives(
                    d.src_node_ids, d.dst_node_ids, d.node_interact_times,
                    train.src_node_ids, train.dst_node_ids,
                    full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                    batch_size=historical_batch_size, seed=seed,
                )
            ever_real = sum((a, b) in full_pos_set for a, b in zip(ns.tolist(), nd.tolist())) / len(ns)
            unseen_tr = sum((a, b) not in train_pos_set for a, b in zip(ns.tolist(), nd.tolist())) / len(ns)
            meta = {
                "dataset": dataset,
                "split": split,
                "strategy": strategy,
                "seed": int(seed),
                "n": int(len(ns)),
                "positives_fingerprint": fp,
                "historical_batch_size": historical_batch_size if strategy in ("historical", "inductive") else None,
                "fraction_negatives_that_are_real_edges_at_some_time": ever_real,
                "fraction_negatives_unseen_in_train": unseen_tr,
            }
            save_negatives(path, ns, nd, meta)
            print(
                f"  [ok] {path.relative_to(ROOT)}  n={len(ns):,}  "
                f"real={ever_real:.1%}  unseen_train={unseen_tr:.1%}  ({time.perf_counter() - t0:.1f}s)"
            )

    # 2. K-candidate ranking negatives for test across all 3 strategies.
    test = S.test
    test_fp = positives_fingerprint(test.src_node_ids, test.dst_node_ids, test.node_interact_times, test.edge_ids)
    test_seed = DEFAULT_SEEDS["test"]
    for strategy in STRATEGIES:
        rpath = ranking_negative_path(neg_dir, "test", strategy, ranking_k, test_seed)
        if rpath.exists():
            print(f"  [skip] {rpath.relative_to(ROOT)} exists")
            continue
        t0 = time.perf_counter()
        if strategy == "random":
            neg_dst = generate_random_ranking_negatives(
                test.src_node_ids, test.dst_node_ids, full.dst_node_ids,
                num_negatives=ranking_k, seed=test_seed + 100,
            )
        elif strategy == "historical":
            neg_dst = generate_historical_ranking_negatives(
                test.src_node_ids, test.dst_node_ids, test.node_interact_times,
                full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                num_negatives=ranking_k, seed=test_seed + 100,
            )
        else:
            neg_dst = generate_inductive_ranking_negatives(
                test.src_node_ids, test.dst_node_ids, test.node_interact_times,
                train.src_node_ids, train.dst_node_ids,
                full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                num_negatives=ranking_k, seed=test_seed + 100,
            )
        meta = {
            "dataset": dataset,
            "split": "test",
            "strategy": strategy,
            "num_negatives": int(ranking_k),
            "seed": int(test_seed),
            "n": int(len(test.src_node_ids)),
            "positives_fingerprint": test_fp,
        }
        save_ranking_negatives(rpath, neg_dst, meta)
        print(f"  [ok] {rpath.relative_to(ROOT)}  shape={neg_dst.shape}  ({time.perf_counter() - t0:.1f}s)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["uci", "mathoverflow"],
        choices=sorted(DATASET_SPECS.keys()),
        help="Extra benchmark datasets to download and preprocess (default: uci mathoverflow).",
    )
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--processed-root", default="processed_data")
    p.add_argument("--historical-batch-size", type=int, default=200)
    p.add_argument("--ranking-k", type=int, default=50)
    p.add_argument("--drop-self-loops", action="store_true")
    p.add_argument("--skip-negatives", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw_root = ROOT / args.raw_root
    proc_root = ROOT / args.processed_root

    for ds in args.datasets:
        preprocess_dataset(
            dataset=ds,
            raw_root=raw_root,
            proc_root=proc_root,
            force=args.force,
            drop_self_loops=args.drop_self_loops,
        )
        if not args.skip_negatives:
            generate_all_negatives(
                dataset=ds,
                historical_batch_size=args.historical_batch_size,
                ranking_k=args.ranking_k,
            )

    print("\n[done] Extra datasets ready for training and evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
