#!/usr/bin/env python3
"""Read-only preflight for the local Higgs/DyGLib development environment.

Save as scripts/preflight_higgs_environment.py and run from the project root:
    python scripts/preflight_higgs_environment.py --stage before-install
    python scripts/preflight_higgs_environment.py --stage after-install

This script does not install packages, create files, modify Git state, or run a model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

EXPECTED_TORCH = "2.14.1"
EXPECTED_CUDA = "13.2"
MIN_GLIBC = (2, 28)


def run(command: list[str], cwd: Path | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            command, cwd=cwd, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False, timeout=20,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)


def version_tuple(value: str) -> tuple[int, ...]:
    nums = []
    for part in value.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        nums.append(int(digits))
    return tuple(nums)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("before-install", "after-install"),
        default="before-install",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    failures: list[str] = []
    warnings: list[str] = []

    def check(label: str, ok: bool, detail: str, *, warning: bool = False) -> None:
        status = "PASS" if ok else ("WARN" if warning else "FAIL")
        print(f"[{status}] {label}: {detail}")
        if not ok:
            (warnings if warning else failures).append(f"{label}: {detail}")

    print("=" * 72)
    print("HIGGS / DYGLIB LOCAL ENVIRONMENT PREFLIGHT")
    print("Stage:", args.stage)
    print("Project root:", root)
    print("=" * 72)

    # Interpreter / platform compatibility for the selected cp310 CUDA wheel.
    py_ok = sys.version_info[:2] == (3, 10)
    check("Python", py_ok, sys.version.split()[0] + f" ({sys.executable})")
    check("Platform", sys.platform == "linux" and platform.machine() == "x86_64",
          f"{sys.platform}, {platform.machine()}")
    libc_name, libc_version = platform.libc_ver()
    glibc_ok = libc_name == "glibc" and version_tuple(libc_version) >= MIN_GLIBC
    check("glibc", glibc_ok, f"{libc_name} {libc_version}; CUDA wheel requires glibc >= 2.28")

    # CPU, RAM, storage.
    print("CPU:", platform.processor() or "(platform.processor unavailable)")
    try:
        logical_cpus = os.cpu_count()
        print("Logical CPUs:", logical_cpus)
    except Exception:
        pass
    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            pages_avail = os.sysconf("SC_AVPHYS_PAGES")
            ram_available_gib = page_size * pages_avail / (1024 ** 3)
            check("Available RAM", ram_available_gib >= 4.0,
                  f"{ram_available_gib:.2f} GiB available; target >= 4 GiB")
        except (ValueError, OSError, AttributeError):
            warnings.append("Available RAM could not be measured")
            print("[WARN] Available RAM: could not be measured")
    usage = shutil.disk_usage(root)
    disk_free_gib = usage.free / (1024 ** 3)
    check("Free disk", disk_free_gib >= 10.0,
          f"{disk_free_gib:.1f} GiB available; target >= 10 GiB")

    # NVIDIA driver status.
    rc, nvidia = run([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    nvidia_ok = rc == 0 and bool(nvidia)
    check("NVIDIA driver", nvidia_ok, nvidia if nvidia else "nvidia-smi query failed")
    if nvidia_ok:
        rc2, cuda_line = run(["nvidia-smi"])
        for line in cuda_line.splitlines():
            if "CUDA Version:" in line:
                print("Driver CUDA API capability:", line.strip())
                break

    # Repository state. Dirty state is reported, not treated as an error.
    if (root / ".git").exists():
        _, branch = run(["git", "branch", "--show-current"], cwd=root)
        _, commit = run(["git", "log", "-1", "--oneline"], cwd=root)
        _, status = run(["git", "status", "--short", "--branch"], cwd=root)
        print("Git branch:", branch or "UNKNOWN")
        print("Git HEAD:", commit or "UNKNOWN")
        print("Git status:\n" + (status or "(empty)"))
        dirty_lines = [line for line in status.splitlines()[1:] if line.strip()]
        if dirty_lines:
            check("Git working tree", False,
                  f"{len(dirty_lines)} modified/untracked entries; preserve them, do not reset",
                  warning=True)
        else:
            check("Git working tree", True, "clean")
        check("Expected branch", branch == "project/higgs-data-pipeline", branch or "unknown", warning=True)
    else:
        check("Git repository", False, "No .git directory found at project root")

    # Dataset artifact presence and manifest/hash consistency.
    data_dir = root / "processed_data" / "higgs"
    raw_path = root / "data" / "raw" / "higgs-activity_time.txt.gz"
    expected = [
        raw_path,
        data_dir / "ml_higgs.csv",
        data_dir / "ml_higgs.npy",
        data_dir / "ml_higgs_node.npy",
        data_dir / "node_mapping.csv",
        data_dir / "preprocessing_manifest.json",
    ]
    missing = [str(path.relative_to(root)) for path in expected if not path.is_file()]
    check("Dataset artifacts", not missing,
          "all required raw/processed files present" if not missing else "missing: " + ", ".join(missing))
    if not missing:
        try:
            manifest = json.loads((data_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))
            actual_hash = sha256(raw_path)
            hash_ok = actual_hash == manifest.get("input_sha256")
            check("Raw SHA-256", hash_ok, actual_hash)
            counts_ok = manifest.get("num_events") == 563069 and manifest.get("num_unique_nodes") == 304691
            check("Manifest counts", counts_ok,
                  f"events={manifest.get('num_events')}, nodes={manifest.get('num_unique_nodes')}")
        except Exception as exc:
            check("Manifest integrity", False, repr(exc))

    # Dependencies expected for preprocessing, smoke test, and full trainer.
    modules = ("numpy", "pandas", "tqdm", "torch", "sklearn", "tabulate")
    print("\nPackage availability:")
    for module in modules:
        available = importlib.util.find_spec(module) is not None
        try:
            package_name = "scikit-learn" if module == "sklearn" else module
            version = metadata.version(package_name) if available else "not installed"
        except metadata.PackageNotFoundError:
            version = "importable; distribution version unknown"
        print(f"  {module:10} {'AVAILABLE' if available else 'MISSING':9} {version}")

    torch_available = importlib.util.find_spec("torch") is not None
    if args.stage == "after-install":
        # Import checks catch broken or partially installed packages, not just missing specs.
        for module in ("numpy", "pandas", "tqdm", "sklearn", "tabulate"):
            try:
                __import__(module)
                check(f"Import {module}", True, "import succeeded")
            except Exception as exc:
                check(f"Import {module}", False, repr(exc))
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: F401
            check("scikit-learn metric imports", True, "average_precision_score and roc_auc_score available")
        except Exception as exc:
            check("scikit-learn metric imports", False, repr(exc))

        if not torch_available:
            check("PyTorch", False, "not installed")
        else:
            try:
                import torch
                torch_version = torch.__version__
                cuda_version = torch.version.cuda
                cuda_ok = torch.cuda.is_available()
                check("PyTorch version", torch_version.startswith(EXPECTED_TORCH), torch_version)
                check("PyTorch CUDA runtime", cuda_version == EXPECTED_CUDA, str(cuda_version))
                check("CUDA availability", cuda_ok, str(cuda_ok))
                if cuda_ok:
                    props = torch.cuda.get_device_properties(0)
                    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                    capability = torch.cuda.get_device_capability(0)
                    check("GPU identity", "RTX 3050" in props.name,
                          f"{props.name}, compute capability={capability}", warning=True)
                    check("GPU VRAM", total_bytes >= 3.5 * (1024 ** 3),
                          f"total={total_bytes / (1024 ** 3):.2f} GiB, free={free_bytes / (1024 ** 3):.2f} GiB")
                    check("GPU free memory", free_bytes >= 1.5 * (1024 ** 3),
                          f"{free_bytes / (1024 ** 3):.2f} GiB free; require >= 1.5 GiB before smoke test")
            except Exception as exc:
                check("PyTorch/CUDA inspection", False, repr(exc))
    else:
        check("Pre-install PyTorch state", not torch_available,
              "not installed, as expected" if not torch_available else "already installed; verify before proceeding",
              warning=torch_available)

    # Integration facts: stock trainer parser/metrics are not ready for Higgs as-is.
    config_path = root / "utils" / "load_configs.py"
    metrics_path = root / "utils" / "metrics.py"
    if config_path.is_file():
        source = config_path.read_text(encoding="utf-8")
        includes_higgs = "'higgs'" in source or '"higgs"' in source
        check("Stock trainer accepts Higgs", includes_higgs,
              "Higgs is in parser choices" if includes_higgs else
              "Higgs is not in parser choices; dedicated smoke test bypasses this parser",
              warning=not includes_higgs)
    if metrics_path.is_file():
        metrics_source = metrics_path.read_text(encoding="utf-8")
        needs_sklearn = "from sklearn.metrics" in metrics_source or "import sklearn" in metrics_source
        if needs_sklearn:
            sklearn_available = importlib.util.find_spec("sklearn") is not None
            check("Full-trainer metric dependency", sklearn_available,
                  "scikit-learn installed" if sklearn_available else
                  "scikit-learn is required by utils/metrics.py; install it before full trainer use",
                  warning=not sklearn_available)

    print("\n" + "=" * 72)
    if failures:
        print("PREFLIGHT FAILED")
        for item in failures:
            print(" -", item)
        print("Resolve FAIL items before proceeding.")
        return 1
    if warnings:
        print("PREFLIGHT PASSED WITH WARNINGS")
        for item in warnings:
            print(" -", item)
    else:
        print("PREFLIGHT PASSED")
    print("No files were modified. No model was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
