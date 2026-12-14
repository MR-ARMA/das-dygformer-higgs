#!/usr/bin/env bash
# Safe dependency resolver/installer for the existing das-dygformer Conda env.
# Default mode is dry-run. Installation requires the explicit --install flag.
set -euo pipefail

MODE="${1:---dry-run}"
if [[ "$MODE" != "--dry-run" && "$MODE" != "--install" ]]; then
  echo "Usage: bash scripts/install_local_gpu_dependencies.sh [--dry-run|--install]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${CONDA_DEFAULT_ENV:-}" != "das-dygformer" ]]; then
  echo "STOP: activate the existing environment first: conda activate das-dygformer" >&2
  echo "Current CONDA_DEFAULT_ENV: ${CONDA_DEFAULT_ENV:-<unset>}" >&2
  exit 2
fi

python - <<'PY'
import platform, sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"STOP: expected Python 3.10, got {sys.version.split()[0]} ({sys.executable})")
if sys.platform != "linux" or platform.machine() != "x86_64":
    raise SystemExit(f"STOP: expected Linux x86_64, got {sys.platform}/{platform.machine()}")
libc_name, libc_version = platform.libc_ver()
try:
    parts = tuple(int(p) for p in libc_version.split(".")[:2])
except ValueError:
    parts = (0, 0)
if libc_name != "glibc" or parts < (2, 28):
    raise SystemExit(f"STOP: CUDA wheel needs glibc >= 2.28; found {libc_name} {libc_version}")
print("Interpreter/platform checks passed:", sys.version.split()[0], platform.machine(), f"{libc_name} {libc_version}")
PY

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "STOP: nvidia-smi is unavailable; resolve the NVIDIA driver first." >&2
  exit 2
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv

# Check, rather than blindly reinstall, the existing CUDA-enabled PyTorch.
TORCH_STATE="$(python - <<'PY'
try:
    import torch
    print(f"{torch.__version__}|{torch.version.cuda}|{int(torch.cuda.is_available())}")
except Exception:
    print("MISSING|MISSING|0")
PY
)"
IFS='|' read -r TORCH_VERSION TORCH_CUDA TORCH_CUDA_OK <<< "$TORCH_STATE"
TORCH_OK=0
if [[ "$TORCH_VERSION" == 2.14.1* && "$TORCH_CUDA" == "13.2" && "$TORCH_CUDA_OK" == "1" ]]; then
  TORCH_OK=1
  echo "[PASS] Existing PyTorch is already correct: ${TORCH_VERSION}, CUDA ${TORCH_CUDA}, CUDA available."
else
  echo "[INFO] PyTorch needs installation/repair: ${TORCH_STATE}"
fi

EXTRAS=("scikit-learn==1.7.2" "tabulate==0.9.0")

echo
echo "[1/2] Resolving missing full-trainer dependencies (binary wheels only)..."
python -m pip install --dry-run --only-binary=:all: "${EXTRAS[@]}"

if [[ "$TORCH_OK" -eq 0 ]]; then
  echo
echo "[2/2] Resolving official PyTorch CUDA 13.2 wheel..."
  python -m pip install --dry-run --only-binary=:all: \
    torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
else
  echo
echo "[2/2] PyTorch resolution skipped: the required CUDA build is already installed."
fi

if [[ "$MODE" == "--dry-run" ]]; then
  echo
echo "DRY-RUN COMPLETE. No packages were installed."
  echo "Review the plans above, then run: bash scripts/install_local_gpu_dependencies.sh --install"
  exit 0
fi

if [[ "$TORCH_OK" -eq 0 ]]; then
  echo
echo "Installing PyTorch 2.14.1 with the official CUDA 13.2 wheel index..."
  python -m pip install --only-binary=:all: \
    torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
else
  echo
echo "Keeping the existing verified PyTorch installation; no reinstall performed."
fi

echo
echo "Installing scikit-learn and tabulate..."
python -m pip install --only-binary=:all: "${EXTRAS[@]}"

echo
echo "Checking dependency consistency..."
python -m pip check

python - <<'PY'
import torch
import sklearn
import tabulate
assert torch.__version__.startswith("2.14.1"), torch.__version__
assert torch.version.cuda == "13.2", torch.version.cuda
assert torch.cuda.is_available(), "CUDA is not available"
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("scikit-learn:", sklearn.__version__)
print("tabulate:", tabulate.__version__)
PY

echo
echo "DEPENDENCY SETUP COMPLETED. Now run:"
echo "  python scripts/preflight_higgs_environment.py --stage after-install"
