#!/usr/bin/env bash
# End-to-end resumable benchmark runner for DAS-DyGFormer on SNAP Twitter Higgs.
# Safely skips any run whose train_log.json / test_report.json already exists.
#
# Usage:
#   bash scripts/run_all_experiments.sh          # full 3-seed suite + ablations + analysis
#   SEEDS="0" bash scripts/run_all_experiments.sh # fast single-seed pass first
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-25}"
PATIENCE="${PATIENCE:-5}"
BATCH_SIZE="${BATCH_SIZE:-200}"
RANKING_MAX="${RANKING_MAX:-10000}"  # set to 0 on Kaggle T4 for full 84,460 test ranking

echo "========================================================================"
echo "1. Verify unit tests & DAS causality / zero-init invariants"
echo "========================================================================"
python -m pytest tests/test_eval_protocol.py tests/test_das_correctness.py -q

echo "========================================================================"
echo "2. Ensure fixed binary + ranking candidate negatives exist"
echo "========================================================================"
python scripts/make_higgs_negatives.py
python scripts/make_ranking_negatives.py --num-negatives 50

run_and_test() {
    local model="$1"
    local seed="$2"
    local run_name="$3"
    shift 3
    local extra_args=("$@")

    local log_file="outputs/higgs/runs/${run_name}/train_log.json"
    local test_file="outputs/higgs/runs/${run_name}/test_report.json"

    if [[ ! -f "$log_file" ]]; then
        echo ">>> TRAIN: ${run_name} (${model}, seed=${seed})"
        python scripts/train_higgs.py             --model "$model" --seed "$seed" --run-name "$run_name"             --batch-size "$BATCH_SIZE" --epochs "$EPOCHS" --patience "$PATIENCE"             --extra-val-strategies historical --grad-clip 1.0             "${extra_args[@]}"
    else
        echo "[skip train] ${run_name} already trained."
    fi

    if [[ ! -f "$test_file" ]]; then
        echo ">>> TEST ONCE: ${run_name}"
        python scripts/train_higgs.py             --model "$model" --seed "$seed" --run-name "$run_name"             --eval-test --ranking-max-events "$RANKING_MAX"             "${extra_args[@]}"
    else
        echo "[skip test] ${run_name} already tested."
    fi
}

echo "========================================================================"
echo "3. Evaluate existing DyGFormer seed 0 checkpoint (dygformer_seed0_v2)"
echo "========================================================================"
if [[ -f "checkpoints/higgs/runs/dygformer_seed0_v2/best.pt" && ! -f "outputs/higgs/runs/dygformer_seed0_v2/test_report.json" ]]; then
    python scripts/train_higgs.py         --model DyGFormer --seed 0 --run-name dygformer_seed0_v2         --eval-test --ranking-max-events "$RANKING_MAX"
fi

echo "========================================================================"
echo "4. Run 3-seed Baselines (StaticGAT, GraphMixer, TGN, DyGFormer)"
echo "========================================================================"
for s in $SEEDS; do
    run_and_test StaticGAT "$s" "staticgat_seed${s}"
    run_and_test GraphMixer "$s" "graphmixer_seed${s}"
#    run_and_test TGN "$s" "tgn_seed${s}" --batch-size 64 --eval-batch-size 64 --num-neighbors 10 --num-layers 1
    if [[ "$s" == "0" && -f "checkpoints/higgs/runs/dygformer_seed0_v2/best.pt" ]]; then
        echo "[reuse] Using existing dygformer_seed0_v2 for DyGFormer seed 0."
    else
        run_and_test DyGFormer "$s" "dygformer_seed${s}"
    fi
done

echo "========================================================================"
echo "5. Run 3-seed Proposed Method: DAS-DyGFormer (Full)"
echo "========================================================================"
for s in $SEEDS; do
    run_and_test DASDyGFormer "$s" "dasdygformer_seed${s}" --das-mode full
done

echo "========================================================================"
echo "6. Run Controlled Ablations: A2 (Untyped), A3 (No Decay), A4 (+Static Prior)"
echo "========================================================================"
for s in $SEEDS; do
    run_and_test DASDyGFormer "$s" "dasdygformer_untyped_seed${s}" --das-mode untyped
    run_and_test DASDyGFormer "$s" "dasdygformer_no_decay_seed${s}" --das-mode no_decay
    if [[ -f "processed_data/higgs/static_social_keys.npy" ]]; then
        run_and_test DASDyGFormer "$s" "dasdygformer_static_prior_seed${s}" --das-mode static_prior
    else
        echo "[note] Skipping A4 static_prior (run scripts/build_static_prior.py first if higgs-social_network.edgelist.gz is downloaded)."
    fi
done

echo "========================================================================"
echo "7. Aggregate Results, Compare vs. Paper & Generate Report Figures"
echo "========================================================================"
python scripts/analyze_results.py
