# DAS-DyGFormer on SNAP Twitter Higgs — Project Status & Execution Guide

## 1. Completed Milestones
- **M1 — Data Pipeline & Audit:** `higgs-activity_time.txt.gz` (563,069 events; 304,691 nodes; one-hot RT/RE/MT) verified with `scripts/validate_higgs_processed.py` and `scripts/audit_higgs_splits.py` (70/15/15 chronological split, 10% held-out inductive nodes, 86.8% new-node test share, zero timestamp boundary leakage).
- **M2 — Fixed Negative Protocol:** Shared 1-vs-1 random & historical negatives generated in `outputs/higgs/negatives/{val,test}_{random,historical}_seed{0,2}.npz` (`tests/test_eval_protocol.py`: 6/6 passed).
- **M3 — First Full Multi-Epoch Baseline (`dygformer_seed0_v2`):**
  - Converged with early stopping at epoch 22 (best epoch 17, 1h 32m on RTX 3050).
  - Best validation (Random NS): **All AP = 91.91%**, **Transductive AP = 94.59%** (peaked at **96.48%** at epoch 4), **New-Node AP = 91.44%**, **All AUC = 89.88%**.
  - Checkpoint saved at `checkpoints/higgs/runs/dygformer_seed0_v2/best.pt` (reusable directly with `--eval-test`; no retraining required).
- **M4 — Full Project Implementation (this release):**
  - `src/higgs/das_memory.py`: Strictly causal (`t_k < t`) beyond-window directed pair index (`CausalDirectedPairIndex`), differentiable 3-channel exponential-decay memory (`MultiChannelCausalMemory`, Appendix A Eq. 1–3), and CPU-only static social prior (`StaticSocialPrior`, Ablation A4).
  - `src/higgs/das_dygformer.py`: Full `DASDyGFormer` with zero-initialized per-head steering (`gamma_self` for Eq. 4 patch bias + `gamma_cross` for query-aware cross-endpoint pair memory + optional `beta_static` for Ablation A4).
  - `src/higgs/static_gat.py`: Pure-PyTorch 2-layer multi-head Static GAT lower bound (train-only collapsed graph, zero temporal leakage).
  - `src/higgs/ranking_metrics.py` & `scripts/make_ranking_negatives.py`: Fixed K-negative tie-safe **MRR** and **Hits@10** (plus Hits@1, Hits@3) for both Random and Historical NS.
  - `scripts/train_higgs.py`: Unified trainer for `StaticGAT`, `GraphMixer`, `TGN` (stateful memory bank with backup/restore), `DyGFormer`, and `DASDyGFormer` (`full`, `untyped`, `no_decay`, `static_prior`) with `--grad-clip 1.0` and one-time `--eval-test`.
  - `tests/test_das_correctness.py`: Unit & causality tests for strict `t_k < t`, zero-init equivalence, gradient flow, ablations, StaticGAT, and MRR/Hits@10.
  - `scripts/analyze_results.py`: Multi-seed Mean ± Std aggregator, DyGLib paper comparison (Reddit & LastFM), Markdown/LaTeX table export, and 4 publication-ready 300-DPI figures.
  - `scripts/run_all_experiments.sh`: Resumable end-to-end execution script.

## 2. Exact Execution Sequence
From the repository root (`conda activate das-dygformer`):

```bash
# 1. Run all unit & causality tests
python -m pytest tests/test_eval_protocol.py tests/test_das_correctness.py -q

# 2. Generate fixed K=50 ranking candidate pools for MRR & Hits@10
python scripts/make_ranking_negatives.py --num-negatives 50

# 3. Quick smoke test of DAS-DyGFormer, TGN, and StaticGAT (~2 min total)
python scripts/train_higgs.py --model DASDyGFormer --smoke --run-name das_smoke
python scripts/train_higgs.py --model TGN --smoke --run-name tgn_smoke
python scripts/train_higgs.py --model StaticGAT --smoke --run-name staticgat_smoke

# 4. (Optional, for Ablation A4) Download & build CPU-only static follower lookup
wget -c -P data/raw https://snap.stanford.edu/data/higgs-social_network.edgelist.gz
python scripts/build_static_prior.py

# 5. Run single-seed full comparison first (~4-6h local) or full 3-seed sweep (Kaggle T4 recommended)
SEEDS="0" bash scripts/run_all_experiments.sh
# Full 3-seed sweep + all ablations + report tables & figures:
bash scripts/run_all_experiments.sh
```
