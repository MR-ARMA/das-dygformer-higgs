# DAS-DyGFormer on Higgs — Aggregated Experimental Results

## Test Performance — Random Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 55.91 | 65.34 | 54.47 | 55.91 | 15.17 | 11.80 |
| EdgeBank (tw) | 1 | 51.87 | 52.60 | 51.76 | 51.87 | 7.49 | 3.79 |
| Heuristic (Causal Recency+Role) | 1 | 87.68 | 87.60 | 87.73 | 82.08 | 59.00 | 79.98 |
| Static GAT (Lower Bound) | 1 | 61.49 | 90.37 | 59.93 | 66.78 | 14.50 | 37.74 |
| GraphMixer | 1 | 91.61 | 88.14 | 92.25 | 88.82 | 69.69 | 84.97 |
| DyGFormer (A1: γ=0) | 1 | 92.47 | 88.34 | 93.06 | 89.67 | 71.76 | 85.88 |
| DAS-DyGFormer (Full) | 1 | 92.30 | 88.73 | 92.80 | 89.81 | 72.20 | 86.86 |
| Heuristic (+Static Prior) | 1 | 95.65 | 93.47 | 95.99 | 93.56 | 81.28 | 92.91 |
| DyGFormer (+Static Prior) | 1 | 97.76 | 96.00 | 98.01 | 96.99 | 88.45 | 96.02 |
| DAS-DyGFormer (A4: +Static Prior) | 1 | 97.35 | 95.31 | 97.61 | 96.73 | 82.93 | 94.68 |

## Test Performance — Historical Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 45.34 | 41.86 | 46.26 | 5.91 | 13.20 | 11.80 |
| EdgeBank (tw) | 1 | 51.77 | 52.50 | 51.66 | 51.82 | 7.37 | 3.79 |
| Heuristic (Causal Recency+Role) | 1 | 74.14 | 68.37 | 74.92 | 71.90 | 6.19 | 9.40 |
| Static GAT (Lower Bound) | 1 | 53.30 | 40.84 | 55.75 | 46.96 | 9.30 | 38.33 |
| GraphMixer | 1 | 91.74 | 84.91 | 92.64 | 90.40 | 36.17 | 58.48 |
| DyGFormer (A1: γ=0) | 1 | 98.06 | 96.53 | 98.28 | 97.84 | 36.11 | 55.58 |
| DAS-DyGFormer (Full) | 1 | 97.75 | 96.30 | 97.97 | 97.52 | 36.74 | 56.32 |
| Heuristic (+Static Prior) | 1 | 82.31 | 78.70 | 82.84 | 80.22 | 30.93 | 47.39 |
| DyGFormer (+Static Prior) | 1 | 98.23 | 96.94 | 98.42 | 97.82 | 64.48 | 80.04 |
| DAS-DyGFormer (A4: +Static Prior) | 1 | 97.27 | 96.34 | 97.40 | 96.70 | 60.20 | 73.86 |

## Test Performance — Inductive Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 45.34 | 41.86 | 46.26 | 5.91 | 12.95 | 11.80 |
| EdgeBank (tw) | 1 | 51.66 | 52.36 | 51.55 | 51.76 | 7.37 | 3.79 |
| Heuristic (Causal Recency+Role) | 1 | 70.98 | 65.32 | 71.76 | 69.80 | 5.37 | 4.88 |
| Static GAT (Lower Bound) | 1 | 52.19 | 48.62 | 53.24 | 55.08 | 7.95 | 9.51 |
| GraphMixer | 1 | 90.01 | 82.25 | 91.03 | 88.20 | 34.13 | 47.11 |
| DyGFormer (A1: γ=0) | 1 | 97.77 | 96.20 | 98.01 | 97.54 | 34.22 | 46.14 |
| DAS-DyGFormer (Full) | 1 | 97.61 | 96.11 | 97.83 | 97.38 | 35.00 | 46.72 |
| Heuristic (+Static Prior) | 1 | 81.75 | 78.21 | 82.27 | 79.89 | 30.00 | 40.20 |
| DyGFormer (+Static Prior) | 1 | 98.13 | 96.78 | 98.33 | 97.69 | 63.75 | 74.30 |
| DAS-DyGFormer (A4: +Static Prior) | 1 | 97.05 | 96.03 | 97.20 | 96.43 | 59.64 | 68.16 |

## DAS-DyGFormer (Full) vs. Vanilla DyGFormer (A1)

| Strategy | Partition | Δ AP (pp) | p (t-test / Wilc.) | Δ AUC (pp) | Δ MRR (pp) | p_MRR | Δ Hits@10 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| random | all | -0.17 | — | +0.14 | +0.44 | — | +0.98 |
| random | transductive | +0.39 | — | +1.11 | +0.20 | — | +2.21 |
| random | new_node | -0.27 | — | -0.04 | +0.47 | — | +0.79 |
| historical | all | -0.30 | — | -0.32 | +0.63 | — | +0.74 |
| historical | transductive | -0.23 | — | -0.22 | -1.00 | — | -0.15 |
| historical | new_node | -0.31 | — | -0.33 | +0.87 | — | +0.87 |
| inductive | all | -0.16 | — | -0.16 | +0.77 | — | +0.58 |
| inductive | transductive | -0.09 | — | -0.04 | -0.78 | — | -0.91 |
| inductive | new_node | -0.17 | — | -0.18 | +1.01 | — | +0.81 |

## Fair Static-Prior Comparison: DAS-DyGFormer (A4) vs. DyGFormer (+Static Prior)

| Strategy | Partition | Δ AP (pp) | p (t-test / Wilc.) | Δ AUC (pp) | Δ MRR (pp) | p_MRR | Δ Hits@10 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| random | all | -0.42 | — | -0.26 | -5.52 | — | -1.34 |
| random | transductive | -0.69 | — | -0.98 | -4.17 | — | -1.98 |
| random | new_node | -0.40 | — | -0.22 | -5.72 | — | -1.24 |
| historical | all | -0.96 | — | -1.12 | -4.28 | — | -6.18 |
| historical | transductive | -0.60 | — | -0.72 | -0.37 | — | -2.67 |
| historical | new_node | -1.01 | — | -1.18 | -4.87 | — | -6.71 |
| inductive | all | -1.08 | — | -1.26 | -4.11 | — | -6.14 |
| inductive | transductive | -0.75 | — | -0.88 | -0.97 | — | -2.13 |
| inductive | new_node | -1.13 | — | -1.32 | -4.58 | — | -6.74 |

## Stratified Analysis — Warm vs. Cold Pairs & Interaction Channels (AP %)

| Model | Strategy | Warm AP | Cold AP | Warm MRR | Cold MRR | RT AP | RE AP | MT AP |
|---|---|---:|---:|---:|---:| ---:| ---:| ---:|
| EdgeBank (inf) | random | 99.99 | 50.00 | — | — | 53.81 | 60.37 | 58.25 |
| EdgeBank (tw) | random | 65.81 | 50.00 | — | — | 51.00 | 54.27 | 52.72 |
| Heuristic (Causal Recency+Role) | random | 68.86 | 89.82 | — | — | 89.98 | 75.44 | 86.40 |
| Static GAT (Lower Bound) | random | 66.26 | 60.98 | 33.46 | 11.96 | 61.06 | 62.67 | 61.92 |
| GraphMixer | random | 92.61 | 91.50 | 73.02 | 69.24 | 92.89 | 86.32 | 90.71 |
| DyGFormer (A1: γ=0) | random | 79.46 | 94.03 | 49.98 | 74.68 | 93.75 | 86.21 | 91.67 |
| DAS-DyGFormer (Full) | random | 81.18 | 93.65 | 51.54 | 74.97 | 93.50 | 86.49 | 91.52 |
| Heuristic (+Static Prior) | random | 78.58 | 97.56 | — | — | 97.17 | 92.84 | 93.78 |
| DyGFormer (+Static Prior) | random | 90.34 | 98.53 | 63.36 | 91.81 | 98.11 | 97.13 | 97.34 |
| DAS-DyGFormer (A4: +Static Prior) | random | 89.96 | 98.02 | 59.52 | 86.06 | 97.78 | 96.12 | 96.88 |
| EdgeBank (inf) | historical | 50.00 | 50.00 | — | — | 46.73 | 43.19 | 44.09 |
| EdgeBank (tw) | historical | 65.76 | 50.00 | — | — | 50.89 | 54.11 | 52.65 |
| Heuristic (Causal Recency+Role) | historical | 47.53 | 76.95 | — | — | 76.92 | 63.35 | 71.88 |
| Static GAT (Lower Bound) | historical | 50.80 | 53.78 | 19.37 | 7.95 | 53.00 | 55.77 | 53.38 |
| GraphMixer | historical | 90.99 | 91.84 | 46.76 | 34.75 | 93.10 | 86.53 | 90.56 |
| DyGFormer (A1: γ=0) | historical | 92.60 | 98.73 | 25.28 | 37.56 | 98.43 | 96.63 | 97.74 |
| DAS-DyGFormer (Full) | historical | 92.12 | 98.44 | 28.19 | 37.89 | 98.15 | 96.24 | 97.41 |
| Heuristic (+Static Prior) | historical | 53.89 | 85.18 | — | — | 84.88 | 81.15 | 78.26 |
| DyGFormer (+Static Prior) | historical | 93.02 | 98.85 | 29.44 | 69.17 | 98.50 | 97.74 | 97.90 |
| DAS-DyGFormer (A4: +Static Prior) | historical | 92.55 | 97.83 | 28.93 | 64.38 | 97.62 | 96.05 | 96.96 |
| EdgeBank (inf) | inductive | 50.00 | 50.00 | — | — | 46.73 | 43.19 | 44.09 |
| EdgeBank (tw) | inductive | 65.63 | 50.00 | — | — | 50.79 | 54.06 | 52.53 |
| Heuristic (Causal Recency+Role) | inductive | 45.34 | 73.81 | — | — | 73.54 | 61.42 | 68.82 |
| Static GAT (Lower Bound) | inductive | 51.00 | 52.39 | 22.29 | 6.03 | 52.02 | 53.97 | 52.07 |
| GraphMixer | inductive | 89.09 | 90.13 | 45.23 | 32.64 | 91.58 | 83.71 | 88.72 |
| DyGFormer (A1: γ=0) | inductive | 92.01 | 98.49 | 23.14 | 35.71 | 98.18 | 96.10 | 97.47 |
| DAS-DyGFormer (Full) | inductive | 91.89 | 98.32 | 26.70 | 36.11 | 98.02 | 95.84 | 97.30 |
| Heuristic (+Static Prior) | inductive | 53.22 | 84.62 | — | — | 84.17 | 80.75 | 77.92 |
| DyGFormer (+Static Prior) | inductive | 92.75 | 98.77 | 27.59 | 68.58 | 98.40 | 97.62 | 97.81 |
| DAS-DyGFormer (A4: +Static Prior) | inductive | 92.14 | 97.65 | 27.80 | 63.90 | 97.40 | 95.73 | 96.77 |

## Calibration & Score Inversion Audit (Lower Inversion Rate Is Better)

| Model | Strategy | Pos Logit Mean | Neg Logit Mean | Logit Margin | Paired Inversion (%) |
|---|---|---:|---:|---:|---:|
| Static GAT (Lower Bound) | random | -3.52 | -8.16 | 4.63 | 24.10 |
| GraphMixer | random | 1.52 | -1.82 | 3.34 | 9.48 |
| DyGFormer (A1: γ=0) | random | 2.22 | -1.68 | 3.89 | 10.54 |
| DAS-DyGFormer (Full) | random | 2.21 | -1.69 | 3.90 | 10.61 |
| DyGFormer (+Static Prior) | random | 4.72 | -3.30 | 8.02 | 3.05 |
| DAS-DyGFormer (A4: +Static Prior) | random | 6.00 | -3.69 | 9.69 | 3.49 |
| Static GAT (Lower Bound) | historical | -3.52 | -2.02 | -1.50 | 49.13 |
| GraphMixer | historical | 1.52 | -2.15 | 3.68 | 9.41 |
| DyGFormer (A1: γ=0) | historical | 2.22 | -3.98 | 6.19 | 2.16 |
| DAS-DyGFormer (Full) | historical | 2.21 | -3.82 | 6.04 | 2.51 |
| DyGFormer (+Static Prior) | historical | 4.72 | -4.23 | 8.95 | 2.22 |
| DAS-DyGFormer (A4: +Static Prior) | historical | 6.00 | -4.14 | 10.13 | 3.32 |
| Static GAT (Lower Bound) | inductive | -3.52 | -5.68 | 2.16 | 36.66 |
| GraphMixer | inductive | 1.52 | -1.96 | 3.48 | 11.43 |
| DyGFormer (A1: γ=0) | inductive | 2.22 | -3.87 | 6.08 | 2.43 |
| DAS-DyGFormer (Full) | inductive | 2.21 | -3.77 | 5.99 | 2.61 |
| DyGFormer (+Static Prior) | inductive | 4.72 | -4.16 | 8.88 | 2.28 |
| DAS-DyGFormer (A4: +Static Prior) | inductive | 6.00 | -4.06 | 10.05 | 3.51 |

## Computational Efficiency & Resource Profile

| Model | Trainable Params | Mean Epoch (s) | Infer (ms / 512 pairs) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| Static GAT (Lower Bound) | 100,821 | 72.7 | 26.9 | 0.93 |
| GraphMixer | 642,501 | 166.9 | 86.1 | 1.91 |
| DyGFormer (A1: γ=0) | 1,087,035 | 315.8 | 222.9 | 1.50 |
| DAS-DyGFormer (Full) | 1,087,375 | 634.3 | 279.4 | 1.53 |
| DyGFormer (+Static Prior) | 1,117,225 | 341.0 | 276.0 | 1.50 |
| DAS-DyGFormer (A4: +Static Prior) | 1,087,383 | 639.1 | 286.5 | 1.54 |

## Learned DAS-DyGFormer Continuous-Time Memory Dynamics (Full Model)

| Channel | Learned λ_r (hour⁻¹) | Half-Life ln(2)/λ_r (hours) | Learned Weight w_r |
|---|---:|---:|---:|
| RT | 0.23 | 3.07 | 1.24 |
| RE | 0.23 | 3.07 | 1.24 |
| MT | 0.23 | 3.07 | 1.24 |

## DAS-DyGFormer Attention Diagnostics (Positive vs. Historical Negative Queries)

| Layer | Pos Entropy | Hist-Neg Entropy | Pos src→dst Mass | Hist-Neg src→dst Mass |
|---|---:|---:|---:|---:|
| Layer 0 | 2.555 | 2.486 | 70.47 | 73.32 |
| Layer 1 | 3.649 | 3.022 | 47.81 | 53.37 |

