# DAS-DyGFormer on SNAP Twitter Higgs — Aggregated Experimental Results

## Test Performance — Random Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static GAT (Lower Bound) | 1 | 64.35 | 91.00 | 59.38 | 67.40 | 15.36 | 38.13 |
| GraphMixer | 1 | 90.63 | 91.82 | 90.48 | 91.14 | 56.61 | 89.08 |
| TGN | 1 | 85.44 | 89.99 | 84.69 | 80.94 | 50.86 | 71.75 |
| DyGFormer (A1: γ=0) | 1 | 93.09 | 96.45 | 92.52 | 91.08 | 72.13 | 86.77 |
| DAS-DyGFormer (A2: Untyped) | 1 | 93.65 | 96.67 | 93.16 | 91.50 | 77.82 | 91.93 |
| DAS-DyGFormer (A3: No Decay) | 1 | 93.10 | 96.47 | 92.56 | 90.92 | 65.65 | 83.87 |
| DAS-DyGFormer (Full) | 1 | 93.14 | 96.43 | 92.61 | 90.97 | 71.94 | 86.07 |
| DAS-DyGFormer (A4: +Static Prior) | 1 | 97.56 | 98.46 | 97.41 | 96.97 | 83.66 | 95.44 |

## Test Performance — Historical Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static GAT (Lower Bound) | 1 | 41.53 | 46.91 | 43.29 | 29.29 | 10.16 | 38.63 |
| GraphMixer | 1 | 74.83 | 73.18 | 75.08 | 73.09 | 29.75 | 58.79 |
| TGN | 1 | 63.94 | 66.68 | 63.53 | 57.18 | 23.36 | 39.76 |
| DyGFormer (A1: γ=0) | 1 | 50.00 | 52.24 | 49.67 | 32.89 | 40.34 | 58.63 |
| DAS-DyGFormer (A2: Untyped) | 1 | 44.12 | 44.26 | 44.09 | 20.60 | 42.60 | 62.47 |
| DAS-DyGFormer (A3: No Decay) | 1 | 44.24 | 52.76 | 42.93 | 24.00 | 33.11 | 51.45 |
| DAS-DyGFormer (Full) | 1 | 33.03 | 38.29 | 32.39 | 9.18 | 42.90 | 59.24 |
| DAS-DyGFormer (A4: +Static Prior) | 1 | 58.74 | 53.76 | 59.44 | 42.71 | 63.66 | 76.49 |

## Improvement of DAS-DyGFormer (Full) over Vanilla DyGFormer (A1)

| Negative Sampling | Partition | Δ AP (pp) | Δ AUC (pp) | Δ MRR (pp) | Δ Hits@10 (pp) |
|---|---|---:|---:|---:|---:|
| random | all | +0.05 | -0.11 | -0.19 | -0.70 |
| random | transductive | -0.02 | -0.11 | +0.34 | +0.38 |
| random | new_node | +0.08 | -0.09 | -0.27 | -0.86 |
| historical | all | -16.97 | -23.70 | +2.56 | +0.61 |
| historical | transductive | -13.95 | -20.18 | +4.79 | +0.46 |
| historical | new_node | -17.29 | -24.23 | +2.22 | +0.63 |

## Cross-Dataset Comparison with Published DyGLib Paper (Yu et al., NeurIPS 2023)

| Model | Reddit (Paper, Trans. AP) | LastFM (Paper, Trans. AP) | Higgs (Ours, Trans. AP) | Higgs (Ours, New-Node AP) |
|---|---:|---:|---:|---:|
| DyGFormer | 99.22 ± 0.01 | 92.45 | 96.45 | 92.52 |
| TGN | 98.63 ± 0.06 | — | 89.99 | 84.69 |
| GraphMixer | 97.31 ± 0.01 | — | 91.82 | 90.48 |

## Learned DAS-DyGFormer Continuous-Time Memory Dynamics (Full Model)

| Channel | Learned λ_r (hour⁻¹) | Half-Life ln(2)/λ_r (hours) | Learned Weight w_r |
|---|---:|---:|---:|
| RT | 0.12 | 5.74 | 1.43 |
| RE | 0.25 | 2.82 | 0.91 |
| MT | 0.16 | 4.29 | 1.06 |

