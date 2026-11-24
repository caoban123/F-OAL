# Poster result tables

## E3: classifier swap on the same features (A_avg %, mean ± std, 3 seeds)

| Dataset | F-OAL | NCM | SLDA | RanPAC |
|---|---|---|---|---|
| CIFAR-100 | 90.59 ± 0.16 | 83.43 ± 0.60 | 89.97 ± 0.15 | 91.74 ± 0.06 |
| DTD | 85.86 ± 0.93 | 78.05 ± 1.47 | 75.45 ± 1.87 | 86.11 ± 1.14 |
| FGVC-Aircraft | 64.22 ± 3.70 | 37.36 ± 4.06 | 61.00 ± 4.35 | 66.18 ± 3.51 |

## E4: backbone x head (A_avg %, mean of 3 seeds)

**CIFAR-100**

| Backbone | F-OAL | NCM | SLDA | RanPAC |
|---|---|---|---|---|
| augreg2_in21k_ft_in1k | 90.59 | 83.43 | 89.97 | 91.74 |
| augreg_in1k | 80.40 | 66.42 | 80.04 | – |
| lvd142m | 93.25 | 88.41 | 92.14 | – |

**DTD**

| Backbone | F-OAL | NCM | SLDA | RanPAC |
|---|---|---|---|---|
| augreg2_in21k_ft_in1k | 85.86 | 78.05 | 75.45 | 86.11 |
| augreg_in1k | 79.18 | 73.10 | 67.65 | – |
| lvd142m | 87.26 | 79.61 | 78.94 | – |

**FGVC-Aircraft**

| Backbone | F-OAL | NCM | SLDA | RanPAC |
|---|---|---|---|---|
| augreg2_in21k_ft_in1k | 64.22 | 37.36 | 61.00 | 66.18 |
| augreg_in1k | 50.05 | 28.06 | 48.31 | – |
| lvd142m | 79.78 | 42.93 | 80.61 | – |

## E5/E9: picking gamma and D (A_avg %, 3 seeds)

| Dataset | Default γ=1, D=1000 | Picked on test (paper) | Picked on train-val (online) | Optimism | GCV γ, D=1000 |
|---|---|---|---|---|---|
| CIFAR-100 | 90.59 ± 0.16 | 92.07 ± 0.12 | 91.35 ± 0.94 | 0.72 ± 1.06 | 90.73 ± 0.14 |
| DTD | 85.86 ± 0.93 | 86.47 ± 1.14 | 84.11 ± 2.23 | 2.36 ± 2.58 | 85.63 ± 1.16 |
| FGVC-Aircraft | 64.22 ± 3.70 | 65.82 ± 3.59 | 61.37 ± 5.63 | 4.45 ± 3.03 | 63.22 ± 3.90 |

## E10: float32 vs float64 RLS (official update; A_avg %)

| Dataset | D | gamma | float64 | float32 | float32, symmetrized R |
|---|---|---|---|---|---|
| FGVC-Aircraft | 1000 | 1 | 64.22 | 64.22 | 64.22 |
| FGVC-Aircraft | 1000 | 0.1 | 63.86 | 63.87 | 63.87 |
| FGVC-Aircraft | 1000 | 0.01 | 60.06 | 52.79 | 60.07 |
| FGVC-Aircraft | 1000 | 0.001 | 55.45 | 9.44 | 55.10 |
| FGVC-Aircraft | 5000 | 1 | 64.86 | 64.88 | – |
| FGVC-Aircraft | 5000 | 0.1 | 61.20 | 60.96 | – |
| FGVC-Aircraft | 5000 | 0.01 | 57.90 | 27.23 | – |
| FGVC-Aircraft | 5000 | 0.001 | 53.06 | 7.18 | – |
| CIFAR-100 | 1000 | 1 | 90.41 | 90.41 | – |
| CIFAR-100 | 1000 | 0.1 | 90.56 | 90.53 | – |
| CIFAR-100 | 1000 | 0.01 | 90.54 | 90.52 | – |
| CIFAR-100 | 1000 | 0.001 | 90.54 | 8.05 | – |

## E11: long-tailed streams (intra-task; A_avg % / rare-third accuracy %)

**CIFAR-100**

| Head | rho=1 | rho=10 | rho=50 | rho=100 |
|---|---|---|---|---|
| F-OAL | 90.59 / 86.7 | 85.88 / 63.5 | 76.87 / 37.4 | 72.38 / 26.1 |
| F-OAL + AIR weights | 90.59 / 86.7 | 89.95 / 85.3 | 88.45 / 80.9 | 86.92 / 76.2 |
| SLDA | 89.97 / 85.3 | 88.48 / 81.4 | 85.08 / 73.8 | 81.75 / 65.6 |
| NCM | 83.43 / 77.5 | 83.07 / 76.1 | 81.85 / 71.2 | 80.76 / 65.2 |
| RanPAC | 91.74 / 88.3 | – | – | 75.03 / 36.9 |

**FGVC-Aircraft**

| Head | rho=1 | rho=10 | rho=50 | rho=100 |
|---|---|---|---|---|
| F-OAL | 64.22 / 52.9 | 40.39 / 5.5 | 29.12 / 0.6 | 26.14 / 0.1 |
| F-OAL + AIR weights | 64.38 / 53.4 | 48.44 / 31.0 | 37.44 / 13.0 | 34.58 / 10.5 |
| SLDA | 61.00 / 56.2 | 34.67 / 8.8 | 27.02 / 0.6 | 25.80 / 0.2 |
| NCM | 37.36 / 29.1 | 30.57 / 13.4 | 24.33 / 4.2 | 23.38 / 2.7 |
| RanPAC | 66.18 / 55.1 | – | – | 28.33 / 0.9 |

## E12: drifting DTD domains clean→blur→noise→gray→lowres (%, mean of 3 seeds)

| Head | Current domain (mean over stages) | Last domain, end | All domains, end | Seen domains (mean over stages) |
|---|---|---|---|---|
| foal | 68.85 | 59.73 | 68.76 | 70.86 |
| foal_lam0.999 | 68.91 | 59.62 | 68.66 | 70.84 |
| foal_lam0.995 | 68.93 | 60.33 | 67.92 | 70.17 |
| foal_lam0.99 | 68.46 | 59.71 | 65.45 | 68.64 |
| foal_lam0.98 | 66.45 | 56.60 | 59.77 | 64.71 |
| ncm | 56.83 | 46.25 | 55.37 | 58.84 |
| slda | 66.82 | 56.69 | 67.10 | 69.04 |
