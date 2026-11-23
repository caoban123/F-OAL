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
