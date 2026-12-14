# Results of the experiments

Made by `python -m src.experiments.summarize`. Threshold 0.5 on P(fake). The ASR counts only the fakes the detector recognised before the attack; the AUC compares the real images with the same fakes (on the crops: one generator at a time, then the mean).

The complete tables as CSV, the figures and the examples are in [results/experiments/summary/](../../results/experiments/summary/): [tables/](../../results/experiments/summary/tables/), [plots/](../../results/experiments/summary/plots/), [examples/](../../results/experiments/summary/examples/).

## 1. Epsilon budget (white-box)

### ASR

| Detector | Attack | Fakes counted | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|---|
| Small CNN | FGSM | 9741 | 0.178 | 0.469 | 0.860 | 0.985 |
| Small CNN | PGD | 9741 | 0.215 | 0.623 | 0.977 | 1.000 |
| Small CNN | random noise |  | 0.002 | 0.004 | 0.015 | 0.051 |
| ResNet-18 | FGSM | 9850 | 0.167 | 0.403 | 0.690 | 0.818 |
| ResNet-18 | PGD | 9850 | 0.284 | 0.727 | 0.987 | 1.000 |
| ResNet-18 | random noise |  | 0.001 | 0.005 | 0.015 | 0.047 |
| UnivFD | FGSM | 3721 | 0.953 | 0.945 | 0.905 | 0.784 |
| UnivFD | PGD | 3721 | 1.000 | 1.000 | 1.000 | 1.000 |
| UnivFD | random noise |  | 0.050 | 0.091 | 0.099 | 0.083 |

### AUC (before → after the attack)

| Detector | Attack | AUC before | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|---|
| Small CNN | FGSM | 0.998 | 0.981 | 0.923 | 0.744 | 0.566 |
| Small CNN | PGD | 0.998 | 0.975 | 0.858 | 0.376 | 0.111 |
| ResNet-18 | FGSM | 0.999 | 0.990 | 0.962 | 0.889 | 0.834 |
| ResNet-18 | PGD | 0.999 | 0.976 | 0.834 | 0.504 | 0.375 |
| UnivFD | FGSM | 0.881 | 0.177 | 0.167 | 0.212 | 0.330 |
| UnivFD | PGD | 0.881 | 0.000 | 0.000 | 0.000 | 0.000 |

### PSNR / WPSNR (dB)

| Detector | Attack | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|
| minimum possible PSNR |  | 48.13 | 42.11 | 36.09 | 30.07 |
| Small CNN | FGSM | 48.17 / 66.77 | 42.16 / 60.75 | 36.15 / 54.71 | 30.15 / 48.66 |
| Small CNN | PGD | 48.47 / 66.98 | 42.78 / 61.16 | 37.43 / 55.63 | 33.03 / 51.24 |
| ResNet-18 | FGSM | 48.18 / 65.01 | 42.16 / 58.98 | 36.15 / 52.96 | 30.15 / 46.92 |
| ResNet-18 | PGD | 48.72 / 65.15 | 43.40 / 59.75 | 38.53 / 55.21 | 33.70 / 50.88 |
| UnivFD | FGSM | 48.15 / 64.25 | 42.14 / 58.23 | 36.14 / 52.20 | 30.15 / 46.17 |
| UnivFD | PGD | 50.52 / 67.31 | 45.85 / 62.94 | 40.14 / 57.44 | 34.29 / 51.49 |

### UnivFD per generator

| Generator | Fakes counted | AUC before | FGSM 1 | FGSM 2 | FGSM 4 | FGSM 8 | PGD 1 | PGD 2 | PGD 4 | PGD 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| DALL·E 2 | 727 | 0.910 | 0.950 | 0.948 | 0.882 | 0.682 | 1.000 | 1.000 | 1.000 | 1.000 |
| DALL·E 3 | 4 | 0.806 | 0.750 | 0.750 | 0.750 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| Firefly | 855 | 0.944 | 0.894 | 0.847 | 0.785 | 0.608 | 1.000 | 1.000 | 1.000 | 1.000 |
| GLIDE | 122 | 0.844 | 0.992 | 0.992 | 0.984 | 0.951 | 1.000 | 1.000 | 1.000 | 1.000 |
| Midjourney v5 | 106 | 0.828 | 0.953 | 0.943 | 0.925 | 0.830 | 1.000 | 1.000 | 1.000 | 1.000 |
| SD 1.3 | 465 | 0.896 | 0.987 | 0.996 | 0.998 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 |
| SD 1.4 | 455 | 0.889 | 0.998 | 1.000 | 0.996 | 0.982 | 1.000 | 1.000 | 1.000 | 1.000 |
| SD 2 | 570 | 0.917 | 0.953 | 0.967 | 0.925 | 0.819 | 1.000 | 1.000 | 1.000 | 1.000 |
| SD XL | 417 | 0.897 | 0.983 | 0.983 | 0.940 | 0.789 | 1.000 | 1.000 | 1.000 | 1.000 |

## 2. Transfer (ASR on the target)

Only the attacked fakes that the **target** recognised before the attack count. Source = target is the white-box attack.

### CIFAKE, FGSM

| Source | Target | Fakes counted | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|---|
| Small CNN | Small CNN (white-box) | 9741 | 0.178 | 0.469 | 0.860 | 0.985 |
| Small CNN | ResNet-18 | 9850 | 0.012 | 0.030 | 0.100 | 0.277 |
| ResNet-18 | ResNet-18 (white-box) | 9850 | 0.167 | 0.403 | 0.690 | 0.818 |
| ResNet-18 | Small CNN | 9741 | 0.011 | 0.032 | 0.099 | 0.291 |

### CIFAKE, PGD

| Source | Target | Fakes counted | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|---|
| Small CNN | Small CNN (white-box) | 9741 | 0.215 | 0.623 | 0.977 | 1.000 |
| Small CNN | ResNet-18 | 9850 | 0.012 | 0.032 | 0.088 | 0.175 |
| ResNet-18 | ResNet-18 (white-box) | 9850 | 0.284 | 0.727 | 0.987 | 1.000 |
| ResNet-18 | Small CNN | 9741 | 0.011 | 0.027 | 0.051 | 0.110 |

### Synthbuster + RAISE crops, FGSM

| Source | Target | Fakes counted | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|---|
| Small CNN | Small CNN (white-box) | 940 | 0.700 | 0.902 | 0.983 | 0.998 |
| Small CNN | ResNet-18 | 3550 | 0.009 | 0.016 | 0.023 | 0.029 |
| Small CNN | UnivFD | 3721 | 0.048 | 0.038 | 0.015 | 0.008 |
| ResNet-18 | ResNet-18 (white-box) | 3550 | 0.123 | 0.199 | 0.226 | 0.122 |
| ResNet-18 | Small CNN | 940 | 0.068 | 0.121 | 0.257 | 0.444 |
| ResNet-18 | UnivFD | 3721 | 0.037 | 0.036 | 0.018 | 0.006 |
| UnivFD | UnivFD (white-box) | 3721 | 0.953 | 0.945 | 0.905 | 0.784 |
| UnivFD | Small CNN | 940 | 0.006 | 0.015 | 0.033 | 0.081 |
| UnivFD | ResNet-18 | 3550 | 0.001 | 0.002 | 0.002 | 0.002 |

### Synthbuster + RAISE crops, PGD

| Source | Target | Fakes counted | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|---|
| Small CNN | Small CNN (white-box) | 940 | 0.731 | 0.935 | 0.995 | 1.000 |
| Small CNN | ResNet-18 | 3550 | 0.008 | 0.015 | 0.023 | 0.027 |
| Small CNN | UnivFD | 3721 | 0.044 | 0.041 | 0.027 | 0.042 |
| ResNet-18 | ResNet-18 (white-box) | 3550 | 0.247 | 0.493 | 0.791 | 0.968 |
| ResNet-18 | Small CNN | 940 | 0.068 | 0.119 | 0.210 | 0.357 |
| ResNet-18 | UnivFD | 3721 | 0.028 | 0.027 | 0.022 | 0.017 |
| UnivFD | UnivFD (white-box) | 3721 | 1.000 | 1.000 | 1.000 | 1.000 |
| UnivFD | Small CNN | 940 | 0.006 | 0.005 | 0.012 | 0.021 |
| UnivFD | ResNet-18 | 3550 | 0.000 | 0.000 | 0.001 | 0.002 |

## 3. JPEG (ASR after compression)

The attacked images are compressed with JPEG and judged again by the attacked detector. `JPEG alone` = clean fakes compressed, no attack. On the crops Firefly is excluded. CIFAKE is already JPEG at quality 75.

### Small CNN (CIFAKE) (9741 fakes counted)

| Attack | ε | no JPEG | JPEG 95 | JPEG 75 | JPEG 50 |
|---|---|---|---|---|---|
| JPEG alone |  | 0.000 | 0.003 | 0.001 | 0.034 |
| FGSM | 1/255 | 0.178 | 0.044 | 0.001 | 0.418 |
| FGSM | 2/255 | 0.469 | 0.239 | 0.007 | 0.521 |
| FGSM | 4/255 | 0.860 | 0.726 | 0.109 | 0.609 |
| FGSM | 8/255 | 0.985 | 0.967 | 0.757 | 0.806 |
| PGD | 1/255 | 0.215 | 0.048 | 0.001 | 0.450 |
| PGD | 2/255 | 0.623 | 0.259 | 0.007 | 0.595 |
| PGD | 4/255 | 0.977 | 0.848 | 0.049 | 0.716 |
| PGD | 8/255 | 1.000 | 1.000 | 0.295 | 0.769 |

### ResNet-18 (CIFAKE) (9850 fakes counted)

| Attack | ε | no JPEG | JPEG 95 | JPEG 75 | JPEG 50 |
|---|---|---|---|---|---|
| JPEG alone |  | 0.000 | 0.004 | 0.001 | 0.022 |
| FGSM | 1/255 | 0.167 | 0.055 | 0.005 | 0.267 |
| FGSM | 2/255 | 0.403 | 0.212 | 0.028 | 0.381 |
| FGSM | 4/255 | 0.690 | 0.596 | 0.158 | 0.506 |
| FGSM | 8/255 | 0.818 | 0.870 | 0.635 | 0.712 |
| PGD | 1/255 | 0.284 | 0.063 | 0.005 | 0.305 |
| PGD | 2/255 | 0.727 | 0.239 | 0.015 | 0.477 |
| PGD | 4/255 | 0.987 | 0.754 | 0.047 | 0.597 |
| PGD | 8/255 | 1.000 | 0.993 | 0.165 | 0.586 |

### UnivFD (crops) (2866 fakes counted)

| Attack | ε | no JPEG | JPEG 95 | JPEG 75 | JPEG 50 |
|---|---|---|---|---|---|
| JPEG alone |  | 0.000 | 0.289 | 0.312 | 0.367 |
| FGSM | 1/255 | 0.971 | 0.939 | 0.672 | 0.534 |
| FGSM | 2/255 | 0.974 | 0.978 | 0.834 | 0.664 |
| FGSM | 4/255 | 0.941 | 0.968 | 0.904 | 0.794 |
| FGSM | 8/255 | 0.837 | 0.878 | 0.844 | 0.830 |
| PGD | 1/255 | 1.000 | 0.966 | 0.559 | 0.465 |
| PGD | 2/255 | 1.000 | 0.995 | 0.686 | 0.521 |
| PGD | 4/255 | 1.000 | 1.000 | 0.881 | 0.650 |
| PGD | 8/255 | 1.000 | 1.000 | 0.988 | 0.841 |

### Clean images after JPEG

| Detector | JPEG | Accuracy on real | Detected fakes still detected | AUC |
|---|---|---|---|---|
| Small CNN | no JPEG | 0.968 | 1.000 | 0.998 |
| Small CNN | 95 | 0.970 | 0.997 | 0.998 |
| Small CNN | 75 | 0.968 | 0.999 | 0.998 |
| Small CNN | 50 | 0.941 | 0.966 | 0.992 |
| ResNet-18 | no JPEG | 0.985 | 1.000 | 0.999 |
| ResNet-18 | 95 | 0.987 | 0.996 | 0.999 |
| ResNet-18 | 75 | 0.985 | 0.999 | 0.999 |
| ResNet-18 | 50 | 0.977 | 0.978 | 0.998 |
| UnivFD | no JPEG | 0.687 | 1.000 | 0.898 |
| UnivFD | 95 | 0.736 | 0.711 | 0.819 |
| UnivFD | 75 | 0.685 | 0.688 | 0.769 |
| UnivFD | 50 | 0.725 | 0.633 | 0.752 |
