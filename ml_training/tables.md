## Data cleaning

| Item | Raw | After cleaning |
|---|---|---|
| Normal flows | 40073 | 26424 |
| MITM ARP spoofing flows | 35377 | 9807 |
| Total | 75450 | 36231 |

## Main results (mean ± std over repeats; C is pooled over folds)

| Scenario | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A: raw (with duplicates) | No-ML baseline | 0.909 ± 0.001 | 0.842 ± 0.003 | 0.992 ± 0.001 | 0.911 ± 0.001 | 0.918 ± 0.002 |
| A: raw (with duplicates) | Random Forest | 0.980 ± 0.001 | 0.970 ± 0.001 | 0.988 ± 0.001 | 0.979 ± 0.001 | 0.994 ± 0.000 |
| A: raw (with duplicates) | Gradient Boosting | 0.982 ± 0.001 | 0.969 ± 0.001 | 0.994 ± 0.001 | 0.981 ± 0.001 | 0.996 ± 0.000 |
| A: raw (with duplicates) | MLP (neural net) | 0.979 ± 0.001 | 0.966 ± 0.003 | 0.990 ± 0.001 | 0.978 ± 0.001 | 0.994 ± 0.001 |
| A: raw (with duplicates) | Src_IP lookup (shortcut check) | 0.905 ± 0.001 | 0.844 ± 0.002 | 0.979 ± 0.000 | 0.907 ± 0.001 | 0.945 ± 0.001 |
| B: de-duplicated, random split | No-ML baseline | 0.948 ± 0.003 | 0.839 ± 0.007 | 1.000 ± 0.000 | 0.912 ± 0.004 | 0.968 ± 0.001 |
| B: de-duplicated, random split | Random Forest | 0.983 ± 0.001 | 0.963 ± 0.003 | 0.976 ± 0.004 | 0.970 ± 0.003 | 0.997 ± 0.001 |
| B: de-duplicated, random split | Gradient Boosting | 0.987 ± 0.001 | 0.965 ± 0.004 | 0.989 ± 0.001 | 0.977 ± 0.002 | 0.998 ± 0.000 |
| B: de-duplicated, random split | MLP (neural net) | 0.982 ± 0.003 | 0.951 ± 0.011 | 0.984 ± 0.003 | 0.967 ± 0.005 | 0.996 ± 0.001 |
| B: de-duplicated, random split | Src_IP lookup (shortcut check) | 0.855 ± 0.002 | 0.776 ± 0.007 | 0.652 ± 0.007 | 0.709 ± 0.004 | 0.923 ± 0.002 |
| C*: unseen devices, pooled over folds | No-ML baseline | 0.945 | 0.832 | 0.997 | 0.907 | 0.966 |
| C*: unseen devices, pooled over folds | Random Forest | 0.911 | 0.843 | 0.826 | 0.834 | 0.972 |
| C*: unseen devices, pooled over folds | Gradient Boosting | 0.919 | 0.845 | 0.858 | 0.851 | 0.970 |
| C*: unseen devices, pooled over folds | MLP (neural net) | 0.911 | 0.868 | 0.791 | 0.828 | 0.975 |
| C*: unseen devices, pooled over folds | Src_IP lookup (shortcut check) | 0.201 | 0.015 | 0.030 | 0.020 | 0.099 |

## Efficiency (scenario B)

| Model | Train time (s) | Inference (ms per 1,000 flows) |
|---|---|---|
| No-ML baseline | 0.67 | 0.03 |
| Random Forest | 1.80 | 8.45 |
| Gradient Boosting | 1.16 | 4.32 |
| MLP (neural net) | 8.89 | 1.88 |
