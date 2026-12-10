# HRC-Net ML/DL Training Code

Separate from the live ARP-Shield website/dashboard code. This folder holds the
training and evaluation code for the HRC-Net extension (rule + CNN hybrid
detector), run on Google Colab against the public IoTID20 dataset.

- `colab_dl.py` — CNN and CNN-LSTM training/evaluation (scenarios B & C)
- `colab_gbm.py` — Gradient-boosting models (XGBoost, LightGBM) for comparison
- `run_experiments.py` — Runs all baseline models (Random Forest, rule baseline, etc.) and collects results
- `make_figures.py` — Generates all figures from results
- `results_summary.csv`, `stats.json`, `table_*.csv`, `tables.md` — numeric results
- `fig*.png` — figures used in the report/presentation

This code is not yet wired into the live Flask dashboard or the Scapy sensor
(see graduation report, Chapter 16, "Remaining Work").
