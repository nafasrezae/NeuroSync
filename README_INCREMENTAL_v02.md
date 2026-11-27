# NeuroSync — Incremental EEG Diagnostic v0.2

**What this answers:** do existing PLV features improve prediction of mean trial Joint Agency **above the experimental-condition baseline** on held-out pairs?

This is a *non-destructive* patch that only adds `modeling/incremental_check.py` and its tests. It requires the already-installed Baseline Diagnostics v0.1 (`modeling/baseline_check.py`) and your precomputed connectivity CSVs. It does **not** recompute EEG, PLV, wPLI, or relabel trials.

## Install

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Incremental_PairCV_v02.zip -d .
python -m unittest discover -s modeling/tests -v
python modeling/incremental_check.py
```

Output: `outputs/connectivity/baseline_diagnostics/incremental_condition/`:
- `summary.csv` — out-of-fold error for mean, condition-only, condition + PLV variants, and exploratory paired cluster-bootstrap intervals for delta relative to condition-only;
- `predictions.csv` — predictions and fold assignment per trial;
- `selected_alphas.csv` — inner CV alpha per outer fold;
- `pair_deltas.csv` — pair-level error differences (positive = PLV worse);
- `run_info.json` — methods and exact feature sets.

## Design

- **Outer 5-fold GroupKFold**: hold out entire pairs.
- **Inner 4-fold GroupKFold**: choose Ridge alpha from `[1, 10, 100, 1000, 10000, 100000, 1000000]` using *only outer-training pairs*.
- Baseline is `mean(y_train | experimental_condition)`; conditional means are re-estimated from each inner-training fold when tuning.
- Ridge learns `y_train - baseline_train` from PLV features only. Test predictions = condition-only prediction + Ridge correction, clipped to [1,7]. No test labels are used.
- Feature standardization is fitted inside training folds only.
- Baselines tested: all-pair mean, condition-only, condition + five inter-brain mean PLV features, condition + compact 15, condition + intra-only (35), condition + inter-only (50), and condition + all PLV (90).
- Data from Pair 02 and Pair 05 remain excluded under your current `trial_features_all.csv`.

## Interpretation

Primary contrast: `condition_plus_inter_5` vs `condition_baseline` in `summary.csv`. Negative `pair_avg_MAE_delta_vs_condition` means improved error on held-out pairs. Positive means worse. The paired bootstrap 95% interval is *exploratory*, because predictions across outer folds share training pairs and the 30 sampled pairs are a small cluster sample. It is not proof of a generalizable neural signal or a formal hypothesis test.

Model comparisons are exploratory (several variants are considered). Don't choose a final Transformer architecture or claim EEG superiority from tiny point improvements. Check invariance to alternative pair-held-out partitions and *same-stimulus pseudo-dyad controls* before interpreting interbrain connectivity as inter-person neural interaction.

**Important:** This patch compares *trial-level features*; it does not treat overlapping windows as independent observations. It cannot evaluate whether condition differences or stimulus-evoked synchrony account for the PLV patterns.
