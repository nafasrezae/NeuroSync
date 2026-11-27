# NeuroSync — Phase 2, Riemannian Mean–Difference Dual-Head Ridge v1.0

## Purpose

**Do the EEG features predict the signed *difference* between the two individual Joint Agency ratings, or do they only help predict the shared mean?** This package explicitly trains and evaluates two heads rather than interpreting better personal-rating MAE as evidence of disagreement decoding.

Each trial has two **original, separately recorded** labels `rating_A`, `rating_B` in [1,7], and we set

- `m = (rating_A + rating_B)/2` (mean)
- `d = rating_A - rating_B` (**signed**, not absolute, difference)
- `pred_A = clip(pred_m + pred_d/2, 1, 7)`
- `pred_B = clip(pred_m - pred_d/2, 1, 7)`

Both targets are learned from existing 30 pairs, 1198 QC-approved trials; the 2,396 ratings are **not statistically independent**. Pair 02 remains excluded for EEG QC, Pair 05 has no EEG; trials `(8,11)` and `(17,31)` have no QC-approved EEG windows.

## Installation (adds code without overwriting old experiments)

Copy the archive into `~/Downloads` and run:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Individual_MeanDifference_v01.zip -d .
python -m unittest discover -s modeling/tests -p 'test_individual_mean_difference_v01.py' -v
```

Requirements are the already-installed `numpy`, `pandas`, `scipy`, `scikit-learn`, `mne`. These existing scripts must remain installed:

- `modeling/individual_riemannian_v01.py`
- `modeling/riemannian_v01.py`
- `modeling/riemannian_independent_v02.py`
- `modeling/behavior_riemannian_v01.py`
- `modeling/behavior_erp_v01.py`

The original caches and behavior tables must be present from previously completed runs:

- `outputs/connectivity/trial_targets_all.csv`
- `outputs/modeling/riemannian_v01/sub-XX/trial_covariances.npz`
- `outputs/modeling/riemannian_independent_v02/sub-XX/independent_covariances.npz`
- `outputs/modeling/behavior_erp_v01/sub-XX/features.csv`
- `outputs/modeling/behavior_erp_v01/oof_predictions.csv` (baseline freeze check)

The optional old individual benchmark is read from `outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv` when available; this prior model is **not retrained or selected** by the new script.

## Execute

First a *single outer-fold smoke test*, **not reportable**:

```bash
python modeling/individual_mean_difference_v01.py --smoke
```

Then complete **5-fold GroupKFold outer / 4-fold GroupKFold inner** evaluation:

```bash
python modeling/individual_mean_difference_v01.py --evaluate
```

If desired:

```bash
python modeling/individual_mean_difference_v01.py --evaluate --bootstrap-draws 5000
```

All new artifacts are written under `outputs/modeling/individual_mean_difference_v01/`; smoke outputs go to its separate `smoke/` directory. No raw EEG, cleaned FIF, original labels, previous models, nor prior summary files are changed.

## Architecture / explicit mathematical symmetry

Independent 27-channel A/B OAS covariance matrices were previously computed for theta, alpha, beta. Each person's band-wise log-SPD tangent feature vector `f_A`, `f_B` has 1,134 dimensions.

**Mean head:** 2,268 exchange-invariant features `[ (f_A+f_B)/2, |f_A-f_B| ]`. The base predictor is Condition + same-trial `MeanSynchronizationPerformance`. The Ridge EEG head fits residual mean scores and its shrinkage factor `gamma_m` is chosen by inner GroupKFold; `gamma_m=0` disables EEG. Train-only log-Euclidean reference and StandardScaler are used.

**Signed difference head:** 1,134 oriented features `f_A-f_B`, Ridge trained directly on `rating_A-rating_B`; **no intercept and no centering of the difference feature vector**. Hence swapping A and B reverses its prediction while leaving the mean head unchanged. This head has its own inner-GroupKFold selection of alpha and `gamma_d`, optimizing held-out **signed-difference MAE** with `gamma_d=0` as a zero-difference null. Positive shrinkage is *not* forced.

This is a **factorized, dual-head linear regression** rather than a deep neural network; the two heads solve different regularized regression losses, with their outputs jointly used to reconstruct two personal scores. This study does not yet train a temporal transformer.

No test labels are used to train, select parameters, fit references/scalers or change model architecture. However, the same 30 dyads have been used in several preceding exploratory analyses. Report the results as exploratory, not as untouched external generalization.

## Five models to compare

| Model | Predicted mean | Predicted signed A-B difference |
|---|---|---|
| `condition_zero` | Condition-only | **0** |
| `behavior_zero` | Condition + Behavior | **0** |
| `behavior_mean_eeg_zero` | Behavior + Invariant Riemannian EEG | **0** |
| `behavior_diff_eeg` | Condition + Behavior | Signed Riemannian EEG head |
| `behavior_both_eeg` | Behavior + Invariant EEG mean head | Signed Riemannian EEG difference head |
| `previous_behavior_self` (optional) | Prior individually trained model's predictions | Difference of its two predictions |

The `previous_behavior_self` row is a **frozen, retrospective comparator** from the previous experiment; it does not affect model fitting or selection. Likewise, the Condition/Behavior OOF predictions are checked against the previous behavioral evaluation and cause a hard failure if inconsistent.

**Primary success criterion:** the signed difference MAE of `behavior_diff_eeg` or `behavior_both_eeg` must improve on the **zero-difference** baseline, with pair-level uncertainty and per-dyad consistency reported. A lower overall personal MAE alone is *not* sufficient. R², Pearson r, within-dyad centered r, and predicted difference SD are also reported to detect collapsed or biased difference estimates.

## Output files

At `outputs/modeling/individual_mean_difference_v01/`:

- `summary.csv`: A, B, pooled individuals, reconstructed mean, and signed difference scores for each model.
- **`difference_summary.csv`**: signed A-B difference MAE, RMSE, R², Pearson r, pair-centered r, real/predicted SD and nonzero sign accuracy.
- `person_summary.csv`: MAE/RMSE/R² and percentages within ±0.5/±1 for A, B and pooled.
- **`paired_model_comparisons.csv`**: signed-difference, pooled-individual, mean MAE differences with dyad-bootstrap 95% intervals; negative = first model better.
- **`oof_mean_difference_predictions.csv`**: exact held-out predictions and head values per trial.
- **`chosen_parameters.csv`**: inner-training-selected behavior / mean EEG / difference EEG alpha and gamma per outer fold.
- `run_info.json`: specifications, trial counts, exploratory limitations.

Note: `gamma_d=0` in many folds is a legitimate result (no generalizable signed EEG difference). Since behavior is measured *during the same trial*, this is post-performance prediction, not pre-performance or online inference.

## Interpretation

The earlier individual model reduced pooled personal MAE from ~1.1124 to ~1.0829 with EEG, but its signed A-B disagreement MAE was **~1.1798**, slightly worse than simply predicting difference zero (**~1.1686**). The new experiment addresses that failure mode directly; **it has not yet produced any results from the Mac's real EEG**. Synthetic passing tests only establish implementation correctness. Avoid post hoc tuning against the outer-fold results when making confirmatory claims.
