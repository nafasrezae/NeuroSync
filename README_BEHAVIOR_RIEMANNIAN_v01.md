# NeuroSync — Behavioral baseline + incremental Riemannian EEG v1.0

## Scientific question

Does EEG covariance geometry add predictive information **beyond observed same-trial behavioral synchronization** when estimating the mean Joint Agency rating `(rating_A + rating_B)/2` for a **previously unseen dyad**?

Previous analysis on the same 30 QC-approved dyads found held-out:

- Condition-only MAE ≈ **1.0489**
- Condition + Behavior MAE ≈ **0.9115**
- Condition + Riemannian independent intra MAE ≈ **1.0376**
- Condition + Riemannian joint full MAE ≈ **1.0383**

These are **prior results**, not results of this package. This package must be evaluated on the user's original Mac data before making a claim about the new combinations.

## Files installed

- `modeling/behavior_riemannian_v01.py`: evaluate and report incremental models
- `modeling/tests/test_behavior_riemannian_v01.py`: 10 tests, including full simulated 5-fold comparison and protection against held-out-label leakage

No existing source code is replaced. No re-extraction of EEG is required. Only new results under `outputs/modeling/behavior_riemannian_v01/` are written.

### Required existing files from prior successful runs

- `modeling/behavior_erp_v01.py` (with v0.1.1 alignment patch)
- `modeling/riemannian_v01.py`
- `modeling/riemannian_independent_v02.py`
- `outputs/connectivity/trial_targets_all.csv`
- `outputs/modeling/behavior_erp_v01/sub-XX/features.csv` (30 pairs; 1200 source trial rows including two QC-excluded rows)
- `outputs/modeling/riemannian_v01/sub-XX/trial_covariances.npz` (30 pairs)
- `outputs/modeling/riemannian_independent_v02/sub-XX/independent_covariances.npz` (30 pairs)
- `outputs/modeling/behavior_erp_v01/oof_predictions.csv` (previous held-out condition/behavior predictions)
- `outputs/modeling/riemannian_independent_v02/oof_predictions.csv` (previous held-out Riemannian reference predictions)

Python environment already used in earlier steps with NumPy, pandas, scikit-learn, SciPy, MNE.

## Run on Mac

1. Put `NeuroSync_Behavior_Riemannian_v01.zip` in `~/Downloads`.

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Behavior_Riemannian_v01.zip -d .
python -m unittest discover -s modeling/tests -p 'test_behavior_riemannian_v01.py' -v
```

2. Optional one-outer-fold smoke test (exploratory, **NOT** a final score):

```bash
python modeling/behavior_riemannian_v01.py --smoke
```

3. Real five-fold held-out evaluation:

```bash
python modeling/behavior_riemannian_v01.py --evaluate
```

To reduce BLAS thread contention, if needed:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python modeling/behavior_riemannian_v01.py --evaluate
```

**The new script reads source features and covariances from disk. It does not download anything, re-extract EEG, or change existing outputs.**

## Exactly which models are reported?

1. `condition_baseline`: per-condition mean, trained on outer-train dyads only.
2. `condition_plus_behavior`: refitted to reproduce the original behavioral model and original held-out predictions exactly.
3. `condition_plus_riem_intra_independent_oas`: previously validated out-of-fold benchmark from Riemannian v0.2 (not retrained here).
4. `condition_plus_riem_full_joint_oas_v01`: previously validated out-of-fold benchmark from Riemannian v0.2 (not retrained here).
5. `condition_plus_behavior_riem_intra_independent_oas`: **new** behavior + independently estimated A/B covariance correction.
6. `condition_plus_behavior_riem_full_joint_oas_v01`: **new** behavior + full 54-channel covariance correction.

The previous out-of-fold Riemannian predictions are included for convenient comparison, but the key new experiments are models **5** and **6**. All models share the same 1198 trial keys and five pair-held-out folds. The script **stops** if the previously recorded condition/behavior predictions, labels, trial IDs, or folds disagree with the new run.

## Modeling and leakage safeguards

- Exactly 30 pairs; Pair 02 excluded after QC; Pair 05 absent EEG.
- Exactly 1198 QC-approved trials; `(8,11)` and `(17,31)` exist in source behavior features but are not included in the model.
- Five outer `GroupKFold` splits by dyad: 24 train pairs and 6 unseen test pairs per fold.
- Original behavior-only model uses the prior project's `SimpleImputer -> StandardScaler -> Ridge` with training-only condition residual targets and original inner selection grid.
- A second Ridge learns only the residual *left by the behavior model on its own training data* from the Riemannian features. It is evaluated on held-out inner groups; alpha and `EEG_gamma ∈ {0, 0.25, 0.5, 1}` are selected by training-dyad inner `GroupKFold`.
- `EEG_gamma = 0` yields **exactly** the behavior-only prediction. The gate is selected using inner training/validation dyads only, never outer-test ratings.
- SPD logarithms are pointwise label-free features. Tangent reference, feature standardization, model coefficients, and trial imputation are fitted on training dyads only.
- Final predictions on held-out dyads clipped to `[1,7]`, following previous models.
- Pair-bootstrap 95% intervals summarize the difference in **per-dyad MAE**. Negative differences mean the first model is better.
- Original source files, prior OOF predictions and original source scripts are read-only; all new outputs are in a versioned folder.

## Main output files

For full run: `outputs/modeling/behavior_riemannian_v01/`

| File | Content |
| --- | --- |
| `summary.csv` | MAE, RMSE, R², accuracy within ±0.5/±1.0 for all six models |
| `paired_model_comparisons.csv` | **Direct incremental** comparisons against Behavior-only, and Full vs Intra |
| `chosen_parameters.csv` | Per-fold behavior alpha/gamma and EEG alpha/gamma |
| `oof_predictions.csv` | Held-out predictions for each of the 1198 QC-approved trials |
| `pair_errors.csv` | Per-dyad prediction errors; useful for fold robustness |
| `evaluation_info.json` | Reproducibility and limitations |

Smoke outputs instead go to `outputs/modeling/behavior_riemannian_v01/smoke/`.

## Important scientific interpretation

1. `MeanSynchronizationPerformance` is a behavioral measurement **during the same trial** for which subjective Joint Agency was rated. Thus, this predicts **after/during task execution**, not before the task and not from EEG alone.
2. Independent Intra and Full do **not** differ *only* by an interbrain block: Intra uses two separate OAS shrinkage estimates, while Full uses one joint 54-channel OAS shrinkage estimate. Therefore, Full-vs-Intra is a representation comparison, not an isolated causal test of interbrain synchronization.
3. On 30 previously reused dyads, these results are **exploratory**. Nested pair CV prevents train/test dyad overlap but does not negate selection bias from repeatedly developing models against the same dataset. Report all tested models and uncertainty; independent new data are needed for confirmatory generalization.
4. Non-improvement of the selected N1/P2 or Riemannian feature models does not imply that the brain carries no information about Joint Agency.

## How to read the most important contrast

After evaluation, inspect:

```bash
cat outputs/modeling/behavior_riemannian_v01/paired_model_comparisons.csv
cat outputs/modeling/behavior_riemannian_v01/summary.csv
```

Focus on the rows comparing
- `condition_plus_behavior_riem_intra_independent_oas` vs `condition_plus_behavior`
- `condition_plus_behavior_riem_full_joint_oas_v01` vs `condition_plus_behavior`

If the difference is negative with a pair-bootstrap interval reliably below zero, these are exploratory signs of incremental neural predictive information beyond the measured behavioral synchronization.
