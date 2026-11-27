# NeuroSync — Grouped Baseline Diagnostics v0.1

This is a *diagnostic*, not a trained Transformer. It reads the existing `trial_features_all.csv` and `trial_targets_all.csv`, then performs **nested GroupKFold** with pair-held-out outer folds and pair-held-out inner folds to choose Ridge alpha. No target information from an outer test pair is used in feature scaling, imputation, or hyperparameter selection.

Run:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Baseline_Diagnostics_v01.zip -d .
python -m unittest discover -s modeling/tests -v
python modeling/baseline_check.py
```

Requires numpy, pandas, scikit-learn. Can be run immediately on the output of `connectivity/run.py --all`; **does not** recalculate PLV or change preprocessing data.

Compares: train-only grand mean, train-only mean conditioned on experimental `condition`, five inter-brain mean PLV features, 15 compact intra/inter PLV means, intra-only features, inter-only features, and all 90 PLV features. All regressions use train-only standardization and Ridge with `alpha` chosen by 4-way inner pair-grouped cross-validation from `[1,10,100,1000,10000]` optimizing validation MAE. Outer evaluation is 5 folds of 6 held-out dyads each. The condition-only baseline is a **covariate comparison**, not an EEG-based model; condition is never a PLV feature input.

Outputs under `outputs/connectivity/baseline_diagnostics/`:

* `nested_cv_summary.csv`: pooled out-of-fold MAE, pair-averaged MAE, RMSE, R2, Pearson, change from grand-mean MAE.
* `nested_cv_predictions.csv`: OOF predictions per (pair,trial).
* `selected_alphas.csv`: selected alpha for each outer fold/model.
* `fold_assignments.csv`: exact test assignment for every pair/trial.
* `feature_sets.json`: exact columns for transparent reproducibility.

**Interpretation:** If these regularized/compact Ridge models do not beat the mean-only and condition-only baselines across unseen pairs, that argues for rechecking signal quality, trial reliability, stimulus-related confounds and target variability **before** claiming that a more complicated Transformer can generalize. A poorly performing Ridge alone does not rule out nonlinear EEG effects.

**Scientific cautions:** Pair 02 is QC-flagged; Pair 05 lacks EEG. PLV can be inflated by shared stimulus, volume conduction and short-window bias. Investigate condition-matched pseudo-dyad and trial-shuffling surrogate controls. Results are exploratory, not final generalization evidence or a statistical significance test.
