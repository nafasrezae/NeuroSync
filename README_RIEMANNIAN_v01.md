# NeuroSync — Riemannian SPD Feature Validation v0.1

## Aim

Compare regularized **spatial EEG covariance** against existing PLV features and the **condition-only behavioral baseline** on identical joint-action trials and the same **pair-held-out outer/inner CV**. This is a distinct signal representation, not a geometric transform of PLV.

Expected original data: 30 dyads (all `sub-01..32` except **02**, unresolved EEG-QC, and **05**, no EEG), 1,198 rated trials, each with at least one QC-passed synchronized EEG window. All read-only inputs are from the already completed v0.5 preprocessing and v0.1 connectivity pipeline.

## Install and test (macOS)

From the project directory:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Riemannian_v01.zip -d .
python -m pip install -r modeling/requirements_riemannian_v01.txt
python -m unittest discover -s modeling/tests -p 'test_riemannian_v01.py' -v
```

This **Log-Euclidean Riemannian implementation** uses NumPy/SciPy eigenvalue-based symmetric matrix logarithms directly. The `pyriemann` package is **not required**. Log-Euclidean geometry is a proper Riemannian metric on SPD matrices, but **is not** the affine-invariant Riemannian metric (AIRM). An independent `pyriemann.TangentSpace(metric='riemann')` replication may be added later.

## First test: one real pair

```bash
python modeling/riemannian_v01.py --pair 1
```

It should report 40 retained trials; 54 x 54 x 3 SPD matrices are saved for the 40 trials in:

`outputs/modeling/riemannian_v01/sub-01/trial_covariances.npz`

## Extract all validated pairs

```bash
python modeling/riemannian_v01.py --all
```

The extraction caches each pair; repeating `--all` skips pairs whose **source fingerprint** is unchanged. Use `--force` only if changing the implementation/config. The operation does not change clean EEG, PLV files, targets, or earlier models.

## Grouped nested CV — start with fewer dimensions

```bash
python modeling/riemannian_v01.py --evaluate
```

Compares on the **same trials and five outer group folds**:

- `condition_baseline`: train-pair means per task condition only
- `condition_plus_plv_inter3_reference`: three PLV graph-summary features (theta, alpha, beta), using the same training-only residual model family for a fair, contemporaneous reference
- `condition_plus_riem_roi_intra`: log-Euclidean covariance features, separate within-brain coarse ROI matrices, **no interbrain terms**
- `condition_plus_riem_roi_full`: full two-brain coarse ROI SPD covariance, **includes interbrain terms**

Coarse ROIs are deterministic scalp-group averages (frontal, central, parietal, temporal and occipital when present in the canonical 27-channel montage). Both individual brains are represented. Number of ROIs is checked across all pairs.

After inspecting the ROI results, optional more expensive full-resolution analyses:

```bash
python modeling/riemannian_v01.py --evaluate --views channel_intra channel_inter channel_full
```

These give 27+27 channels at full spatial resolution, per frequency band. Full-view tangent vectors can have **thousands** of dimensions; with only 30 independent pairs, treat these runs as exploratory and expect more RAM and computation.

## Signal processing and geometry

1. Read each person's preprocessed clean FIF, validate against `aligned_windows.npz` and metadata, and preserve the same 27-channel ordering.
2. Per trial, select **nonoverlapping** windows among the EEG-QC-passed synchronized 4-s windows. Do not duplicate overlapping signal segments in covariance estimation.
3. Filter **continuous** cleaned signals with 4th-order zero-phase Butterworth filters, then use only the interior of each retained window (discard 0.5 s at each edge). Bands: theta 4–8, alpha 8–13, beta 13–30 Hz. Delta is excluded in this first analysis because of 4-second epochs and filter/estimation stability concerns.
4. Pool selected samples **within that same trial only**. Multiply EEG by `1e6` for microvolt units, estimate 54×54 OAS shrinkage covariance, and add a fixed `1e-4 × mean(diagonal)` jitter. Confirm every covariance is strictly symmetric positive-definite (SPD).
5. Project each covariance to coarse ROI space when applicable, compute the symmetric principal matrix logarithm, and vectorize with √2 scaling on off-diagonals. This is the **Log-Euclidean tangent representation**.
6. The log-Euclidean reference is the **mean of matrix logs on training pairs only**. Every inner and outer training split fits its own reference and scaler. A **pointwise** matrix logarithm can be cached before CV: it does not estimate anything from other participants, labels, or test-fold distributions.
7. Use `GroupKFold(5)` outside and `GroupKFold(4)` inside, grouped **by pair**. Inner CV chooses Ridge alpha from `[1e2,...,1e7]` and a residual coefficient gamma from `{0,0.25,0.5,1}`. Allowing gamma=0 makes condition-only an eligible conservative option. Selection uses inner **pair-averaged MAE**. The labels and task condition are not Riemannian feature columns; condition only enters as an explicit train-fitted baseline offset.
8. Keep final targets 1–7 and preserve one independent label per **trial**, not per window.

**Spatial separation:** `roi_intra` is built using matrix logarithms of individual within-brain covariance submatrices. `roi_full` uses the full joint covariance; both are SPD. `channel_inter` is the off-diagonal block of the *matrix logarithm* of the full SPD covariance, not the non-SPD raw cross-covariance block treated as a separate manifold.

**Interpretation:** Raw cross-brain covariance may reflect common audiovisual drive, volume conduction and motor activity; a positive result does not imply directionality or a causal interaction. The original average reference can induce rank deficiency; OAS plus diagonal stabilization addresses strict SPD geometry but does not restore lost signal rank. Original Pair 02 remains excluded for QC, and Pair 05 remains excluded due to missing EEG. Full EEG/manual ICA and electrode QC still matter.

## Files

All new output is **only** in `outputs/modeling/riemannian_v01/`:

- `sub-XX/trial_covariances.npz`: `covariances [n_trials,3,54,54]` + trial/band/channel order and nonoverlap counts
- `sub-XX/complete.json`: per-pair input-fingerprint and processing details
- `oof_predictions.csv`: held-out trial-level predictions (including condition-only and contemporaneous PLV reference)
- `summary.csv`: MAE/RMSE/R² and paired dyad-bootstrap 95% intervals relative to condition baseline
- `chosen_parameters.csv`: inner-selected Ridge regularization and residual multiplier by fold
- `evaluation_info.json`: exact assumptions and available views

**Important research note:** The project has repeatedly tested ideas on the same 30 pairs. All new model comparisons are **exploratory** even with nested CV. An untouched external dataset or a separately predeclared evaluation is necessary for strong confirmatory claims.

## If installation or extraction fails

Run the one-pair command first and copy the complete traceback. `Pair 01` should produce 40 covariance matrices with positive eigenvalues. Ensure the project has the original `A_clean_raw.fif`, `B_clean_raw.fif`, `aligned_windows.npz`, `window_metadata.csv`, and connectivity target files. This package never reprocesses EEG or alters any saved ratings.
