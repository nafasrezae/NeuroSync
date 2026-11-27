# NeuroSync — CBraMod Frozen Spatial-ROI v0.3

## Purpose

A single, **exploratory** spatial-pooling ablation motivated by the completed CBraMod diagnostic audit:

- Frozen global-average CBraMod (200 dimensions/person) did not improve direct individual ratings (pooled individual test MAE ≈ **1.1143**).
- Riemannian + observed synchronization performance was the stronger exploratory individual predictor (MAE ≈ **1.0829**).
- The diagnostic pre-pooling analysis of 24 sampled windows suggested strong channel-dependent and channel–patch activation variation. That does **not** demonstrate target-related signal.

This experiment tests **one fixed alternative to global averaging**. It does not attempt new pretrained weights, finetuning, or an architecture sweep. We keep the original models and original extraction artifacts unchanged.

## What changes

Same externally pretrained CBraMod encoder (`strict=True`, `proj_out = Identity`, `eval`, `requires_grad_(False)`). For each QC-approved, nonoverlapping EEG window from A and B independently:

1. Start with the original `aligned_windows.npz` `[windows, 2, 27, 1000]`, EEG in volts at 250 Hz.
2. Resample to 200 Hz and divide by 100 µV **using the original `cbramod_frozen_v01.prep_batch()` function**.
3. Pass through frozen CBraMod: `[person-window, 27 sensors, 4 temporal patches, 200 latent dimensions]`.
4. Replace global mean across channels with **four fixed, disjoint, anatomically labeled ROIs**, averaging channels **within** the ROI and the four temporal patches. Each window gets `[person, 4, 200]`.
5. Average within trial across the **same selected nonoverlapping windows** as the old model. Flatten to `[trial, person, 800]`.
6. Shared individual Ridge consumes one row per person: `ROI_A -> rating_A`, `ROI_B -> rating_B`. Same-trial condition and observed synchronization behavior are included using the previous individual model code.

All four groups were chosen before outcome inspection and must cover **exactly** the 27 expected study scalp channels, no overlaps and no fallback to guessed electrodes:

| ROI | Electrodes | n |
|---|---|---:|
| `frontal` | Fp1, Fp2, F7, F3, Fz, F4, F8 | 7 |
| `frontocentral` | FC5, FC1, FC2, FC6, C3, Cz, C4 | 7 |
| `centrotemporal` | T7, T8, CP5, CP1, CP2, CP6 | 6 |
| `posterior` | P7, P3, Pz, P4, P8, O1, O2 | 7 |

The names are broad *sensor groupings*, not cortical source localization and not ROIs independently verified to map a joint-agency neural network. Within-ROI and within-patch patterns are still discarded. Higher dimensionality can increase overfitting.

### Key correctness check — old global embedding reconstruction

A **channel-count-weighted average** of the four ROI features must reproduce the old Global Average Pooling vector for **every person and trial** (allowing `max abs difference <= 0.003` to accommodate floating-point/device computation). If this check fails, extraction stops and does not publish a completed cache. The original cached outputs must also match the current EEG source signature, channel names, trial IDs, nonoverlap window counts, and SHA256 of the pretrained checkpoint.

## Dependencies already in your NeuroSync repo

- `modeling/cbramod_frozen_v01.py` (unchanged), including the original 30-dyad global embeddings in `outputs/modeling/cbramod_frozen_v01/sub-XX`.
- `modeling/cbramod_individual_v02.py`, `modeling/individual_riemannian_v01.py` and earlier modeling dependencies (unchanged).
- `external/CBraMod` with the pretrained checkpoint (unchanged).
- `outputs/preprocessing/sub-XX/aligned_windows.npz` and `window_metadata.csv` for each valid pair.
- Original held-out individual files:
  - `outputs/modeling/cbramod_individual_v02/oof_individual_predictions.csv`
  - `outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv`

All 30 acceptable pairs are **1, 3, 4, 6–32**; pairs 2 and 5 excluded. Canonical 1198 trials (pair 8 trial 11, pair 17 trial 31 excluded by existing QC).

## Install

Download `NeuroSync_CBraMod_SpatialROI_v03.zip` and move to `~/Downloads`, then:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_CBraMod_SpatialROI_v03.zip -d .

python -m unittest discover -s modeling/tests -p 'test_cbramod_spatial_v03.py' -v
```

The packaged tests use synthetic data and fake encoders, **not** your 30-dyad real EEG. The real CBraMod pretrained checkpoint and actual MPS extraction are tested only after running the real commands below.

## Real extraction (new ROI features must be extracted once)

**First test one pair**; the original `embeddings.npz` 200-D files alone cannot reconstruct channel-specific ROI values:

```bash
cd ~/NeuroSync
python modeling/cbramod_spatial_v03.py --pair 1 --device mps --batch-size 2
```

Successful output will report pair 01 trial count, window count and **weighted-global max absolute reconstruction error**. If it reports a montage mismatch, inspect actual labels and STOP rather than silently assigning channels to the wrong anatomical ROI.

Next extract all 30 approved pairs. Pair 01 will be **skipped after verified cache check**:

```bash
python modeling/cbramod_spatial_v03.py --all --device mps --batch-size 2
```

The program writes **only** new ROI files in `outputs/modeling/cbramod_spatial_v03/sub-XX/`, plus completion metadata. It does not change EEG, old global embeddings, targets or prior model outputs. If MPS fails, use `--device cpu` (original global reconstruction is still checked). `--force` deliberately recomputes ROI files, not original caches; do not use it unless correcting extraction problems.

## Held-out group evaluation

```bash
python modeling/cbramod_spatial_v03.py --smoke
python modeling/cbramod_spatial_v03.py --evaluate
```

The first command runs **one outer Fold only** for engineering QA. The second performs **5 outer GroupKFold / 4 inner GroupKFold**, grouped strictly by dyad. With 30 independent pairs, 1198 trials, and two correlated individual targets/trial, fitting, train-dependent scaling, and hyperparameter selection occur exclusively on inner/outer training pairs. Gamma includes zero to allow the model to fall back to baseline. The ROI is fixed outside model selection, as a single new representation candidate.

Note: The encoder is frozen and externally pretrained; extracting *unlabeled* features from all subjects before CV is allowed for the **frozen pretrained** pipeline, but do **not** fit PCA/normalization/adaptation on all subjects outside CV.

## Output

`outputs/modeling/cbramod_spatial_v03/`:

- `sub-XX/roi_embeddings.npz` and `complete.json`: new, per-person, 800-D features; strict provenance and global-reconstruction diagnostics.
- `roi_quality_audit.csv`: actual window coverage and reconstruction errors across 30 pairs.
- `summary.csv`: pooled individual, person A/B, mean and *signed A−B difference* results.
- `paired_model_comparisons.csv`: dyad-bootstrap contrasts (negative is favorable for the first model), 95% **exploratory** confidence intervals.
- `oof_individual_predictions.csv`: new held-out A/B predictions + previous global-CBraMod and Riemannian OOF predictions (never used in training).
- `chosen_parameters.csv`: exact train-selected per-fold Ridge/gamma parameters.
- `run_info.json`: methodological information.

Primary comparison: `behavior_spatial_roi` against `condition_behavior` at `target=pooled`. Reference comparisons: `behavior_spatial_roi` vs `prior_cbramod_global` (previous frozen global mean) and vs `prior_riemannian` (best prior individual EEG). Always inspect `target=difference_A_minus_B`: compare difference MAE to the **zero-difference MAE ≈1.1686**, and observe whether predictions vary or remain near-zero.

## Interpretation limitations

- This reuses the same 30 dyads after extensive prior model experimentation. The new test metrics are **exploratory**: nested CV guards each fit but does not repair adaptive reuse of the test pairs. External/confirmatory data would be needed for strong publication claims.
- Pair-bootstrap uncertainty accounts for dyad clustering but **not** model-selection multiplicity.
- The same-trial behavioral feature is measured **after task performance**; not a pre-trial forecast.
- More pre-pooling variance is not evidence of label-related information; an improvement cannot demonstrate a causal or interpersonal mechanism.
- ROI features could be worse due to more features and only 30 independent dyads.

## Files installed

- `modeling/cbramod_spatial_v03.py`
- `modeling/tests/test_cbramod_spatial_v03.py`
- `README_CBRAMOD_SPATIAL_v03.md`
