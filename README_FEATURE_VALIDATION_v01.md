# NeuroSync — Feature Validation v0.1

Read-only evaluation of **exactly the 30 included EEG dyads** (all pairs except 02, QC flagged, and 05, missing raw EEG). The MATLAB/BrainVision inputs, cleaned FIF files, previously extracted connectivity matrices, targets, and trained Transformer outputs remain untouched. New results are written exclusively beneath `outputs/modeling/feature_validation_v01/`.

## What the four analyses do

1. **Trial-phase PLV, not the mean of window PLVs** (`modeling/trial_phase_plv_v01.py`). Original `trial_connectivity.npz` has a mean of the PLV magnitudes of overlapping 4-s windows. This script instead selects **nonoverlapping** accepted windows for each trial, pools their complex phase differences, then takes the magnitude once. Returns intra-A, intra-B, inter-AB for each of five bands. No missing windows are fabricated. This explicitly tests the effect of collapsing time too early.
2. **Power spectral density vs PLV** (`modeling/feature_validation_v01.py`). Welch PSD from the same cleaned 4-s windows as PLV, log absolute bandpower and log relative bandpower from 1–40 Hz, scalp-regional features from A/B, equal window weighting within trial. Also extracts within-trial PLV SD and late-minus-early (these dynamic features are NaN for single-window trials, and are imputed using training data only). Nested five outer / four inner `GroupKFold` by pair fits *condition-specific train means* first, and only then tests residual Ridge models using five-band inter PLV, 15 intra/inter summaries, PSD, temporal PLV, pooled trial PLV, and feature combinations. All comparisons use identical retained trials and outer pair splits.
3. **Retrospective within-pair × condition correlations**, same feature script. For each pair and condition, correlates selected EEG features and agency ratings. **DESCRIPTIVE ONLY**: these correlations use test labels to describe existing recordings, not to train a predictor, tune a model, or claim out-of-pair generalization.
4. **True cross-pair pseudo-dyads** (`modeling/pseudo_dyad_v01.py`). Anchor person A from pair P; B comes from **another** pair Q, matched on original `ToneSequence`, ordinal of trial (1–5) within its five-performance block, and nearest retained 4-s `candidate_window` ordinal. Donor selection occurs at the *trial* level, not independently per window. PLV is recomputed from continuously filtered clean FIF phase signals, using the same filter and decimation as original PLV, checking recomputed true PLV against the saved graph. Statistic averages windows per trial, trials per pair, and then pairs with equal pair weights. Dyad-clustered bootstrap intervals reflect variation between real dyads (exploratory). The cross-session donor B is not time-locked to the same physical audio performance; it does **not** completely remove common-stimulus confounds.

## Install & run on your Mac

From the NeuroSync project directory:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Feature_Validation_v01.zip -d .
python -m pip install numpy pandas scipy scikit-learn mne
python -m unittest discover -s modeling/tests -p 'test_*v01.py' -v
```

The new scripts depend on the `connectivity/neurosync_connectivity` modules already installed from NeuroSync Connectivity v0.1. Do not remove that folder.

**A. Check phase pooling on Pair 01** (creates per-pair output only):

```bash
python modeling/trial_phase_plv_v01.py --pair 1
```

**B. Pool trial phases for all 30 pairs** (needed before model comparison):

```bash
python modeling/trial_phase_plv_v01.py --all
```

Outputs: `outputs/modeling/feature_validation_v01/sub-XX/trial_phase_plv_features.csv` and `trial_phase_plv_features_all.csv`. Existing per-pair outputs are skipped only if a source-file signature still matches. Use `--force` to recalculate.

**C. Compare PSD, PLV, time variation and phase-pooled trial PLV**:

```bash
python modeling/feature_validation_v01.py
```

Outputs:

- `summary.csv` — baseline and **condition + EEG** OOF MAE, R², between-pair bootstrap uncertainty relative to condition baseline. Focus here first.
- `oof_predictions.csv` — one row per original joint trial, predictions grouped by pair. Do not train subsequent models on these OOF predictions as if they were new EEG features.
- `selected_alphas.csv` — nested grouped CV alpha selection records.
- `trial_psd_features.csv` — new EEG-only PSD trial features.
- `trial_dynamic_plv_features.csv` — within-trial time-variability features with `n_windows_qc` (this count is **not** a training input).
- `within_pair_condition_correlations_DESCRIPTIVE.csv` — pair/condition observational correlations only.
- `run_info.json`, `feature_sources_signature.json` — provenance.

Recompute PSD and dynamic features after source changes using `--rebuild-features`; otherwise signatures prevent accidental stale cache reuse.

**D. Test a *cross-pair* pseudo-dyad control first on Pair 01**:

```bash
python modeling/pseudo_dyad_v01.py --pair 1 --bands alpha --permutations 5
```

This still loads phase data for the other 29 donor pairs. It therefore needs their cleaned FIF and connectivity outputs, and uses scratch disk space. For all dyads:

```bash
python modeling/pseudo_dyad_v01.py --all --bands theta alpha beta --permutations 20
```

This exploratory default is computationally intensive. It constructs up to ~0.5 GB of temporary donor-B phase arrays *per band*, then removes the scratch directory automatically. The user's dataset is never modified. To improve surrogate stability, run more draws if resources allow, e.g. `--permutations 100`; these draws are **not** independently sampled human dyads. **Do not interpret permutation-tail values as population p-values.** Only the number of real pairs (30) supports the between-dyad uncertainty assessment.

Outputs beneath `outputs/modeling/feature_validation_v01/pseudo_dyads/`:

- `all_summary.csv` — actual PLV, cross-pair surrogate mean, their paired difference, dyad-clustered bootstrap 95% interval, number of dyads with actual > surrogate.
- `all_by_pair.csv` — each dyad's actual vs surrogate.
- `all_surrogate_draws.csv` — distribution by draw and dyad.
- `all_methods.json` — exact matching rule, warnings and random seed.

## Statistical cautions

- **No leakage**: split by pair for both outer and inner CV. All model scaling, missing-feature imputation, alpha selection, and condition baselines are fitted using only train pairs. Trial/window identifiers, conditions, and behavior ratings are not EEG model features. The **condition** is a known external baseline, estimated from train labels only.
- This is **exploratory**. Many models have already been compared on the same 30 independent pairs; bootstrap 95% bands are uncertainty summaries, not confirmatory p-values. Improvements are not guaranteed and should not be assumed.
- 4-second windows may have limited frequency resolution, especially for delta. PSD is on an already filtered EEG signal; amplitude/relative power is not source-localized and can be affected by residual artifacts, interpolation and sensor reference.
- Overlapping windows are *not independent*. The pooled-phase estimator deliberately selects nonoverlapping windows. Its resulting magnitudes can differ substantively from average-window PLV; they are not directly interchangeable.
- The pseudo-dyad controls **stimulus identity codes**, not exact realized auditory waveform/behavioral timing; pseudo-pairs can themselves show synchrony. Compare this with your earlier **within-dyad same-tone trial-shuffle** output; they are different null constructions.
- Pair 02 was excluded for QC reasons, not because its labels were low/high. Pair 05 lacks EEG. Reintroducing Pair 02 requires separately documented QC and sensitivity analysis.
- No model should be pronounced successful just because a single outer fold improves. Compare all pairs with the condition-only baseline (previous MAE around 1.0489 on 1198 trials) and use identical held-out splits.

## External method references

- Burgess A.P. (2013), *On the interpretation of synchronization in EEG hyperscanning studies: a cautionary note*. https://pmc.ncbi.nlm.nih.gov/articles/PMC3870947/
- *A practical guide to EEG hyperscanning in joint action research: from motivation to implementation*. https://pmc.ncbi.nlm.nih.gov/articles/PMC11086947/
- MNE documentation, Welch PSD: https://mne.tools/stable/generated/mne.time_frequency.psd_array_welch.html

Version `0.1.0` of these NEW scripts was tested with **nine synthetic unit/integration tests**. They have not been run against the EEG recordings on your Mac, so inspect outputs for real-dataset validity before making scientific claims.
