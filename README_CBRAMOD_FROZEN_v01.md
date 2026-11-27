# NeuroSync — Frozen CBraMod Transfer Learning (v1.0)

## Purpose
First transfer-learning benchmark for NeuroSync. No CBraMod fine-tuning or fresh EEG preprocessing. Use the verified **pretrained** `external/CBraMod/pretrained_weights/pretrained_weights.pth` checkpoint to extract a fixed 200-dimensional representation per person and trial; then assess prediction of dyad mean ratings, individual A/B ratings, and signed disagreement A−B in strictly **pair-held-out nested group CV**.

This package adds `modeling/cbramod_frozen_v01.py` and `modeling/tests/test_cbramod_frozen_v01.py` only; it **does not** ship pretrained weights, clone CBraMod, modify preprocessed EEG, or overwrite previous NeuroSync outputs.

### Prerequisites

- The user has already cloned official CBraMod at `~/NeuroSync/external/CBraMod` and successfully loaded the checkpoint with `strict=True` on 27-channel 4×200 dummy input.
- Python environment with `torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`, and previous NeuroSync scripts (`behavior_erp_v01.py`, `behavior_riemannian_v01.py`). No installation of `external/CBraMod/requirements.txt` should be needed after the successful checkpoint smoke test.
- Source files for all pairs `outputs/preprocessing/sub-XX/aligned_windows.npz`, `window_metadata.csv`, and `outputs/connectivity/sub-XX/trial_targets.csv`.
- For full evaluation: `outputs/connectivity/trial_targets_all.csv`, `outputs/modeling/behavior_erp_v01/sub-XX/features.csv` for the same QC cohort, `outputs/modeling/behavior_erp_v01/oof_predictions.csv`, and optionally `outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv` for a frozen benchmark.

## Install and test

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_CBraMod_Frozen_v01.zip -d .
python -m unittest discover -s modeling/tests -p 'test_cbramod_frozen_v01.py' -v
```

These 11 tests use **synthetic** examples and a fake encoder for the extraction test; only an actual `--probe` and `--pair` on the Mac verify compatibility with the real pretrained CBraMod and source EEG.

## Execute in order

**1. Probe real pretrained model on Apple GPU** (does not read actual EEG):

```bash
python modeling/cbramod_frozen_v01.py --probe --device mps --batch-size 2
```

If there is an unsupported FFT/attention operation on MPS, use `--device cpu` instead. An available MPS backend does not guarantee that CBraMod operations run on MPS.

**2. First real pair:**

```bash
python modeling/cbramod_frozen_v01.py --pair 1 --device mps --batch-size 2
```

Validate `outputs/modeling/cbramod_frozen_v01/sub-01/complete.json` and `embeddings.npz`. If memory pressure occurs, use `--batch-size 1`. If MPS operation fails, use `--device cpu`. No need to install other packages or train CBraMod.

**3. Extract all QC-approved 30 pairs, checkpoint-cached per pair:**

```bash
python modeling/cbramod_frozen_v01.py --all --device mps --batch-size 2
```

If interrupted, repeat command: successful pairs with unchanged input, code, and checkpoint are skipped automatically. To invalidate a cache intentionally use `--force` (forces all selected pairs).

**4. Model smoke test and full grouped evaluation** (both require all pair embeddings):

```bash
python modeling/cbramod_frozen_v01.py --smoke
python modeling/cbramod_frozen_v01.py --evaluate
```

The resulting nested CV uses **5 outer GroupKFold / 4 inner GroupKFold**, holding out entire dyads (both people and all trials). `--smoke` only evaluates one outer fold and is NOT a reportable full result. Even the full GroupKFold result is exploratory because the same 30 dyads were examined for earlier researcher-driven model selection.

## Scientific processing details

- The canonical cohort is 30 dyads × ~40 trials = **1198 QC-approved dyad trials**. Pair 02 was excluded due to QC; Pair 05 is missing; pair-trial 08/11 and 17/31 are excluded through canonical trial targets, **not silently reintroduced**.
- Each `aligned_windows.npz` is expected to have shape `[n_windows, 2, 27, 1000]` at 250Hz, in **volts**. A/B channels and shared timestamps are preserved. `window_metadata.csv` is strictly joined by `data_index`, checks `kept`, and selects greedy non-overlapping 4s windows per trial, matching the Riemannian pipeline logic. No new artifact rejection is silently applied.
- The actual CBraMod checkpoint was trained at **200Hz** on 1s 200-point patches using amplitude normalization relative to **100 μV**. Accordingly each accepted 4s window is polyphase-resampled from 250 to 200 Hz (1000→800 points), then divided by 100μV (0.0001 volts). The frozen encoder gets `[batch,27,4,200]` for **each person separately**. Features from the frozen encoder (projection head replaced with Identity) are mean pooled over channels/patches, then mean pooled over selected non-overlap windows, giving `[trials,200]` for A and for B.
- The 100μV pretraining threshold is **diagnostic**, not a second QC filter: input data were already independently QC accepted at NeuroSync's thresholds. Number of windows exceeding it is reported for investigation; no trial loss or clipping occurs.
- CBraMod was pretrained on clinical EEG (different task, montage, and filter band from the NeuroSync music-dyad recordings). Results are sensitive to this domain shift. Mean-pooling is a minimal frozen representation, not a proven optimal encoder layer or pooling strategy.
- Unsupervised embedding extraction can process every pair without training to the ratings. There are **no train-data-derived scaling statistics** in extraction. Within every outer/inner CV split, `StandardScaler`, Ridge, condition means, and behavioral fit are trained using training dyads only.
- `mean EEG` feature is `(z_A + z_B)/2`, permutation invariant. `difference EEG` feature is `(z_A - z_B)`, antisymmetric. The signed difference regression has **no intercept and no mean-centering**, so swapping A/B flips the predicted disagreement. `gamma=0` is allowed and preferred on ties. Per-person rating predictions are formed from mean ± half the disagreement, clipped to [1,7].
- Behavior is `MeanSynchronizationPerformance` observed **during the same trial**. It is *post-performance* prediction, not forecasting before the task. Its baseline is reproduced exactly by importing the previous NeuroSync training code. A full run **fails** if canonical pair/trial/outer fold or behavior mean OOF predictions disagree with frozen prior `outputs/modeling/behavior_erp_v01/oof_predictions.csv`.
- Previous `behavior_self` individual Ridge OOF predictions from `individual_riemannian_v01` are **joined read-only** for comparison if present. No old model is retrained or tuned.

## Expected files

Per pair: `outputs/modeling/cbramod_frozen_v01/sub-XX/embeddings.npz`, `complete.json` (provenance, checkpoint hash, channel names, window counts).

After evaluation: `outputs/modeling/cbramod_frozen_v01/`

- `summary.csv`: MAE, RMSE, R² and ±1 tolerance for A, B, pooled individuals, mean, signed difference.
- `paired_model_comparisons.csv`: pair-resampled MAE contrasts, especially **mean EEG beyond Behavior** and **signed difference EEG beyond 0**.
- `chosen_parameters.csv`: train-only behavior, mean-head and difference-head Ridge alpha/gamma each outer fold.
- `oof_predictions.csv`: all held-out trial predictions (person, mean, difference), historical individual baseline if available.
- `run_info.json`: analysis provenance and limitations.

**Primary question:** Does frozen transfer learning improve mean-rating prediction beyond the strong Behavior-only baseline (historical MAE≈0.9115) or person-level prediction beyond `behavior_self` (historical pooled MAE≈1.0829)? **Critical disagreement question:** Does it beat `difference=0` (historical MAE≈1.1686) on unseen pairs?

Different representations / architectures have already been examined repeatedly on the same dyads. Positive point estimates alone would not be definitive evidence of an effect. For a Q1 paper, independent replication, preregistered analysis, or transparently exploratory framing is essential.
