NeuroSync / ds007471 — Montage + channel typing hotfix v0.3
============================================================

WHY THIS FIX IS NEEDED
----------------------
Earlier preprocessing treated all 32 recorded signals per participant as
scalp EEG. BrainVision uses names such as A_F7_R and A_HEOG_l_R. The standard
MNE montage contains F7, not A_F7_R. As a result, 0% montage coverage was
reported even though the scalp electrode labels exist.

The first-person names in Pair 01 consist of:
- 27 scalp EEG electrodes (F7, F3, Fz, ... CPz)
- 4 eye-recording electrodes (VEOG_a, VEOG_b, HEOG_l, HEOG_r)
- 1 reference signal (ref_lm)

This patch:
1. Normalizes A_F7_R / B_F7_R to the canonical scalp site F7.
2. Separates and retains EOG as `eog`, ref_lm as `misc`.
3. Requires 100% montage coverage for EEG scalp channels only (27/27).
4. Fixes scalp EEG bad-channel QC to use the correct channel indices.
5. Keeps the 32 recorded signals per person in the clean Raw FIF, but exports
   ONLY 27 scalp EEG channels per person to the PLV-ready NPZ.
6. Checks that A/B scalp-channel lists match before writing common windows.
7. Updates the version, config and regression tests.

The previous event alignment (v0.2) is NOT overwritten.
No original dataset files are edited.

INSTALL ON MAC
--------------
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Montage_Fix_v03.zip -d .
python -m unittest discover -s preprocessing/tests -v

RUN ONE PAIR FIRST
------------------
python preprocessing/run.py preprocess --pair 1 --force

EXPECTED OUTPUTS
----------------
outputs/preprocessing/sub-01/A_QC.json
outputs/preprocessing/sub-01/B_QC.json
outputs/preprocessing/sub-01/A_channel_QC.csv
outputs/preprocessing/sub-01/B_channel_QC.csv
outputs/preprocessing/sub-01/aligned_windows.npz
outputs/preprocessing/sub-01/window_metadata.csv
outputs/preprocessing/sub-01/trial_metadata.csv
outputs/preprocessing/sub-01/complete.json

The EEG in aligned_windows.npz has dimensions:
  [N_clean_windows, 2_participants, 27_scalp_eeg_channels, 1000_samples]
for default 4s * 250Hz windows. The exact N depends on QC and trial duration.

In A_QC.json / B_QC.json, expect:
 n_channels=32
 n_scalp_eeg_channels=27
 n_eog_channels=4
 n_reference_misc_channels=1
 montage_coverage=1.0

IMPORTANT SCIENTIFIC NOTES
--------------------------
- The standard_1020 MNE montage approximates positions. The dataset includes
  derivatives/32chanElectrodePositions.elp; use it in a later precision-QC
  iteration to validate exact sensor locations for interpolation.
- Automatic bad-channel detection / ICLabel are NOT a substitute for manual
  expert QC of ICA components and raw EEG.
- Do not use the `--skip-ica` output for final connectivity analysis.
- Do not mistake 32 *recorded signals* for 32 scalp EEG electrodes.
- The raw recording and all common EEG event times remain unchanged.
- This release has passed synthetic/regression tests, but has NOT been run on
  the real EEG dataset on your Mac. If any new error occurs, send the full log.
