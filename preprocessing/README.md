# NeuroSync — Joint Agency EEG Preprocessing

A complete, configurable **first-pass EEG preprocessing pipeline** for OpenNeuro [ds007471](https://openneuro.org/datasets/ds007471): 32 dyads, continuous 64-channel BrainVision hyperscanning EEG, 40 formal trials per pair, 1–7 subjective joint-agency ratings for each person.

> IMPORTANT: This pipeline has been tested with unit tests and synthetic EEG windows. We have **not** run it on your local `~/NeuroSync/dataset` because those gigabytes are only on your Mac. Always check the `inspect` report and the first pair's QC before running all pairs.

## Install on Mac (Terminal)

Unzip `NeuroSync_Preprocessing.zip` into `~/NeuroSync` so that your structure looks like:

```
~/NeuroSync/
├── dataset/
│   ├── sub-01/eeg/sub-01_task-jointaction_eeg.vhdr
│   ├── sub-01/beh/sub-01_task-jointaction_beh.tsv
│   ├── ... sub-02 through sub-32 ...
├── outputs/
└── preprocessing/
    ├── run.py
    ├── config.yaml
    ├── requirements.txt
    ├── neurosync_preproc/
    └── tests/
```

**With Conda (recommended, avoids altering your `(base)` environment):**

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Preprocessing.zip -d .
conda create -n neurosync python=3.11 -y
conda activate neurosync
python -m pip install --upgrade pip
python -m pip install -r preprocessing/requirements.txt
```

If `conda` is unavailable, create a Python 3.11 virtual environment instead:

```bash
cd ~/NeuroSync
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r preprocessing/requirements.txt
```

On Apple silicon, allow sufficient RAM/free disk; processes execute **one pair at a time**. Running ICA on all 64 participants takes substantial CPU time.

## Run in the right order

**1. Unit tests (no dataset needed):**

```bash
cd ~/NeuroSync
python -m unittest discover -s preprocessing/tests -v
```

**2. Inspect first pair without loading raw EEG into RAM:**

```bash
python preprocessing/run.py inspect --pair 1
```

**3. Inspect all 32 pairs, including event/trial alignment:**

```bash
python preprocessing/run.py inspect --all
```

Check `outputs/preprocessing/inspect_summary.csv` and `outputs/preprocessing/inspection/sub-01.json` for actual channel names and event timing (one pair may fail). Inspect any `inspect_errors.json`; do not ignore failures.

**4. Clean first pair; includes ICA + ICLabel, not just filtering:**

```bash
python preprocessing/run.py preprocess --pair 1
```

**5. Review results under `outputs/preprocessing/sub-01/`, especially:** `A_channel_QC.csv`, `B_channel_QC.csv`, `A_ICA_components.csv`, `B_ICA_components.csv`, `A_ICA_review.png`, `B_ICA_review.png`, `trial_metadata.csv`, `window_metadata.csv`, `complete.json`. Make sure the inferred trial count is sensible; do not trust ICA classifications without human review. If clean, process all pairs:

```bash
python preprocessing/run.py preprocess --all
```

For a rerun after changing `config.yaml`, use `--force`:

```bash
python preprocessing/run.py preprocess --pair 1 --force
```

For troubleshooting *only*, this skips ICA and should not be used for final graph features:

```bash
python preprocessing/run.py preprocess --pair 1 --skip-ica --force
```

## Actual processing order and rationale

1. Read 64 EEG channels *from the same synchronized BrainVision recording*. Channels 1–32 are person A (left), channels 33–64 person B (right). **Never exchange or arbitrarily reorder person channels**.
2. Read behavioral TSV and event TSV. Use **S1** (formal test start) to exclude practice S105 triggers. Require exactly 40 S105 test trials or fail; do not silently shift EEG-to-rating alignment. Each trial's 2 labels are matched by `TrialNumber`.
3. Read EEG for each person **independently**; preserve the original shared time axis. Apply an approximate standard-1020 EEG sensor montage based on channel names; channel-name coverage is verified. The original `.elp` coordinates are NOT currently used (they should be inspected and compared if precise electrode geometry is needed). The default requires **100%** 10–20 name coverage so wrong or invented sensor positions cannot silently affect ICA/interpolation; if it fails, send the channel-name list so the montage can be adapted.
4. Apply a **60 Hz notch** (dataset reports a 60 Hz line), then downsample from 1000 to 250 Hz with anti-alias filtering.
5. Detect flat and excessively high-amplitude-variance EEG channels with automatically saved QC; refuse overly many bad channels. A manual visual inspection is still needed.
6. Set **average EEG reference separately within each person**, excluding its marked bad channels. **Do not reference across the 64 mixed-person channels.**
7. For ICA, create a separate **1–95 Hz** copy and fit extended-infomax ICA for each person independently. Apply ICLabel to each person and automatically reject components classified with artifact label and confidence at least 0.80. Save *all* classifications and component model. **ICA needs review** (especially muscle and eye classification) and may miss artifacts.
8. Create a separate final **0.5–45 Hz** filtered copy and apply that person's fitted ICA cleanup. Spatially interpolate marked bad channels only after ICA; re-reference within that person after interpolation.
9. Build task windows from **the fifth S128 metronome marker** to the **earlier of S2/S3** (first participant finishing). 4-s, 2-s stride windows are generated from a **shared clock** for both people. This marker choice approximates the simultaneous playing period; it is not guaranteed to remove all auditory-evoked confounds. If markers are missing, the trial is flagged and produces no windows. Never silently substitute a later rating event S106 as the performance boundary.
10. Reject a paired window **for both people** if either participant has a non-finite EEG sample, any amplitude >120 µV, or any channel PTP >200 µV. The same kept windows are saved as `[n_windows, 2, 32, n_samples]` and pair-trial metadata. Data are **volts** (MNE convention), not µV.

### Outputs per pair

```
outputs/preprocessing/sub-01/
├── A_clean_raw.fif                  # 250Hz, 32ch, if save_clean_raw=true
├── B_clean_raw.fif
├── A-ica.fif                        # ICA model with chosen excludes
├── B-ica.fif
├── A_channel_QC.csv
├── B_channel_QC.csv
├── A_ICA_components.csv
├── B_ICA_components.csv
├── A_ICA_review.png
├── B_ICA_review.png
├── A_PSD_clean.png
├── B_PSD_clean.png
├── A_QC.json
├── B_QC.json
├── trial_metadata_before_QC.csv
├── trial_metadata.csv
├── window_metadata.csv
├── aligned_windows.npz
└── complete.json
```

**For graph construction later**, `aligned_windows.npz` contains `eeg` with shape `[N, 2, 32, 1000]` by default. Axis 1 index 0 is A, 1 is B. Use `window_metadata.csv` rows with `kept=True`, order by `data_index`, and aggregate **only within the correct trial**. 4-s windows give approximately 4 cycles at 1 Hz; delta-band connectivity estimates may remain noisy. We will evaluate PLV/wPLI/surrogate controls *after* verifying quality, not bake one metric into this preprocessing stage.

### Scientific and practical caveats

- **No raw data are modified.** Outputs are written only under `outputs/preprocessing/`.
- **ICA source components and rejected channels need manual review.** An automatic threshold does not guarantee clean EEG. If electrode labels differ from standard 10-20, the pipeline stops rather than guessing channel positions.
- **Shared auditory stimuli can inflate interbrain synchrony.** Surrogate / time-shifted comparisons should be included in downstream graph analysis.
- **Never split windows of a pair between train and test.** Use group-aware splitting (pair ID) to avoid data leakage. Also avoid using synchronization performance columns as input when predicting subjective ratings unless explicitly modeling those confounds.
- All parameters are in `config.yaml`; provenance is written to `complete.json`. `--force` is required after changing settings.
- A failed pair does not create `complete.json`. `--all` continues to other pairs and writes `preprocess_errors.json`.
- The event TSV might contain anomalous/missing markers. The script flags missing S2/S3; if there are not exactly 40 formal S105 start events, **it intentionally stops rather than guessing**.
- This is **not** a validated reproduction of the referenced triadic paper's preprocessing: different dataset, EEG reference, experiment, and label/task structure. The pipeline is a configurable new baseline for dyadic Joint Agency.

### Further references

- Dataset: https://github.com/OpenNeuroDatasets/ds007471/blob/main/README.md
- MNE EEG processing: https://mne.tools/stable/documentation/cookbook
- MNE-ICALabel: https://mne.tools/mne-icalabel/stable/
