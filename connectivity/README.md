# NeuroSync — Multilayer Functional Connectivity (v0.1)

This package implements the **first graph-construction + feature-extraction stage**, after your working `preprocessing/` pipeline. It does not retrain ICA or modify raw EEG or existing cleaned data.

**Target project layout**

```
~/NeuroSync/
├── dataset/
├── preprocessing/      # Your existing v0.5 fixes; keep unchanged
├── connectivity/       # Installed from this ZIP
│   ├── run.py
│   ├── plot_graph.py
│   ├── check_outputs.py
│   ├── config.json
│   ├── requirements.txt
│   ├── neurosync_connectivity/
│   └── tests/
└── outputs/
    ├── preprocessing/  # Your existing 31 pairs
    └── connectivity/   # New features and graph matrices
```

## 1. Install and test on macOS

Download the ZIP into `~/Downloads` and run:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Connectivity_v01.zip -d .
# Use the same Python/Conda environment which successfully ran preprocessing:
python -m pip install -r connectivity/requirements.txt
python -m unittest discover -s connectivity/tests -v
```

All tests are based on synthetic EEG. They do NOT certify that human EEG was cleaned perfectly.

## 2. Run first pair

```bash
python connectivity/run.py --pair 1
python connectivity/check_outputs.py --pair 1
python connectivity/plot_graph.py --pair 1 --trial 1 --band alpha --metric plv
```

Plot: `outputs/connectivity/sub-01/trial_01_alpha_plv_matrix.png`.

You can also plot other bands (`delta`, `theta`, `alpha`, `beta`, `low_gamma`) and `wpli` when available:

```bash
python connectivity/plot_graph.py --pair 1 --trial 1 --band theta --metric wpli
```

## 3. All 30 usable EEG pairs

```bash
python connectivity/run.py --all
python connectivity/check_outputs.py
```

**Default exclusions:** Pair 05 is missing EEG; Pair 02 has severe amplitude / QC problems and is excluded provisionally. This processes pairs 01,03,04,06,...,32 (30 pairs). Pairs 08 and 17 each have one missing trial with no usable window; the code does NOT fabricate those graphs.

To deliberately include pair 02 later *after reviewing its raw EEG / QC*:

```bash
python connectivity/run.py --pair 2 --include-pair-02
```

If you change settings in `connectivity/config.json` or regenerate source EEG, rerun only the affected pairs with `--force`:

```bash
python connectivity/run.py --pair 1 --force
```

### Optional faster first run: PLV only

```bash
python connectivity/run.py --pair 1 --no-wpli
```

This writes `NaN` (NOT zero) for unavailable trial-level wPLI. Later rerun with `--force` to add wPLI.

## What exactly is computed?

### PLV (primary baseline)

* Each pair has 27 scalp EEG channels per person = **54 nodes**. Four 27×27 blocks: upper-left Intra-A, lower-right Intra-B, upper-right Inter A→B, lower-left transpose Inter B→A. Matrix symmetric; self-edges zero.
* For each frequency band, filter each person's **entire cleaned continuous recording** (same channel ordering and shared clock) with zero-phase fourth-order Butterworth IIR, then perform a Hilbert transform on the continuous time series. Phase-locking value is estimated **separately within each retained 4-second window**, using mean phase-difference vector magnitude over samples. We downsample the phase by a factor of two for computational efficiency (sampling is still sufficient for the 30–40 Hz band).
* For each Trial, the window PLV matrices are **averaged without using ratings**. More retained windows improve stability; a Trial with zero windows is absent from trial outputs, but its absence is recorded.
* Only 1–40 formal trials, previously aligned by the preprocessing code, are used. `data_index` and ratings are cross-checked against their CSV to avoid accidental misalignment.

### wPLI (exploratory sensitivity analysis, trial-level only)

* Within a trial, pick **non-overlapping** 4-s retained windows so the original 2-s stride does not double-count partially overlapping windows.
* Form complex spectral samples using **four DPSS tapers** per selected window (NW=2.5); estimate classic spectral wPLI and signed, **debiased squared wPLI** at each FFT frequency, then average over each frequency band.
* Requires at least two non-overlapping windows per trial. Otherwise wPLI/wPLI2 are **NaN** and `wpli_available=false`. With only 2 windows/8 tapers, results may be unstable; do not assume wPLI is superior to PLV. Do not interpret negative `wpli2_debiased` as negative brain connectivity: the signed estimator can be negative due to finite sampling.
* Primary model features should start with PLV. Compare wPLI only after checking how many trials meet the minimum requirement and perform sensitivity tests.

### Frequency bands

| Band | Range (Hz) |
|---|---:|
| delta | 1–4 |
| theta | 4–8 |
| alpha | 8–13 |
| beta | 13–30 |
| low_gamma | 30–40 |

**Caution:** Short 4-s windows contain only ~4 cycles at 1 Hz, so delta-band estimates are especially sensitive to phase-estimation details. The cleaned EEG had a 0.5–45 Hz passband; `low_gamma` is capped at 40 Hz rather than treating 45 Hz as well-resolved.

### Features

For each frequency band and every Trial/window:

* intra-A, intra-B, and inter A/B off-diagonal edge statistics (mean, std, 90th percentile);
* inter homologous mean (same scalp site across two people);
* frontal-frontal, frontal-parietal, parietal-frontal and parietal-parietal cross-brain mean connectivity;
* inter minus mean-intra (descriptive difference, not a causal effect);
* per-node mean **intra and inter strength** in NPZ arrays (`node_strengths`: `[N, bands, 54, 2]`).

**Targets are stored separately from all input feature matrices/tables.** Only a future train pipeline should join `trial_targets.csv` to `trial_features.csv` by `(pair,trial)`. Do NOT use `rating_A`, `rating_B`, `rating_absdiff`, or `rating_mean` as model inputs. Treat `condition`/`tone_sequence` as separate experimental covariates, not default EEG features. For any train/test split, **group by pair**, never randomly split windows from the same pair.

## Output file schema (each pair)

```
outputs/connectivity/sub-01/
├── window_plv.npz              # plv [n_windows, 5 bands, 54,54]
│                                # node_strengths [n_windows,5,54,2]
│                                # trial [n_windows] and data_index [n_windows]
├── trial_connectivity.npz      # plv,wpli,wpli2_debiased [n_trials,5,54,54]
│                                # node_strengths [n_trials,5,54,2]
│                                # trial [n_trials], n_windows, n_nonoverlap_windows
├── window_features.csv         # Connectivity only, keyed by pair/trial/data_index
├── trial_features.csv          # Connectivity only, keyed by pair/trial
├── window_targets.csv          # Ratings separate, keyed by pair/trial/data_index
├── trial_targets.csv           # Ratings + behavioral condition, keyed by pair/trial
├── complete.json               # Parameters, counts, missing trials, QC flags
└── trial_01_alpha_plv_matrix.png  # optional plotting command
```

Combined over all processed pairs:

```
outputs/connectivity/
├── trial_features_all.csv
├── window_features_all.csv
├── trial_targets_all.csv
├── window_targets_all.csv
└── summary_by_pair.csv
```

### Example: inspect NumPy array shape on Mac

```bash
python - <<'PY'
import numpy as np
from pathlib import Path
p=Path('outputs/connectivity/sub-01/trial_connectivity.npz')
with np.load(p, allow_pickle=False) as d:
    print('PLV:',d['plv'].shape)
    print('wPLI:',d['wpli'].shape)
    print('Bands:',d['band_names'].tolist())
    print('Trial IDs:',d['trial'].tolist())
PY
```

## Scientific limitations, next steps

1. PLV cannot by itself separate genuine interpersonal neural coupling from **shared musical stimulation**, shared motor responses, and volume-conduction/reference effects. Before neurocognitive claims, plan stimulus-matched trial-shuffling / pseudo-dyad surrogates and compare null connectivity. No causal or directional inference is implemented.
2. Short windows, nonstationary EEG and missing windows can bias graph feature comparison. Report per-trial window counts, compare bands/metrics, and avoid coupling performance claims from descriptive correlation alone.
3. Graph statistics are descriptive weighted sensor-EEG metrics; no arbitrary graph threshold, graph-theory clustering or efficiency is imposed in this first version. Those can be added after deciding what predicts ratings most robustly.
4. For Pair 02, review continuous A_F7, B_F8 and B_F7 before deciding whether to interpolate. Avoid raising rejection thresholds solely to retain that pair. Pair 05 lacks EEG.
5. The next stage is the **two-Transformer ensemble and learned decision/gating model**, predicting the mean subjective joint-agency rating. The shared Transformer predicting each person's score is a separate follow-up stage.

**References:** [MNE-Connectivity spectral estimators](https://mne.tools/mne-connectivity/stable/generated/mne_connectivity.spectral_connectivity_epochs.html); Vinck et al. (2011), *An improved index of phase-synchronization...*, NeuroImage 55:1548–1565, DOI: 10.1016/j.neuroimage.2011.01.055.
