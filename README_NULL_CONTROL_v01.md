# NeuroSync — trial-shuffle surrogate control v0.1

**Purpose:** Determine whether observed inter-brain PLV exceeds an exploratory
within-dyad, exact-`ToneSequence`-matched *other-trial* control.

This is **not** a test of causal neural interaction. Trial-shuffling cannot
completely disambiguate coupling from shared musical input, reference artifacts,
movement, and nonstationarity. This is one quality/scientific-control stage,
not a predictive Transformer model.

## Installation

From your project root (`~/NeuroSync`):

```bash
unzip -o ~/Downloads/NeuroSync_PLV_TrialShuffle_Control_v01.zip -d .
python -m unittest discover -s modeling/tests -v
```

No additional Python packages needed if the existing preprocessing/connectivity
pipeline ran successfully (`numpy`, `scipy`, `mne`, `pandas`).

## Run a small pilot: Pair 01, alpha, 10 surrogate draws

```bash
python modeling/phase_shuffle_control.py --pair 1 --bands alpha --permutations 10
```

The nominal permutation p-value cannot be below `1 / (10 + 1)`; use this only
to check code and signal magnitude. If successful, extend to 30 pairs:

```bash
python modeling/phase_shuffle_control.py --all --bands theta alpha beta --permutations 20
```

The all-pair run is more CPU-intensive than the previous Ridge scripts because
it re-computes interbrain phase comparisons using saved continuous EEG data.
Increase permutations (e.g. `--permutations 199`) for any inferential report
but only after confirming scientific eligibility and feasibility. Keep the seed
fixed for reproducibility.

## Algorithm

1. Read 30 already-cleaned pairs (excluded 02: pending QC; 05: missing EEG).
2. Use original 4s retained EEG windows, their `trial`, `ToneSequence`, and
   `candidate_window` ordinal (2-s stride). Read actual window PLV graphs.
3. For each original trial choose a *different* trial from the *same* dyad
   and *same ToneSequence*. For all A windows within that trial, replace the
   B segment with the nearest matching ordinal retained B window from the
   donor trial; a donor trial is chosen **once per original trial per draw**, not
   independently for every overlapping window.
4. Recompute only the 27×27 *interbrain* PLV block from continuous-band-filtered
   EEG Hilbert phases. Observed A/B same-trial PLV is loaded from the original
   `window_plv.npz` for direct comparison using identical band settings.
5. Average first within trial and then within pair so pairs with many windows
   don't dominate the statistic.

## Saved outputs

`outputs/connectivity/null_controls/within_dyad_same_tone/`

* `sub-01_summary.csv`, `sub-01_by_pair.csv`, `sub-01_permutation_draws.csv` for a pair pilot
* `all_summary.csv`, `all_by_pair.csv`, `all_permutation_draws.csv` for all pairs
* `<label>_run_info.json` with exact settings and scientific cautions

**Interpretation:** `actual_minus_null > 0` means true simultaneous A/B EEG has
larger interbrain PLV than the matched other-trial B control (for this fixed
analysis). It does **not** mean PLV predicts ratings, nor prove interpersonal
neural coupling. With multiple frequency bands, handle multiplicity and focus
on effect sizes across independent pairs, not just p-values from repeated
within-pair surrogates.

Important limitation: missing/rejected donor windows necessitate a nearest
retained ordinal match, potentially changing stimulus timing. Inspect how
frequent these mismatches are before definitive inference. Do not conflate
this with the more demanding **cross-pair, tone-matched pseudo-dyad** control.

This code only *reads* `outputs/preprocessing/`, `outputs/connectivity/sub-XX/`
and `connectivity/config.json` and writes separate QC control outputs.
