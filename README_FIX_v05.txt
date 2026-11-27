NeuroSync v0.5 -- Strict Pair-02 condition-label correction
===========================================================

Observed in public Joint Agency BIDS data and reported in local inspect:
- Pair 02 behavioral ExperimentalCondition is inverted for all 40 trials
  versus ToneSequence (1-4=musical duet, 5-8=constant pitch) and EEG
  condition triggers (S10=musical duet, S11=constant pitch).
- This fix corrects ONLY when all 40 trials independently validate this
  inversion. It refuses partial/inconsistent mismatches and other pairs.
- Original behavioral ExperimentalCondition is NOT modified on disk.
- Trial metadata after alignment now records:
    condition_original: the raw behavior value
    condition: the EEG+ToneSequence validated value
    condition_corrected: True for corrected pair-02 trials
- Event audit is unchanged and available for manual inspection.
- All 40 ratings and trial timestamps stay unchanged.

Apply in ~/NeuroSync (after downloading this ZIP to ~/Downloads):
    cd ~/NeuroSync
    unzip -o ~/Downloads/NeuroSync_Pair02_Fix_v05.zip -d .
    python -m unittest discover -s preprocessing/tests -v
    python preprocessing/run.py inspect --pair 2
    python preprocessing/run.py inspect --all

For reviewing Picard ICA on pair 01 (v0.4 introduced Picard):
    python preprocessing/run.py preprocess --pair 1 --force
    python - <<'PY'
    import json
    from pathlib import Path
    for person in ('A', 'B'):
        j=json.loads((Path('outputs/preprocessing/sub-01')/f'{person}_QC.json').read_text())['ica']
        print(person, j['method'], j['n_iterations'], j['max_iter_reached'], j['excluded_components'])
    PY

Pair 05 EEG files are missing locally (there is no sub-05/eeg directory).
Do not fabricate EEG nor use behavioral-only ratings as EEG samples.
You can proceed with the other EEG pairs, and separately check if the
missing acquisition is available from dataset maintainers.

Tests validate synthetic event streams. We have not executed against the
user's raw EEG files on their Mac. Pair 02 inspect must be checked locally.
