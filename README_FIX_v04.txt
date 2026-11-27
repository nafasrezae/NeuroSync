NeuroSync v0.4 — Event and ICA alignment patch

Changes:
- Select exactly five completed, dual-performer, rating-ended performances per each
  of eight S107-delimited formal blocks, not the last five S105 markers blindly.
- Require both note streams (S128 and S4), S106 and at least one S2/S3 end.
- If S1 is absent, select only a UNIQUE sequence of eight block ends that matches
  behavioral block numbers and conditions. Otherwise fail with diagnostic details.
- Save event audit even when trial alignment fails.
- Replace extended Infomax optimizer with Picard's extended Infomax equivalent;
  record actual iteration counts and limit warnings in ICA QC files.
- Preserve existing BrainVision, montage, filtering, and synchronized-window code.

macOS instructions (in ~/NeuroSync):
  cp preprocessing/config.yaml preprocessing/config_before_v04.yaml
  unzip -o ~/Downloads/NeuroSync_Event_ICA_Fix_v04.zip -d .
  python -m pip install 'python-picard>=0.8'
  python -m unittest discover -s preprocessing/tests -v
  python preprocessing/run.py inspect --pair 2
  python preprocessing/run.py inspect --all
  python preprocessing/run.py preprocess --pair 1 --force

Read errors and per-pair audits here:
  outputs/preprocessing/inspect_errors.json
  outputs/preprocessing/inspection/sub-XX_event_audit.csv

Important: reported Pair 05 lacks the .vhdr file. Inspect all files in
  dataset/sub-05/eeg/ and retrieve missing files from the official dataset.
No software-only patch can reconstruct absent raw data.

This patch has passed local synthetic tests, NOT a real dataset-wide run.
Do not preprocess --all until inspecting the per-pair alignment reports.
