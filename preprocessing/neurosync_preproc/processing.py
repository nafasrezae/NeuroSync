"""Per-person EEG cleanup. All operations happen on own channels only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from mne.preprocessing import ICA
from .sensors import attach_montage, detect_bads, select_person


ARTIFACT_LABELS = {'eye blink', 'muscle artifact', 'heart beat', 'line noise',
                   'channel noise', 'eye movement', 'other artifact'}


def _iclabel_probabilities(prediction, labels, n):
    """mne-icalabel versions expose confidences as vector or class matrix."""
    probs = np.asarray(prediction['y_pred_proba'])
    if probs.ndim == 1 and probs.shape[0] == n:
        return probs.astype(float)
    if probs.ndim == 2 and probs.shape[0] == n:
        # Fixed ICLabel order (7 classes); e.g. brain, muscle, eye, heart, line, ch, other.
        classes = ['brain', 'muscle artifact', 'eye blink', 'heart beat',
                   'line noise', 'channel noise', 'other artifact']
        result = []
        for i, label in enumerate(labels):
            ix = next((j for j, c in enumerate(classes) if c == label.lower()), None)
            result.append(float(probs[i, ix]) if ix is not None else float(np.max(probs[i])))
        return np.asarray(result)
    raise ValueError(f'Unexpected ICLabel probability shape {probs.shape}')


def _plot_ica_summary(out_dir, person, labels, probs, rejected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(max(8, len(labels)*0.3), 4))
    colors = ['#bd3737' if i in rejected else '#4682b4' for i in range(len(labels))]
    ax.bar(np.arange(len(labels)), probs, color=colors)
    ax.set(ylim=(0, 1), xlabel='ICA component index', ylabel='ICLabel confidence',
           title=f'{person}: ICA components | red = excluded')
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels([str(i) for i in range(len(labels))], fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / f'{person}_ICA_review.png', dpi=150)
    plt.close(fig)


def _plot_psd(raw, out_dir, person):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Use only first 30 seconds so QC is cheap.
    inspect = raw.copy().crop(tmin=0, tmax=min(30., raw.times[-1]))
    spectrum = inspect.compute_psd(fmin=1, fmax=45, picks='eeg', verbose='ERROR')
    freqs = spectrum.freqs
    psd = spectrum.get_data()
    mean_db = 10 * np.log10(np.maximum(np.mean(psd, axis=0), np.finfo(float).tiny) * 1e12)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(freqs, mean_db, linewidth=1.4)
    ax.set(xlabel='Frequency (Hz)', ylabel='PSD (dB, reference 1 uV^2/Hz)',
           title=f'{person} cleaned EEG: mean power spectrum (first 30 s)')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out_dir / f'{person}_PSD_clean.png', dpi=150)
    plt.close(fig)


def process_person(header, person, cfg, pair_dir, skip_ica=False):
    """Read participant channels from one simultaneous 64-channel recording.

    Returns filtered, artifact-corrected Raw (250 Hz), plus QC dict.
    Call sequentially for A, B to limit RAM on laptops.
    """
    pair_dir = Path(pair_dir)
    raw_input = mne.io.read_raw_brainvision(str(header), preload=False, verbose='ERROR')
    raw = select_person(raw_input, person, cfg['expected_eeg_channels_per_person'])
    del raw_input
    montage = attach_montage(raw, cfg['min_montage_coverage'])
    sfreq_orig = float(raw.info['sfreq'])
    if cfg['resample_hz'] > sfreq_orig:
        raise ValueError(f'Cannot upsample {sfreq_orig} Hz to {cfg["resample_hz"]} Hz')
    raw.load_data(verbose='ERROR')
    # 60Hz line noise must be handled *before* resampling. 250Hz still retains 60Hz.
    line = float(cfg['line_frequency_hz'])
    if 0 < line < sfreq_orig/2:
        raw.notch_filter(freqs=[line], picks='eeg', verbose='ERROR')
    # MNE resample anti-aliases to 250Hz. We resample only after signal is loaded.
    raw.resample(cfg['resample_hz'], npad='auto', verbose='ERROR')
    qc_channels = detect_bads(raw, cfg)
    pd.DataFrame(qc_channels).to_csv(pair_dir / f'{person}_channel_QC.csv', index=False)
    bads = list(raw.info['bads'])
    # Reference each person's channels *separately*, excluding its bad channels.
    raw.set_eeg_reference(ref_channels='average', projection=False, verbose='ERROR')

    if skip_ica:
        raw_final = raw
        raw_final.filter(l_freq=cfg['final_highpass_hz'],
                         h_freq=cfg['final_lowpass_hz'], verbose='ERROR')
        ica_qc = {'status': 'SKIPPED_BY_USER', 'excluded_components': []}
    else:
        # ICA needs highpass >= 1 and broad frequencies; never fit on 0.5-45 final.
        fit = raw.copy()
        fit.filter(l_freq=cfg['ica_highpass_hz'], h_freq=cfg['ica_lowpass_hz'],
                   verbose='ERROR')
        raw_final = raw.copy()
        raw_final.filter(l_freq=cfg['final_highpass_hz'],
                         h_freq=cfg['final_lowpass_hz'], verbose='ERROR')
        ica_kwargs = {}
        if cfg['ica_method'].lower() == 'infomax':
            ica_kwargs['fit_params'] = {'extended': True}
        elif cfg['ica_method'].lower() == 'picard':
            ica_kwargs['fit_params'] = {'ortho': False, 'extended': True}
        ica = ICA(n_components=0.99, method=cfg['ica_method'],
                  random_state=cfg['ica_random_state'],
                  max_iter=cfg['ica_max_iter'], **ica_kwargs)
        ica.fit(fit, picks='eeg', decim=int(cfg['ica_decim']),
                reject_by_annotation=True, verbose='ERROR')
        try:
            from mne_icalabel import label_components
        except ImportError as err:
            if cfg['require_iclabel']:
                raise RuntimeError('mne-icalabel is missing. Install requirements.txt; '
                                   'do not silently skip artifact removal.') from err
            prediction = None
        else:
            prediction = label_components(fit, ica, method='iclabel')

        rejected = []
        labels, confidences = [], np.array([])
        if prediction is not None:
            labels = [str(x) for x in prediction['labels']]
            confidences = _iclabel_probabilities(prediction, labels, len(labels))
            rejected = [i for i, (label, prob) in enumerate(zip(labels, confidences))
                        if label.lower() in ARTIFACT_LABELS and
                        float(prob) >= cfg['ica_artifact_probability']]
            # Save every component, even if no component is flagged for rejection.
            pd.DataFrame({'component': np.arange(len(labels)), 'label': labels,
                          'confidence': confidences,
                          'excluded': [i in rejected for i in range(len(labels))]})\
                .to_csv(pair_dir / f'{person}_ICA_components.csv', index=False)
            _plot_ica_summary(pair_dir, person, labels, confidences, rejected)
        # Limit equality is a warning flag, not proof of failed ICA, but
        # requires QC before accepting data for PLV analysis.
        convergence_flag = bool(ica.n_iter_ >= cfg['ica_max_iter'])
        if convergence_flag:
            import warnings
            warnings.warn(f'{person} ICA reached max_iter={cfg["ica_max_iter"]}; review convergence')
        ica.exclude = rejected
        ica.apply(raw_final, verbose='ERROR')
        ica.save(pair_dir / f'{person}-ica.fif', overwrite=True, verbose='ERROR')
        ica_qc = dict(status='ICLABEL' if prediction is not None else 'UNREVIEWED_ICA',
                      n_components=int(ica.n_components_),
                      excluded_components=rejected,
                      excluded_labels=[labels[i] for i in rejected],
                      method=str(cfg['ica_method']),
                      n_iterations=int(ica.n_iter_),
                      configured_max_iter=int(cfg['ica_max_iter']),
                      max_iter_reached=convergence_flag)
        del fit, ica

    if raw_final.info['bads']:
        # Spatial interpolation requires real montage positions, *never* an arbitrary
        # channel ordering. Fails with descriptive errors if a bad channel has no pos.
        missing_bad_coords = [x for x in raw_final.info['bads']
                              if x in montage['unmatched']]
        if missing_bad_coords:
            raise ValueError(f'Cannot interpolate channels without positions: {missing_bad_coords}')
        raw_final.interpolate_bads(reset_bads=True, verbose='ERROR')
    raw_final.set_eeg_reference(ref_channels='average', projection=False, verbose='ERROR')
    if bool(cfg['save_clean_raw']):
        raw_final.save(pair_dir / f'{person}_clean_raw.fif',
                       overwrite=True, split_size='1GB', verbose='ERROR')
    _plot_psd(raw_final, pair_dir, person)
    qc = dict(person=person, original_sfreq=sfreq_orig,
              output_sfreq=float(raw_final.info['sfreq']), n_channels=len(raw_final.ch_names),
              n_scalp_eeg_channels=montage['n_eeg'],
              n_eog_channels=montage['n_eog'],
              n_reference_misc_channels=montage['n_misc'],
              bad_channels=bads, montage_coverage=montage['coverage'],
              montage_unmatched=montage['unmatched'],
              original_channel_names=montage['names'], ica=ica_qc)
    with (pair_dir / f'{person}_QC.json').open('w') as f:
        json.dump(qc, f, indent=2)
    return raw_final, qc
