"""Dataset-specific channel names, participant separation, montage, and EEG QC.

Joint Agency (ds007471): 32 recorded signals / person, including four EOG
signals and one left-mastoid reference signal. Only 27 scalp sites are EEG.
No cross-participant rereferencing or invented EOG sensor coordinates.
"""
import re
import numpy as np
import mne


_STANDARD = mne.channels.make_standard_montage('standard_1020')
_STANDARD_MAP = {name.lower(): name for name in _STANDARD.ch_names}
_EOG = {'veog_b', 'veog_a', 'heog_l', 'heog_r'}
_REF = {'ref_lm'}


def base_name(name):
    """Normalize BrainVision `A_F7_R` -> `F7` (same for B and suffix L).

    `_R` / `_L` is acquisition naming, *not* a scalp electrode location.
    Leave the logical A/B participant identifier in channel names elsewhere.
    """
    name = str(name).strip()
    name = re.sub(r'^EEG\s+', '', name, flags=re.IGNORECASE)
    name = re.sub(r'^[AB][_-]', '', name, flags=re.IGNORECASE)
    name = re.sub(r'_[RL]$', '', name, flags=re.IGNORECASE)
    name = re.sub(r'[-_]\d+$', '', name)  # any suffix MNE added for duplicate labels
    return _STANDARD_MAP.get(name.lower(), name)


def _signal_type(name):
    key = base_name(name).lower()
    if key in _EOG:
        return 'eog'
    if key in _REF:
        return 'misc'
    if key in _STANDARD_MAP:
        return 'eeg'
    raise ValueError(
        f'Unrecognized channel {name!r} (normalized {base_name(name)!r}). '
        'Do not assign a scalp position or EEG type without inspecting channels.'
    )


def select_person(raw, person, nch=32):
    """Select precisely one participant's 32 recorded channels.

    Return 27 scalp EEG + 4 EOG + 1 non-scalp reference as typed channels;
    preserve the original common sample clock and raw signal values.
    """
    if person not in ('A', 'B'):
        raise ValueError(f'Invalid participant {person!r}')
    if len(raw.ch_names) < 2 * nch:
        raise ValueError(f'Expected >= {2*nch} raw channels, got {len(raw.ch_names)}')
    start = 0 if person == 'A' else nch
    original_names = raw.ch_names[start:start + nch]
    if len(original_names) != nch:
        raise ValueError(f'Participant {person} has {len(original_names)} channels, not {nch}')
    # Validate explicit A/B prefixes if present: otherwise indexing errors can
    # silently swap participant EEG and poison interbrain connectivity.
    for original in original_names:
        match = re.match(r'^([AB])_', original, flags=re.IGNORECASE)
        if match and match.group(1).upper() != person:
            raise ValueError(
                f'Participant {person} contains opposite-person channel {original!r}'
            )
    renamed = {ch: f'{person}_{base_name(ch)}' for ch in original_names}
    if len(set(renamed.values())) != nch:
        raise ValueError(f'Duplicate normalized channels in person {person}: {renamed}')
    types = {renamed[ch]: _signal_type(ch) for ch in original_names}
    instance = raw.copy().pick(original_names)
    instance.rename_channels(renamed)
    instance.set_channel_types(types, verbose='ERROR')
    return instance


def attach_montage(raw, min_coverage=1.0):
    """Require montage coverage among *scalp EEG only*, never among EOG/misc."""
    positions = _STANDARD.get_positions()
    xyz = positions['ch_pos']
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    eeg_names = [raw.ch_names[ix] for ix in picks]
    if not eeg_names:
        raise ValueError('No scalp EEG channels found')
    matched, missing = {}, []
    for ch in eeg_names:
        name = base_name(ch)
        if name in xyz:
            matched[ch] = xyz[name]
        else:
            missing.append(ch)
    coverage = len(matched) / len(eeg_names)
    if coverage < min_coverage:
        raise ValueError(
            f'EEG montage coverage {coverage:.0%} < {min_coverage:.0%}. '
            f'Unmatched scalp EEG channels: {missing}'
        )
    montage = mne.channels.make_dig_montage(
        ch_pos=matched,
        nasion=positions['nasion'],
        lpa=positions['lpa'],
        rpa=positions['rpa'],
        coord_frame='head',
    )
    raw.set_montage(montage, on_missing='raise', verbose='ERROR')
    return dict(
        coverage=coverage,
        unmatched=missing,
        names=[base_name(ch) for ch in eeg_names],
        n_eeg=len(eeg_names),
        n_eog=sum(typ == 'eog' for typ in raw.get_channel_types()),
        n_misc=sum(typ == 'misc' for typ in raw.get_channel_types()),
    )


def detect_bads(raw, cfg):
    """Detect noisy/flat scalp EEG channels, never label EOG/reference as bad EEG.

    Original bug: zip(raw.ch_names, std, ...) mismatched when raw contained
    non-EEG channels (std was EEG-only). This uses actual EEG picks.
    """
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(picks) == 0:
        raise ValueError('No scalp EEG channels available for QC')
    sf = raw.info['sfreq']
    n = raw.n_times
    chunk = min(int(10 * sf), n)
    starts = np.unique(np.linspace(0, max(n - chunk, 0), 4).astype(int))
    x = np.concatenate(
        [raw.get_data(picks=picks, start=int(s), stop=int(s) + chunk)
         for s in starts], axis=1,
    )
    std = np.std(x, axis=1) * 1e6
    med = float(np.median(std[np.isfinite(std)])) if np.isfinite(std).any() else 0.
    noise_ratio = std / max(med, 0.1)
    bad = []
    rows = []
    for index, s, ratio in zip(picks, std, noise_ratio):
        ch = raw.ch_names[index]
        reasons = []
        if not np.isfinite(s):
            reasons.append('NONFINITE')
        if s < cfg['bad_channel_std_low_uv']:
            reasons.append('FLAT')
        if ratio > cfg['bad_channel_noise_ratio']:
            reasons.append('NOISY')
        if reasons:
            bad.append(ch)
        rows.append(dict(channel=ch, channel_type='eeg', std_uv=float(s),
                         noise_ratio=float(ratio), bad_reason=';'.join(reasons)))
    for ch, kind in zip(raw.ch_names, raw.get_channel_types()):
        if kind != 'eeg':
            rows.append(dict(channel=ch, channel_type=kind,
                             std_uv=np.nan, noise_ratio=np.nan,
                             bad_reason='NOT_SCALP_EEG'))
    if len(bad) > cfg['max_bad_channels_per_person']:
        raise ValueError(
            f'{len(bad)} bad scalp EEG channels exceeds safety limit '
            f'{cfg["max_bad_channels_per_person"]}: {bad}. Inspect signals manually.'
        )
    raw.info['bads'] = bad
    return rows
