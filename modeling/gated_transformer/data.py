"""Strictly validated trials from existing saved NeuroSync PLV graphs.

No ratings, condition, trial ID, dyad ID, or absolute timestamps enter EEG input.
Within each retained window, graph nodes are A_27 then B_27 in matching order.
Features are invariant to swapping the two participants (mean agency target).
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PAIRS = tuple(x for x in range(1, 33) if x not in (2, 5))
BANDS = ('delta', 'theta', 'alpha', 'beta', 'low_gamma')
N_EEG = 27
LOWER = np.triu_indices(N_EEG, k=1)
WITH_DIAGONAL = np.triu_indices(N_EEG, k=0)
INTRA_DIM = len(BANDS) * 2 * len(LOWER[0])
INTER_DIM = len(BANDS) * len(WITH_DIAGONAL[0])


@dataclass
class Trial:
    pair: int
    trial: int
    condition: int
    y: float
    intra: np.ndarray  # [n_windows, 3510]
    inter: np.ndarray  # [n_windows, 1890]
    band_names: tuple[str, ...] = BANDS


def invariant_graph_features(graphs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract spatial graph edges without collapsing to 90 summary features.

    Intra: average plus absolute difference of A/B undirected edges for each band.
    Inter: symmetrize AB edge block under A/B relabeling, retain its upper triangle.
    This is a deliberate swap-invariant representation for mean(A,B) labels.
    """
    g = np.asarray(graphs)
    if g.ndim != 4 or g.shape[1:] != (len(BANDS), 54, 54):
        raise ValueError(f'Expected [windows,5,54,54], got {g.shape}')
    if not np.isfinite(g).all() or np.nanmin(g) < -1e-4 or np.nanmax(g) > 1.0001:
        raise ValueError('PLV entries must be finite in [0,1]')
    if not np.allclose(g, g.swapaxes(-1, -2), rtol=0, atol=2e-4):
        raise ValueError('PLV matrices are not symmetric')
    a = g[:, :, :27, :27][..., LOWER[0], LOWER[1]]
    b = g[:, :, 27:, 27:][..., LOWER[0], LOWER[1]]
    intra = np.concatenate([(a+b)*0.5, np.abs(a-b)], axis=-1)
    ab = g[:, :, :27, 27:]
    ab_sym = (ab + ab.swapaxes(-1, -2)) * 0.5
    inter = ab_sym[..., WITH_DIAGONAL[0], WITH_DIAGONAL[1]]
    x = np.ascontiguousarray(intra.reshape(len(g), -1), dtype=np.float32)
    z = np.ascontiguousarray(inter.reshape(len(g), -1), dtype=np.float32)
    assert x.shape[1] == INTRA_DIM and z.shape[1] == INTER_DIM
    return x, z


def load_trials(root: Path, pairs=DEFAULT_PAIRS) -> list[Trial]:
    output = []
    known = set()
    for pair in pairs:
        folder = root / 'outputs' / 'connectivity' / f'sub-{int(pair):02d}'
        if not (folder / 'complete.json').is_file():
            raise FileNotFoundError(f'Missing connectivity outputs: {folder}/complete.json')
        target_file = folder / 'trial_targets.csv'
        target = pd.read_csv(target_file)
        required = {'pair','trial','rating_mean','condition'}
        if not required.issubset(target.columns):
            raise ValueError(f'{target_file}: missing {required-set(target.columns)}')
        if target[['pair', 'trial']].duplicated().any() or not (target.pair == pair).all():
            raise ValueError(f'{target_file}: duplicate or incorrect pair/trial key')
        with np.load(folder / 'window_plv.npz', allow_pickle=False) as npz:
            names = tuple(npz['band_names'].astype(str).tolist())
            if names != BANDS:
                raise ValueError(f'{folder}: unexpected band order {names}')
            channels = npz['channel_names'].astype(str).tolist()
            if len(channels) != 54 or not all(channels[i].startswith('A_') for i in range(27)) or not all(channels[i+27].startswith('B_') for i in range(27)):
                raise ValueError(f'{folder}: invalid A/B EEG channels')
            if [ch[2:] for ch in channels[:27]] != [ch[2:] for ch in channels[27:]]:
                raise ValueError(f'{folder}: EEG channel order mismatch')
            graphs = npz['plv']
            trials_for_window = npz['trial'].astype(int)
            dindex = npz['data_index'].astype(int)
        if graphs.shape != (len(dindex), 5, 54, 54):
            raise ValueError(f'{folder}: invalid window graph shape {graphs.shape}')
        if not np.array_equal(dindex, np.arange(len(dindex))):
            raise ValueError(f'{folder}: nonconsecutive data_index')
        x_intra, x_inter = invariant_graph_features(graphs)
        if not set(trials_for_window).issubset(set(target.trial.astype(int))):
            raise ValueError(f'{folder}: window without corresponding target')
        if set(target.trial.astype(int)) != set(trials_for_window):
            raise ValueError(f'{folder}: target without a valid window')
        for row in target.sort_values('trial').itertuples(index=False):
            key = (pair, int(row.trial))
            if key in known:
                raise ValueError(f'Duplicate key {key}')
            known.add(key)
            if not np.isfinite(float(row.rating_mean)) or not 1 <= float(row.rating_mean) <= 7:
                raise ValueError(f'{key}: invalid rating')
            if int(row.condition) not in (0,1):
                raise ValueError(f'{key}: invalid experimental condition')
            indices = np.flatnonzero(trials_for_window == int(row.trial))
            if not len(indices):
                raise ValueError(f'{key}: no EEG windows')
            output.append(Trial(int(pair), int(row.trial), int(row.condition), float(row.rating_mean),
                                x_intra[indices], x_inter[indices]))
    if len(output) == 0:
        raise ValueError('No complete trial inputs')
    return output


def collate(trials: list[Trial]):
    """DataLoader collate: only EEG edges, trial lengths, and y enter training.

    The condition tensor is returned ONLY for external baseline evaluation.
    """
    import torch
    batch = len(trials)
    length = max(x.intra.shape[0] for x in trials)
    xi = np.zeros((batch, length, INTRA_DIM), dtype=np.float32)
    xe = np.zeros((batch, length, INTER_DIM), dtype=np.float32)
    mask = np.zeros((batch, length), dtype=bool)
    for i, sample in enumerate(trials):
        n = sample.intra.shape[0]
        xi[i, :n] = sample.intra
        xe[i, :n] = sample.inter
        mask[i, :n] = True
    return {
        'intra': torch.from_numpy(xi),
        'inter': torch.from_numpy(xe),
        'mask': torch.from_numpy(mask),
        'y': torch.tensor([r.y for r in trials], dtype=torch.float32),
    }
