#!/usr/bin/env python3
"""NeuroSync v0.1: regularized joint EEG covariances and log-Euclidean SPD tangent Ridge.

Primary: theta/alpha/beta, non-overlapping QC-passed windows pooled PER TRIAL,
continuous zero-phase filtering, OAS covariance + diagonal stabilization,
ROI intra/full log-Euclidean tangent vectors and condition+EEG residual Ridge.

The matrix logarithm is a point-wise, unsupervised mapping. Its (log-Euclidean)
reference, scaling, condition means, and hyperparameters are fitted ONLY on
train pairs, including within inner CV. Test pair ratings never tune anything.
Outputs are separate from preprocessing/connectivity inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import OAS
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_PAIRS = tuple(i for i in range(1, 33) if i not in (2, 5))
BANDS = {'theta': (4.0, 8.0), 'alpha': (8.0, 13.0), 'beta': (13.0, 30.0)}
VIEW_NAMES = ('roi_intra', 'roi_full', 'channel_intra', 'channel_inter', 'channel_full')
ALPHAS = (100., 1000., 10000., 100000., 1000000., 10000000.)
GAMMAS = (0., 0.25, 0.5, 1.)
VERSION = '1.0.0'
SAMPLES_TO_TRIM_S = 0.5
EXTRA_EIGEN_RIDGE = 1.e-4


def canonical(name):
    name = str(name)
    if name.startswith(('A_', 'B_')):
        name = name[2:]
    return name


def roi_of(channel):
    """Fixed coarse ROI rule; never inspect labels to choose areas."""
    ch = canonical(channel).upper()
    if ch.startswith(('FP', 'AF', 'F')):
        return 'frontal'
    if ch.startswith('CP') or ch.startswith(('P', 'PO')):
        return 'parietal'
    if ch.startswith('C'):
        return 'central'
    if ch.startswith('T'):
        return 'temporal'
    if ch.startswith('O'):
        return 'occipital'
    raise ValueError(f'Unrecognized scalp region for {channel!r}')


def projection_for_rois(common: list[str]):
    """Returns ROI-by-channel mean-signal projection [2R,54]."""
    if len(common) != 27 or len(set(common)) != 27:
        raise ValueError('Expected 27 unique canonical scalp channel names')
    rois = ('frontal', 'central', 'parietal', 'temporal', 'occipital')
    groups = [(r, [i for i, ch in enumerate(common) if roi_of(ch) == r]) for r in rois]
    groups = [(r, idx) for r, idx in groups if idx]
    if len(groups) < 3:
        raise ValueError(f'Insufficient nonempty scalp regions: {groups}')
    p = np.zeros((2 * len(groups), 54), dtype=np.float64)
    for side in (0, 1):
        for j, (_, idx) in enumerate(groups):
            p[side * len(groups) + j, side * 27 + np.asarray(idx)] = 1. / len(idx)
    return p, [r for r, _ in groups]


def make_spd_from_samples(x_uv: np.ndarray):
    """OAS shrunk covariance plus fixed trace-proportional diagonal ridge."""
    x = np.asarray(x_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 100 or x.shape[1] != 54 or not np.isfinite(x).all():
        raise ValueError(f'Expected finite EEG samples [T>=100,54], got {x.shape}')
    cov = np.asarray(OAS(assume_centered=False).fit(x).covariance_, dtype=np.float64)
    cov = (cov + cov.T) * 0.5
    scale = float(np.trace(cov) / 54)
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('All channels have zero covariance')
    cov += (EXTRA_EIGEN_RIDGE * scale) * np.eye(54)
    if float(np.linalg.eigvalsh(cov)[0]) <= 0.:
        raise ValueError('Covariance not strictly SPD after regularization')
    return cov


def symmetric_log_spd(c: np.ndarray):
    """Principal symmetric matrix logarithm; no silent eigen clipping."""
    c = np.asarray(c, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
        raise ValueError('Expected finite square SPD matrix')
    if not np.allclose(c, c.T, atol=1e-8, rtol=1e-7):
        raise ValueError('Matrix is not symmetric')
    w, v = np.linalg.eigh((c + c.T) * 0.5)
    if w[0] <= 0.:
        raise ValueError(f'Matrix is not SPD, min eigenvalue={w[0]:g}')
    return (v * np.log(w)) @ v.T


def vech_scaled(s: np.ndarray):
    """Upper triangle with sqrt(2) off diagonal: Frobenius geometry preserved."""
    n = s.shape[0]
    ix = np.triu_indices(n)
    x = np.asarray(s[ix], dtype=np.float64).copy()
    x[ix[0] != ix[1]] *= np.sqrt(2.)
    return x


def build_views(covs: np.ndarray, common: list[str], views: tuple[str, ...]):
    """Covariances [trial,band,54,54] -> point-wise log-Euclidean features.

    References are intentionally NOT fitted here; these features are a label-free
    pointwise matrix logarithm, and references are determined per inner/outer
    training split in _fit_residual().
    """
    covs = np.asarray(covs, dtype=np.float64)
    if covs.ndim != 4 or covs.shape[-2:] != (54, 54):
        raise ValueError(f'Expected trial x band x 54 x 54, got {covs.shape}')
    if not views or any(v not in VIEW_NAMES for v in views):
        raise ValueError('Unknown or empty Riemannian views')
    p, rois = projection_for_rois(common)
    r = len(rois)
    outputs = {v: [] for v in views}
    for trial_cov in covs:
        scratch = {v: [] for v in views}
        for c in trial_cov:
            if {'roi_full', 'roi_intra'} & set(views):
                roi_cov = p @ c @ p.T
                roi_cov = (roi_cov + roi_cov.T) * .5
                if 'roi_full' in views:
                    scratch['roi_full'].append(vech_scaled(symmetric_log_spd(roi_cov)))
                if 'roi_intra' in views:
                    scratch['roi_intra'].append(np.concatenate([
                        vech_scaled(symmetric_log_spd(roi_cov[:r, :r])),
                        vech_scaled(symmetric_log_spd(roi_cov[r:, r:]))]))
            if 'channel_intra' in views:
                scratch['channel_intra'].append(np.concatenate([
                    vech_scaled(symmetric_log_spd(c[:27, :27])),
                    vech_scaled(symmetric_log_spd(c[27:, 27:]))]))
            if {'channel_full', 'channel_inter'} & set(views):
                log_c = symmetric_log_spd(c)
                if 'channel_full' in views:
                    scratch['channel_full'].append(vech_scaled(log_c))
                if 'channel_inter' in views:
                    # Log(C_full) off-diagonal block: 27x27 oriented spatial pairs.
                    scratch['channel_inter'].append((np.sqrt(2.) * log_c[:27, 27:]).ravel())
        for v in views:
            outputs[v].append(np.concatenate(scratch[v]))
    return {v: np.asarray(rows, dtype=np.float64) for v, rows in outputs.items()}, rois


def _source_signature(paths, config):
    manifest = []
    for path in paths:
        st = path.stat()
        manifest.append([str(path), st.st_size, st.st_mtime_ns])
    manifest.append(config)
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _bool_kept(col):
    v = col.astype(str).str.lower()
    if not v.isin(('true', 'false', '1', '0')).all():
        raise ValueError('Invalid window_metadata.kept values')
    return v.isin(('true', '1'))


def _nonoverlap_starts(kept: pd.DataFrame, fs: float, win_samples: int):
    """Greedy chronological selection, independently for each trial."""
    result = {}
    for trial, frame in kept.groupby('trial'):
        frame = frame.sort_values('start_s')
        starts = np.rint(frame.start_s.to_numpy(float) * fs).astype(int)
        chosen = []
        prev_end = -1
        for start in starts:
            if start >= prev_end:
                chosen.append(int(start))
                prev_end = int(start) + win_samples
        if not chosen:
            raise ValueError(f'Trial {trial}: no nonoverlapping windows')
        result[int(trial)] = chosen
    return result


def _pair_source_paths(root: Path, pair: int):
    pre = root / f'outputs/preprocessing/sub-{pair:02d}'
    conn = root / f'outputs/connectivity/sub-{pair:02d}'
    return pre, conn, [pre / f for f in ('aligned_windows.npz', 'window_metadata.csv',
                                        'A_clean_raw.fif', 'B_clean_raw.fif')]


def extract_pair(root: Path, pair: int, force=False, *, bands=BANDS):
    if pair not in DEFAULT_PAIRS:
        raise ValueError('Only 30 validated pairs; pair 02 has unresolved QC, pair 05 has no EEG')
    pre, conn, files = _pair_source_paths(root, pair)
    target_file = conn / 'trial_targets.csv'
    for f in files + [target_file, conn / 'complete.json', pre / 'complete.json']:
        if not f.is_file():
            raise FileNotFoundError(f)
    input_signature = _source_signature(files + [target_file, pre / 'complete.json', conn / 'complete.json', Path(__file__)],
        {'version': VERSION, 'bands': list(bands.items()), 'trim_s': SAMPLES_TO_TRIM_S,
         'regularization': EXTRA_EIGEN_RIDGE})
    output = root / f'outputs/modeling/riemannian_v01/sub-{pair:02d}'
    saved = output / 'trial_covariances.npz'
    done = output / 'complete.json'
    if saved.is_file() and done.is_file() and not force:
        if json.loads(done.read_text()).get('input_signature') == input_signature:
            print(f'Pair {pair:02d}: up-to-date covariance cache, skipping', flush=True)
            return
    if json.loads((pre / 'complete.json').read_text()).get('ica_skipped'):
        raise ValueError(f'Pair {pair:02d}: ICA skipped in preprocessing')
    with np.load(pre / 'aligned_windows.npz', allow_pickle=False) as z:
        eeg = z['eeg']
        fs = float(np.asarray(z['sampling_rate_hz']).ravel()[0])
        names_a = z['channel_names_A'].astype(str).tolist()
        names_b = z['channel_names_B'].astype(str).tolist()
        common = z['scalp_channel_names'].astype(str).tolist()
    if eeg.ndim != 4 or eeg.shape[1:3] != (2, 27) or len(names_a) != 27 or len(names_b) != 27:
        raise ValueError('Unexpected EEG file dimensions/names')
    if names_a != ['A_' + x for x in common] or names_b != ['B_' + x for x in common]:
        raise ValueError('Participant channel order mismatch')
    if fs < 80 or eeg.shape[-1] < int(fs * 3):
        raise ValueError('Sampling rate/window too short')
    win_meta = pd.read_csv(pre / 'window_metadata.csv')
    kept = win_meta.loc[_bool_kept(win_meta['kept'])].sort_values('data_index').reset_index(drop=True)
    if len(kept) != eeg.shape[0] or not np.array_equal(
            kept.data_index.to_numpy(int), np.arange(len(kept))):
        raise ValueError('EEG windows and metadata not aligned')
    if not np.allclose((kept.end_s-kept.start_s).to_numpy(float), eeg.shape[-1]/fs, atol=1.1/fs):
        raise ValueError('Window durations mismatch')
    target = pd.read_csv(target_file)
    if target[['pair', 'trial']].duplicated().any() or set(target.pair.astype(int)) != {pair}:
        raise ValueError('Invalid/duplicated target identifiers')
    tids = sorted(set(kept.trial.to_numpy(int)))
    if tids != sorted(target.trial.to_numpy(int).tolist()):
        raise ValueError('Retained trial IDs do not match saved behavioral targets')
    for col in ('rating_A', 'rating_B', 'rating_mean'):
        if col in target and col in kept:
            expected = target.set_index('trial').loc[kept.trial.astype(int), col].to_numpy(float)
            if not np.allclose(expected, kept[col].to_numpy(float), rtol=0, atol=1e-6):
                raise ValueError(f'Behavioral mapping disagrees: {col}')
    win_samples = eeg.shape[-1]
    starts = _nonoverlap_starts(kept, fs, win_samples)
    if len(starts) != len(tids):
        raise ValueError('Nonoverlap trial selection mismatch')
    raw_a = mne.io.read_raw_fif(files[2], preload=False, verbose='ERROR')
    raw_b = mne.io.read_raw_fif(files[3], preload=False, verbose='ERROR')
    try:
        if not np.isclose(raw_a.info['sfreq'], fs) or not np.isclose(raw_b.info['sfreq'], fs) \
                or raw_a.n_times != raw_b.n_times:
            raise ValueError('A/B clocks disagree with preprocessing windows')
        if not set(names_a).issubset(raw_a.ch_names) or not set(names_b).issubset(raw_b.ch_names):
            raise ValueError('Saved FIF missing scalp channel names')
        raw = np.concatenate([raw_a.get_data(picks=names_a), raw_b.get_data(picks=names_b)], axis=0)
    finally:
        raw_a.close(); raw_b.close()
    for index in [0, len(kept)-1]:
        s = int(round(float(kept.iloc[index].start_s) * fs))
        if s < 0 or s + win_samples > raw.shape[-1]:
            raise ValueError('A retained window exceeds recording')
        if not np.allclose(raw[:, s:s+win_samples].reshape(2, 27, win_samples),
                           eeg[index], atol=1.e-8, rtol=0):
            raise ValueError('FIF and aligned_windows.npz have different EEG signals')
    del eeg
    trim = int(round(SAMPLES_TO_TRIM_S * fs))
    if 2*trim >= win_samples - int(fs):
        raise ValueError('Insufficient clean samples after edge trimming')
    covs = np.empty((len(tids), len(bands), 54, 54), dtype=np.float64)
    n_selected = np.array([len(starts[t]) for t in tids], dtype=int)
    for bi, (band, (lo, hi)) in enumerate(bands.items()):
        print(f'Pair {pair:02d}: {band} {lo:g}-{hi:g} Hz, pooled OAS SPD for {len(tids)} trials', flush=True)
        sos = butter(4, [lo, hi], btype='bandpass', fs=fs, output='sos')
        filtered_uv = sosfiltfilt(sos, raw, axis=-1) * 1.e6
        for ti, trial in enumerate(tids):
            pieces = [filtered_uv[:, st+trim:st+win_samples-trim] for st in starts[trial]]
            x = np.concatenate(pieces, axis=1)
            covs[ti, bi] = make_spd_from_samples(x.T)
        del filtered_uv
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output, prefix='cov_', suffix='.npz', delete=False) as tmp:
        tempname = tmp.name
    try:
        np.savez_compressed(tempname, covariances=covs,
            trial=np.asarray(tids, dtype=np.int16), band_names=np.array(list(bands)),
            band_hz=np.asarray(list(bands.values())),
            common_channels=np.array(common), n_nonoverlap=np.asarray(n_selected),
            sampling_rate_hz=np.asarray(fs))
        os.replace(tempname, saved)
    finally:
        if os.path.exists(tempname):
            os.unlink(tempname)
    done.write_text(json.dumps({'pair': pair, 'input_signature': input_signature,
        'n_trials': len(tids), 'n_windows_nonoverlap': int(n_selected.sum()),
        'bands': bands, 'regularizer': 'OAS + 1e-4 x mean diagonal',
        'spatial_scale': 'microvolts', 'window_trim_s': SAMPLES_TO_TRIM_S,
        'dataset': 'NeuroSync', 'version': VERSION}, indent=2))
    print(f'Pair {pair:02d}: SAVED {len(tids)} trial SPD matrices, selected {n_selected.sum()} independent-in-time windows', flush=True)


def load_all_covariances(root: Path):
    out = root / 'outputs/modeling/riemannian_v01'
    targets = pd.read_csv(root / 'outputs/connectivity/trial_targets_all.csv')
    targets = targets.loc[targets.pair.isin(DEFAULT_PAIRS)].copy()
    if targets[['pair', 'trial']].duplicated().any():
        raise ValueError('Duplicate ratings')
    arrays = []
    keys = []
    channels0 = bands0 = None
    for pair in DEFAULT_PAIRS:
        path = out / f'sub-{pair:02d}/trial_covariances.npz'
        if not path.is_file():
            raise FileNotFoundError(f'Missing Pair {pair:02d} covariance; run --all first: {path}')
        with np.load(path, allow_pickle=False) as z:
            cs = z['covariances']
            tr = z['trial'].astype(int)
            channels = z['common_channels'].astype(str).tolist()
            bandnames = z['band_names'].astype(str).tolist()
        if cs.shape != (len(tr), len(BANDS), 54, 54) or not np.isfinite(cs).all():
            raise ValueError(f'Pair {pair}: unexpected covariance shape/values')
        if bandnames != list(BANDS):
            raise ValueError(f'Pair {pair}: band definitions mismatch')
        if channels0 is None:
            channels0 = channels
            bands0 = bandnames
        if channels != channels0 or bandnames != bands0:
            raise ValueError(f'Pair {pair}: channel/band ordering mismatch')
        if sorted(tr) != list(tr) or len(np.unique(tr)) != len(tr):
            raise ValueError(f'Pair {pair}: unsorted/duplicated trial list')
        keys.extend((pair, int(t)) for t in tr)
        arrays.append(cs)
    covs = np.concatenate(arrays, axis=0)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate covariance trial keys')
    tkeys = set(map(tuple, targets[['pair', 'trial']].to_numpy(int)))
    if set(keys) != tkeys:
        raise ValueError('Riemannian trial keys differ from target table; no silent dropping')
    ordered = targets.set_index(['pair', 'trial']).loc[keys].reset_index()
    if not ordered.rating_mean.between(1, 7).all() or not ordered.condition.isin((0, 1)).all():
        raise ValueError('Invalid ratings/conditions')
    return covs, ordered, channels0


def condition_predict(ytrain, ctrain, ctest):
    fallback = float(np.mean(ytrain))
    means = {c: float(ytrain[ctrain == c].mean()) if np.any(ctrain == c) else fallback
             for c in (0, 1)}
    return np.array([means[int(c)] for c in ctest], dtype=float)


def _residual_fit_predict(xtr, ytr, ctr, xte, cte, alpha):
    # Training-only log-Euclidean tangent reference (arithmetic mean of log SPD)
    ref = xtr.mean(axis=0)
    baseline_tr = condition_predict(ytr, ctr, ctr)
    baseline_te = condition_predict(ytr, ctr, cte)
    m = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
    m.fit(xtr - ref, ytr - baseline_tr)
    return baseline_te, m.predict(xte - ref)


def _choose_hyper(x, y, cond, groups, inner_splits, alphas=ALPHAS, gammas=GAMMAS):
    options = {(a, g): np.empty(len(y), dtype=float) for a in alphas for g in gammas}
    for tr, va in GroupKFold(n_splits=inner_splits).split(x, y, groups):
        if set(groups[tr]) & set(groups[va]):
            raise AssertionError('Inner pair overlap')
        # Setting alpha only affects the residual; gamma=0 is exactly condition-only.
        for a in alphas:
            base, residual = _residual_fit_predict(x[tr], y[tr], cond[tr], x[va], cond[va], a)
            for gamma in gammas:
                options[a, gamma][va] = np.clip(base + gamma*residual, 1, 7)
    def pairmae(pred):
        return float(np.mean([np.abs(y[groups == p] - pred[groups == p]).mean()
                              for p in np.unique(groups)]))
    ranking = {key: pairmae(pred) for key, pred in options.items()}
    # Prefer smaller EEG contribution on a near-tie: no systematic optimism.
    return min(ranking, key=lambda key: (ranking[key], key[1], -key[0]))


def pair_bootstrap(y, base, pred, groups, draws=2000, seed=25):
    pairs = np.unique(groups)
    diff = np.asarray([
        np.mean(np.abs(y[groups == p] - pred[groups == p])) -
        np.mean(np.abs(y[groups == p] - base[groups == p])) for p in pairs])
    rng = np.random.default_rng(seed)
    boot = np.mean(diff[rng.integers(0, len(diff), size=(draws, len(diff)))], axis=1)
    return float(diff.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975)), int((diff < 0).sum())


def nested_cv(designs: dict[str, np.ndarray], data: pd.DataFrame, *, outer=5, inner=4,
              alphas=ALPHAS, gammas=GAMMAS, bootstrap_draws=2000):
    y = data.rating_mean.to_numpy(float)
    c = data.condition.to_numpy(int)
    g = data.pair.to_numpy(int)
    if len(np.unique(g)) < outer + inner:
        raise ValueError('Insufficient groups')
    if any(x.shape[0] != len(y) or not np.isfinite(x).all() for x in designs.values()):
        raise ValueError('Design shape/finite values failed')
    models = ['condition_baseline'] + ['condition_plus_' + n for n in designs]
    predictions = {m: np.full(len(y), np.nan) for m in models}
    fold = np.zeros(len(y), dtype=int)
    selection = []
    for f, (tr, te) in enumerate(GroupKFold(n_splits=outer).split(np.zeros(len(y)), y, g), 1):
        if set(g[tr]) & set(g[te]):
            raise AssertionError('Outer pair overlap')
        base = condition_predict(y[tr], c[tr], c[te])
        predictions['condition_baseline'][te] = base
        fold[te] = f
        details = []
        for name, x in designs.items():
            a, gamma = _choose_hyper(x[tr], y[tr], c[tr], g[tr], inner, alphas, gammas)
            _, residual = _residual_fit_predict(x[tr], y[tr], c[tr], x[te], c[te], a)
            predictions['condition_plus_' + name][te] = np.clip(base + gamma*residual, 1, 7)
            selection.append({'fold': f, 'view': name, 'alpha': a, 'gamma': gamma,
                              'n_train_pairs': len(set(g[tr])), 'n_test_pairs': len(set(g[te]))})
            details.append(f'{name}:a={a:g},g={gamma:g}')
        print(f'Fold {f}: {len(set(g[tr]))} train pairs, {len(set(g[te]))} test pairs | '
              + ' ; '.join(details), flush=True)
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise AssertionError('Incomplete predictions')
    oof = data[['pair', 'trial', 'condition', 'rating_mean']].copy()
    oof.insert(2, 'fold', fold)
    rows = []
    for name, pred in predictions.items():
        oof[name] = pred
        delta, low, high, better = pair_bootstrap(y, predictions['condition_baseline'], pred, g,
                                                  bootstrap_draws)
        rows.append({'model': name, 'features': 0 if name == 'condition_baseline' else
                     designs[name.removeprefix('condition_plus_')].shape[1],
                     'MAE': mean_absolute_error(y, pred),
                     'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
                     'R2': r2_score(y, pred),
                     'pair_avg_MAE_delta_vs_condition': delta,
                     'CI95_low': low, 'CI95_high': high,
                     'n_pairs_better_than_condition': better})
    return oof, pd.DataFrame(rows).sort_values('MAE'), pd.DataFrame(selection)


def evaluate(root: Path, views: tuple[str, ...], *, outer=5, inner=4, bootstrap_draws=2000):
    covs, data, common = load_all_covariances(root)
    print(f'Loaded {len(data)} trials, {data.pair.nunique()} pairs, {len(BANDS)} bands', flush=True)
    geom, rois = build_views(covs, common, views)
    print('ROI grouping:', rois)
    print('Log-Euclidean tangent feature counts:', {k: v.shape[1] for k, v in geom.items()}, flush=True)
    # Same original PLV comparison on EXACT same trials, same folds, same inner CV.
    plv = pd.read_csv(root / 'outputs/connectivity/trial_features_all.csv')
    plv_cols = [f'{band}_inter_AB_mean' for band in BANDS]
    if plv[['pair', 'trial']].duplicated().any() or not set(plv_cols).issubset(plv.columns):
        raise ValueError('Existing PLV feature table invalid')
    aligned = data[['pair', 'trial']].merge(plv[['pair', 'trial'] + plv_cols],
                                           on=['pair', 'trial'], validate='one_to_one', how='left')
    if aligned[plv_cols].isna().any().any():
        raise ValueError('PLV comparison missing trials')
    designs = {'plv_inter3_reference': aligned[plv_cols].to_numpy(float)}
    designs.update({'riem_' + k: v for k, v in geom.items()})
    oof, summary, chosen = nested_cv(designs, data, outer=outer, inner=inner,
                                       bootstrap_draws=bootstrap_draws)
    out = root / 'outputs/modeling/riemannian_v01'
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / 'oof_predictions.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    chosen.to_csv(out / 'chosen_parameters.csv', index=False)
    (out / 'evaluation_info.json').write_text(json.dumps({
        'version': VERSION, 'n_pairs': int(data.pair.nunique()), 'n_trials': len(data),
        'pair_ids': sorted(map(int, data.pair.unique())), 'bands': BANDS,
        'views': list(views), 'rois': rois, 'model_designs': {k: int(v.shape[1]) for k, v in designs.items()},
        'geometry': 'log-Euclidean SPD metric, symmetric matrix logarithm, train-only tangent reference',
        'covariance': 'OAS covariance of concatenated nonoverlap QC-passed continuously bandpassed EEG',
        'target': 'mean subjective Joint Agency score of dyad, 1-7',
        'cv': f'{outer} outer / {inner} inner GroupKFold, group=pair',
        'selection': 'train-only pair-averaged MAE selects ridge alpha AND residual gamma (gamma includes 0)',
        'condition_input': 'Condition-only baseline is included in all residual models as a fixed train-only offset.',
        'warnings': [
            'Common musical drive can create cross-person covariance; this is not proof of neural interaction.',
            'Average referencing and interpolation affect spatial covariance; OAS does not repair bad EEG.',
            'Pooled windows are non-overlapping but epochs share one participant and are not independent trial labels.',
            'ROI regions mix nearby electrodes and discard within-region spatial detail.',
            'This is log-Euclidean Riemannian SPD geometry, not the affine-invariant Riemannian metric.',
            'Repeated architecture/model testing on the same 30 dyads is exploratory, not confirmatory.'
        ]}, ensure_ascii=False, indent=2))
    print('\nRIEMANNIAN VS PLV VS CONDITION (lower MAE is better):')
    print(summary.round(5).to_string(index=False))
    print('\nSaved to:', out)
    print('No preprocessing, connectivity, or previous model files were modified.')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pair', type=int, help='Extract one validated pair (not 02/05)')
    group.add_argument('--all', action='store_true', help='Extract all 30 validated pairs')
    group.add_argument('--evaluate', action='store_true', help='5x4 nested pair-CV from cached matrices')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--force', action='store_true', help='Recompute cached per-pair SPD')
    parser.add_argument('--views', nargs='+', choices=VIEW_NAMES, default=['roi_intra', 'roi_full'])
    parser.add_argument('--outer-folds', type=int, default=5)
    parser.add_argument('--inner-folds', type=int, default=4)
    parser.add_argument('--bootstrap-draws', type=int, default=2000)
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if args.evaluate:
        evaluate(root, tuple(args.views), outer=args.outer_folds, inner=args.inner_folds,
                 bootstrap_draws=args.bootstrap_draws)
    else:
        pairs = DEFAULT_PAIRS if args.all else (args.pair,)
        for pair in pairs:
            extract_pair(root, pair, force=args.force)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
