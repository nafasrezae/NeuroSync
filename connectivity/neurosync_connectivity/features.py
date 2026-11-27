"""Interpretable summaries and per-electrode strengths from multilayer graphs."""
from __future__ import annotations
import numpy as np


def region(ch):
    """Coarse scalp region, based only on standard electrode names."""
    c = ch.upper()
    if c.startswith(('FP', 'AF', 'F')):  # Includes FC sites
        return 'frontal'
    if c.startswith(('CP', 'P', 'PO')):
        return 'parietal'
    if c.startswith('C'):
        return 'central'
    if c.startswith('T'):
        return 'temporal'
    if c.startswith('O'):
        return 'occipital'
    return 'other'


def node_strengths(matrix: np.ndarray, n_per_brain: int) -> np.ndarray:
    """Return [2*n,2]: per-node mean within-brain and between-brain edge.

    No self-connections. Interbrain across 27 sites is preserved, including
    homologous sites across different people.
    """
    g = np.asarray(matrix, dtype=np.float64)
    n = n_per_brain
    if g.shape != (2*n, 2*n):
        raise ValueError(f'Graph dimension mismatch: {g.shape}')
    a = g[:n, :n]
    b = g[n:, n:]
    ab = g[:n, n:]
    intra_a = a.sum(1) / max(n-1, 1)
    intra_b = b.sum(1) / max(n-1, 1)
    inter_a = ab.mean(1)
    inter_b = ab.mean(0)
    return np.stack((np.r_[intra_a, intra_b], np.r_[inter_a, inter_b]), axis=-1).astype(np.float32)


def _summary(stats, prefix, values):
    vals = np.asarray(values, dtype=float).ravel()
    if len(vals) == 0 or not np.isfinite(vals).all():
        for k in ('mean', 'std', 'p90'):
            stats[f'{prefix}_{k}'] = float('nan')
        return
    stats[f'{prefix}_mean'] = float(vals.mean())
    stats[f'{prefix}_std'] = float(vals.std())
    stats[f'{prefix}_p90'] = float(np.quantile(vals, .90))


def graph_features(matrix: np.ndarray, canonical_names: list[str], prefix: str) -> dict:
    """Feature dict for one band and one nonnegative adjacency matrix."""
    n = len(canonical_names)
    g = np.asarray(matrix)
    if g.shape != (2*n, 2*n):
        raise ValueError(f'Expected {2*n}x{2*n} adjacency; got {g.shape}')
    feat = {}
    a, b, ab = g[:n,:n], g[n:,n:], g[:n,n:]
    tri = np.triu_indices(n, k=1)
    _summary(feat, f'{prefix}_intra_A', a[tri])
    _summary(feat, f'{prefix}_intra_B', b[tri])
    _summary(feat, f'{prefix}_inter_AB', ab)
    _summary(feat, f'{prefix}_inter_homologous', np.diag(ab))
    feat[f'{prefix}_intra_mean_both'] = float((a[tri].mean() + b[tri].mean())/2)
    feat[f'{prefix}_inter_minus_intra'] = float(ab.mean() - feat[f'{prefix}_intra_mean_both'])
    reg = np.array([region(c) for c in canonical_names])
    f = (reg == 'frontal')
    p = (reg == 'parietal')
    # Preserve orientation A frontal -> B parietal AND A parietal -> B frontal
    for name, left, right in (
        ('F_F', f, f), ('F_P', f, p), ('P_F', p, f), ('P_P', p, p),
    ):
        edges = ab[np.ix_(left, right)]
        feat[f'{prefix}_inter_{name}_mean'] = float(edges.mean()) if edges.size else float('nan')
    return feat
