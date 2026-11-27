"""Numerical kernels for continuous-signal PLV and per-trial spectral wPLI.

All data are scalp EEG, ordered A(27), B(27). Matrix diagonals are deliberately
zero for adjacency outputs (not the theoretical self-PLV, which is 1).
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.signal.windows import dpss
from scipy.fft import rfft, rfftfreq


def continuous_analytic(signals: np.ndarray, fs: float, band, order=4) -> np.ndarray:
    """Zero-phase bandpass then Hilbert on continuous signals, NOT 4-s crops.

    Filtering/Hilbert on a continuous signal reduces individual-window edge
    artifacts; effects close to beginning/end of full recording still remain.
    """
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite continuous EEG shaped [channels, samples]')
    lo, hi = map(float, band)
    if not (0 < lo < hi < fs / 2):
        raise ValueError(f'Invalid frequency band {band} for fs={fs}')
    sos = butter(order, (lo, hi), btype='bandpass', fs=fs, output='sos')
    y = sosfiltfilt(sos, x, axis=-1).astype(np.float32, copy=False)
    z = hilbert(y, axis=-1).astype(np.complex64, copy=False)
    if not np.isfinite(z).all():
        raise ValueError('Analytic EEG contains nonfinite samples')
    return z


def plv_adjacency(analytic_window: np.ndarray, phase_decimation=2) -> np.ndarray:
    """Mean over *samples* of exp(j*(phase_i-phase_j)), magnitude [0,1]."""
    if phase_decimation < 1:
        raise ValueError('phase_decimation must be >= 1')
    z = np.asarray(analytic_window)[:, ::int(phase_decimation)]
    if z.ndim != 2 or z.shape[1] < 20 or not np.isfinite(z).all():
        raise ValueError('Invalid analytic EEG window')
    mag = np.abs(z)
    # Extremely low-amplitude channels should be inspected during EEG QC.
    u = z / np.maximum(mag, 1e-14)
    m = np.abs((u @ u.conj().T) / u.shape[1]).astype(np.float32)
    m = np.clip((m + m.T) * .5, 0., 1.)
    np.fill_diagonal(m, 0.)
    return m


def greedy_nonoverlap_indices(starts, duration_s: float, atol=1e-6):
    """Indices for nonoverlapping epochs, preserving chronological order.

    Avoids treating the original 4-s windows with 2-s stride as independent
    observations when forming spectral wPLI estimates.
    """
    starts = np.asarray(starts, dtype=float)
    if np.any(~np.isfinite(starts)):
        raise ValueError('Nonfinite window start time')
    if not np.all(np.diff(starts) >= -atol):
        raise ValueError('Starts must be sorted')
    selected = []
    last_end = -np.inf
    for idx, start in enumerate(starts):
        if start + atol >= last_end:
            selected.append(idx)
            last_end = start + duration_s
    return selected


def multitaper_band_wpli(windows: np.ndarray, fs: float, bands: list,
                         nw=2.5, n_tapers=4, min_windows=2,
                         max_freq_chunk=16):
    """Trial-level wPLI & signed debiased squared wPLI from tapered spectra.

    `windows`: temporally NONOVERLAPPING windows, [n_windows, n_nodes, time].
    Each taper * window yields a spectral observation. For each FFT frequency,
    wPLI = |sum(Im(CSD))| / sum(|Im(CSD)|), followed by averaging over the band.
    Debiased squared estimator follows Vinck et al. (2011):
        ((sum I)^2 - sum(I^2)) / ((sum |I|)^2 - sum(I^2))
    It can be negative. It is NOT a nonnegative graph weight and must not be
    silently truncated or square-rooted. Missing estimates become NaN.
    Both metrics are exploratory with few windows or only a few 1-4 Hz cycles.
    """
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError('Expected [nonoverlap_windows, channels, samples]')
    nwin, n, ntime = x.shape
    nband = len(bands)
    wpli = np.full((nband, n, n), np.nan, dtype=np.float32)
    deb = np.full_like(wpli, np.nan)
    if nwin < min_windows:
        return wpli, deb, nwin * n_tapers
    if ntime < 4 or not np.isfinite(x).all():
        raise ValueError('Nonfinite or too short wPLI windows')
    tapers = dpss(ntime, nw, Kmax=n_tapers, sym=False).astype(np.float32)
    if tapers.shape[0] != n_tapers:
        raise RuntimeError('DPSS taper count mismatch')
    # [window, taper, channel, sample] -> [observation, channel, frequency]
    tapered = x[:, None, :, :] * tapers[None, :, None, :]
    spec = rfft(tapered, axis=-1).reshape(nwin * n_tapers, n, -1)
    freq = rfftfreq(ntime, 1.0 / fs)
    for b, band in enumerate(bands):
        lo, hi = band
        # Left-closed/right-open so adjacent bands share no bins.
        idx = np.flatnonzero((freq >= lo) & (freq < hi))
        if len(idx) == 0:
            raise ValueError(f'No FFT bins in {band} Hz')
        sums_w = np.zeros((n, n), dtype=np.float64)
        sums_d = np.zeros((n, n), dtype=np.float64)
        seen = 0
        for offset in range(0, len(idx), max_freq_chunk):
            chosen = idx[offset:offset + max_freq_chunk]
            s = spec[:, :, chosen]  # [observations, channel, frequency]
            cross = s[:, :, None, :] * s[:, None, :, :].conj()
            imaginary = np.imag(cross)
            i_sum = np.sum(imaginary, axis=0, dtype=np.float64)
            abs_sum = np.sum(np.abs(imaginary), axis=0, dtype=np.float64)
            sq_sum = np.sum(imaginary.astype(np.float64)**2, axis=0)
            # Complex FFT rounding creates a tiny imaginary part even when
            # channels are identical. Scale tolerance to cross-power rather
            # than using only an absolute threshold in arbitrary FFT units.
            cross_power = np.sum(np.abs(cross), axis=0, dtype=np.float64)
            tol = 1e-6 * cross_power
            normal = np.divide(np.abs(i_sum), abs_sum,
                               out=np.zeros_like(i_sum), where=abs_sum > tol)
            numerator = i_sum**2 - sq_sum
            denominator = abs_sum**2 - sq_sum
            sq_debiased = np.divide(numerator, denominator,
                                   out=np.zeros_like(numerator),
                                   where=denominator > tol**2)
            sums_w += normal.sum(axis=-1)
            sums_d += sq_debiased.sum(axis=-1)
            seen += len(chosen)
        w = sums_w / seen
        d = sums_d / seen
        wpli[b] = np.clip((w + w.T) * .5, 0., 1.).astype(np.float32)
        deb[b] = ((d + d.T) * .5).astype(np.float32)
        np.fill_diagonal(wpli[b], 0.)
        np.fill_diagonal(deb[b], 0.)
    return wpli, deb, nwin * n_tapers
