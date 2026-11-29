"""Trajectory smoothing and differentiation that tolerates gaps."""
import numpy as np
from scipy.signal import savgol_filter


def interp_nan(x, max_gap=None):
    """Linearly interpolate NaNs along axis 0 of a [T] or [T,D] array. Gaps longer than max_gap stay NaN."""
    x = np.array(x, dtype=float, copy=True)
    flat = x.reshape(len(x), -1)
    t = np.arange(len(x))
    for d in range(flat.shape[1]):
        col = flat[:, d]
        ok = ~np.isnan(col)
        if ok.sum() < 2:
            continue
        filled = np.interp(t, t[ok], col[ok])
        first, last = t[ok][0], t[ok][-1]
        filled[:first] = np.nan
        filled[last + 1:] = np.nan
        if max_gap is not None:
            bad = ~ok
            i = 0
            while i < len(col):
                if bad[i]:
                    j = i
                    while j < len(col) and bad[j]:
                        j += 1
                    if j - i > max_gap:
                        filled[i:j] = np.nan
                    i = j
                else:
                    i += 1
        flat[:, d] = filled
    return flat.reshape(x.shape)


def _window(fps, seconds, n):
    w = int(round(fps * seconds)) | 1
    w = max(w, 5)
    if w > n:
        w = n if n % 2 == 1 else n - 1
    return w


def smooth_deriv(x, fps, seconds=0.2, max_gap_s=0.25):
    """Savitzky-Golay position, velocity and acceleration for [T,D] data.

    Returns (pos, vel, acc) in units, units/s, units/s^2. Frames that are NaN after gap filling stay NaN.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    filled = interp_nan(x, max_gap=int(round(max_gap_s * fps)))
    pos = np.full_like(filled, np.nan)
    vel = np.full_like(filled, np.nan)
    acc = np.full_like(filled, np.nan)
    ok = ~np.isnan(filled).any(axis=-1) if filled.ndim > 1 else ~np.isnan(filled)
    i = 0
    while i < n:  # process each contiguous valid run separately
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        seg = filled[i:j]
        w = _window(fps, seconds, len(seg))
        if w >= 5:
            pos[i:j] = savgol_filter(seg, w, 2, axis=0)
            vel[i:j] = savgol_filter(seg, w, 2, deriv=1, delta=1.0 / fps, axis=0)
            acc[i:j] = savgol_filter(seg, w, 2, deriv=2, delta=1.0 / fps, axis=0)
        i = j
    return pos, vel, acc
