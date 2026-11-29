"""Find the contact event in a clip: which two players, and on which frame they first touch."""
import warnings
from itertools import combinations

import numpy as np

from . import skeleton as sk
from .smooth import interp_nan

TAU = 0.15       # bodies "touch" when their nearest upper-body keypoints are within 0.15 body heights (~28 cm)
PRE_S = 0.30     # window before contact used for approach velocity
MIN_PRE_S = 0.25


def pair_distance(kp_i, kp_j, which=None):
    """Per-frame minimum distance between two players' upper-body keypoints (or the keypoints in `which`). [T]"""
    which = sk.CONTACT_KP if which is None else which
    a = kp_i[:, which][:, :, None, :]
    b = kp_j[:, which][:, None, :, :]
    d = np.linalg.norm(a - b, axis=-1).reshape(len(kp_i), -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmin(d, axis=1)


def linfit_velocity(x, i0, i1, fps):
    """Least-squares velocity (units/s) of x[i0:i1] ([T,2], NaN allowed). NaN if fewer than 3 valid points."""
    seg = x[max(i0, 0):max(i1, 0)]
    t = np.arange(len(seg)) / fps
    ok = ~np.isnan(seg).any(axis=1)
    if ok.sum() < 3:
        return np.full(2, np.nan)
    return np.polyfit(t[ok], seg[ok], 1)[0]


def find_events(kp, fps, shot=None, tau=TAU, which=None):
    """Rank candidate contact events over all player pairs.

    kp: [N,T,17,2] stabilised keypoints. Returns a list of dicts sorted by score (best first) with keys
    i, j, frame (int onset), t (sub-frame onset, in frames), score, closing, min_dist, duration_s, H.
    `which` picks the keypoints that count as touching (default: the whole upper body, arms included).
    """
    kp = sk.fill(kp, int(0.25 * fps))
    N, T = kp.shape[:2]
    centers = [sk.center(kp[n]) for n in range(N)]
    heights = [sk.body_height(kp[n]) for n in range(N)]
    pre = int(round(PRE_S * fps))
    events = []
    for i, j in combinations(range(N), 2):
        if np.isnan(heights[i]) or np.isnan(heights[j]):
            continue
        H = 0.5 * (heights[i] + heights[j])
        if not 0.5 < heights[i] / heights[j] < 2.0:  # a foreground official and a far player are not in contact
            continue
        d = pair_distance(kp[i], kp[j], which) / H
        if np.all(np.isnan(d)):
            continue
        d = interp_nan(d, max_gap=int(0.15 * fps))
        dm = d.copy()  # 3-frame median: one noisy frame should neither create nor hide a touch
        dm[1:-1] = np.median(np.stack([d[:-2], d[1:-1], d[2:]]), axis=0)
        touch = dm < tau
        gap = int(round(0.15 * fps))
        t = 0
        while t < T:
            if not touch[t]:
                t += 1
                continue
            s = t
            e = t
            while True:  # extend the run, bridging short flicker gaps
                while e + 1 < T and touch[e + 1]:
                    e += 1
                nxt = np.flatnonzero(touch[e + 1:e + 1 + gap])
                if len(nxt) == 0:
                    break
                e = e + 1 + nxt[0]
            t = e + 1
            if e - s + 1 < 2 or s == 0 or np.isnan(d[s - 1]):
                continue
            if shot is not None and shot[max(s - pre, 0)] != shot[min(e, T - 1)]:
                continue
            ci, cj = centers[i] / H, centers[j] / H
            vi, vj = linfit_velocity(ci, s - pre, s, fps), linfit_velocity(cj, s - pre, s, fps)
            n_valid = np.sum(~np.isnan(ci[max(s - pre, 0):s, 0]) & ~np.isnan(cj[max(s - pre, 0):s, 0]))
            if np.isnan(vi).any() or np.isnan(vj).any() or n_valid < MIN_PRE_S * fps * 0.8:
                continue
            n = cj[s] - ci[s]
            if np.isnan(n).any() or np.linalg.norm(n) < 1e-6:
                continue
            n = n / np.linalg.norm(n)
            closing = float((vi - vj) @ n)  # > 0 when the gap between the two centres is shrinking
            frac = (d[s - 1] - tau) / max(d[s - 1] - d[s], 1e-6)
            t_sub = (s - 1) + float(np.clip(frac, 0, 1))
            post = slice(s, min(s + int(0.6 * fps), T))
            sp = [np.nanmax(np.linalg.norm(np.diff(c[post], axis=0), axis=1)) * fps
                  if np.sum(~np.isnan(c[post, 0])) > 3 else 0.0 for c in (ci, cj)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                score = max(closing, 0.0) + 0.25 * float(np.nanmax(sp))
            events.append(dict(i=i, j=j, frame=int(s), t=t_sub, score=float(score), closing=closing,
                               min_dist=float(np.nanmin(d[s:e + 1])), duration_s=(e - s + 1) / fps, H=float(H)))
    return sorted(events, key=lambda ev: -ev["score"])
