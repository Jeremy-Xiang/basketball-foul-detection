"""COCO-17 skeleton helpers. All arrays are float, NaN marks a missing keypoint."""
import numpy as np

NOSE, LEYE, REYE, LEAR, REAR, LSHO, RSHO, LELB, RELB, LWRI, RWRI, LHIP, RHIP, LKNE, RKNE, LANK, RANK = range(17)
LIMBS = [(LSHO, RSHO), (LSHO, LELB), (LELB, LWRI), (RSHO, RELB), (RELB, RWRI), (LSHO, LHIP), (RSHO, RHIP),
         (LHIP, RHIP), (LHIP, LKNE), (LKNE, LANK), (RHIP, RKNE), (RKNE, RANK), (NOSE, LSHO), (NOSE, RSHO)]
TORSO = [LSHO, RSHO, LHIP, RHIP]
# keypoints used for body-to-body distance (feet excluded: feet are close whenever two players stand together)
CONTACT_KP = [NOSE, LSHO, RSHO, LELB, RELB, LWRI, RWRI, LHIP, RHIP, LKNE, RKNE]


def mask_low(kp, sc, thr=0.3):
    """Return a copy of kp with keypoints below the score threshold set to NaN."""
    out = np.array(kp, dtype=float, copy=True)
    out[np.asarray(sc) < thr] = np.nan
    return out


def center(kp, return_mode=False):
    """Torso centre (..., 2), from the best balanced subset of torso keypoints that is visible.

    Preference: all four (mode 0), a diagonal such as left shoulder + right hip (modes 1-2, within ~2% of body
    height of the true centre), then a same-side shoulder + hip (modes 3-4, for players seen side-on). It never
    takes a plain mean of whatever is visible: dropping one shoulder from a 4-point mean shifts the centre by ~7%
    of body height, which reads as a large fake velocity exactly when players occlude each other. Switching
    between subsets still causes a small step, so the mode is exposed and counted as a quality penalty.
    """
    kp = np.asarray(kp, dtype=float)
    ls, rs, lh, rh = (kp[..., i, :] for i in TORSO)
    cands = [(ls + rs + lh + rh) / 4.0, (ls + rh) / 2.0, (rs + lh) / 2.0, (ls + lh) / 2.0, (rs + rh) / 2.0]
    c = np.full(kp.shape[:-2] + (2,), np.nan)
    mode = np.full(kp.shape[:-2], -1)
    for m, cand in enumerate(cands):
        use = np.isnan(c).any(axis=-1) & ~np.isnan(cand).any(axis=-1)
        c = np.where(use[..., None], cand, c)
        mode = np.where(use, m, mode)
    return (c, mode) if return_mode else c


def fill(kp, max_gap):
    """Temporally interpolate each keypoint of [N,T,17,2] tracks across gaps of at most max_gap frames."""
    from .smooth import interp_nan
    out = np.empty_like(np.asarray(kp, dtype=float))
    for n in range(len(kp)):
        out[n] = interp_nan(kp[n].reshape(kp.shape[1], -1), max_gap=max_gap).reshape(kp[n].shape)
    return out


def bbox(kp):
    """(x0, y0, x1, y1) over visible keypoints for one person; NaNs if nothing is visible."""
    kp = np.asarray(kp, dtype=float)
    if np.all(np.isnan(kp[:, 0])):
        return np.full(4, np.nan)
    return np.array([np.nanmin(kp[:, 0]), np.nanmin(kp[:, 1]), np.nanmax(kp[:, 0]), np.nanmax(kp[:, 1])])


def body_height(kp_track):
    """Body-height unit in pixels for a track [T,17,2]: 90th percentile of the per-frame keypoint extent.

    The extent is the larger bbox side, so a player who is horizontal on the floor still measures ~1 body height.
    """
    kp_track = np.asarray(kp_track, dtype=float)
    ext = []
    for k in kp_track:
        b = bbox(k)
        if not np.isnan(b[0]) and np.sum(~np.isnan(k[:, 0])) >= 8:
            ext.append(max(b[2] - b[0], b[3] - b[1]))
    if not ext:
        return np.nan
    return float(np.percentile(ext, 90))
