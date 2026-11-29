"""Compact store for repaired pose tracks, so the analysis can be rerun without the videos or a GPU.

`save` keeps the part of a repaired clip (see edited.repair) around the freeze: 2.5 s before to 3.5 s after, or the
first 8 s when there is no freeze. Pixel coordinates are stored as int16 sixteenths of a pixel. 200 clips fit in
about 16 MB. `load` gives back the same (tracks, info) pair that edited.repair returns.
"""
import numpy as np

from . import stabilize as stab

NAN16 = -32768


def save(path, r, info):
    fps, ff = r["fps"], info["freeze_frame"]
    a, b = (max(int(ff - 2.5 * fps), 0), int(ff + 3.5 * fps)) if ff is not None else (0, int(8 * fps))
    b = min(b, r["raw"].shape[1])
    raw, sc = r["raw"][:, a:b], r["sc"][:, a:b]
    keep = (~np.isnan(raw[..., 0]).all(-1)).sum(1) >= 8
    raw, sc = raw[keep], sc[keep]
    q = np.where(np.isnan(raw), NAN16, np.clip(np.round(raw * 16), -32767, 32767)).astype(np.int16)
    np.savez_compressed(path, raw=q, sc=(sc * 255).astype(np.uint8), cam=r["cam"][a:b].astype(np.float32),
                        shot=r["shot"][a:b].astype(np.int16),
                        col=(r["col"][keep] if "col" in r else np.zeros((0, 3))).astype(np.float32), fps=fps,
                        ff=-1 if ff is None else ff - a, slowmo=info["slowmo"][a:b].astype(np.float32),
                        inlier=r["inlier"][a:b].astype(np.float32), orig=info["keep"][a:b].astype(np.int32))


def load(path):
    z = np.load(path)
    q = z["raw"]
    raw = np.where(q == NAN16, np.nan, q.astype(float) / 16.0)
    sc = z["sc"].astype(float) / 255.0
    cam = z["cam"].astype(float)
    N, T = raw.shape[:2]
    kp = np.stack([np.stack([stab.apply(cam[t], raw[n, t]) for t in range(T)]) for n in range(N)]) if N else raw
    r = dict(kp=kp, raw=raw, sc=sc, fps=float(z["fps"]), shot=z["shot"].astype(int), inlier=z["inlier"].astype(float),
             cam=cam)
    if len(z["col"]) == N and N:
        r["col"] = z["col"].astype(float)
    ff = int(z["ff"])
    info = dict(freeze_frame=None if ff < 0 else ff, slowmo=z["slowmo"].astype(float), keep=z["orig"].astype(int),
                n_frozen=-1, n_stitched=-1, n_real_cuts=int(r["shot"].max()) if T else 0)
    return r, info
