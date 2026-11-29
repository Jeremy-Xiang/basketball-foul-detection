"""Repairs for edited footage (teaching sequences, highlight packages), applied to saved tracks.

League teaching clips are not raw broadcast. A typical one plays the action live, FREEZES for a second or two just
before the contact while a graphic circles the players, resumes, and then replays the play from other angles in
slow motion. Three things go wrong if that is ignored:

  * a freeze reads as everyone standing still, which destroys any velocity estimate that spans it;
  * the freeze graphic can trip the shot-cut detector (resetting tracks and the camera chain) or hide the players
    long enough for their tracks to die, so the same player has one identity before the freeze and another after;
  * the replays are slow motion, so timing measured on them is stretched.

`repair` removes frozen frames, re-joins tracks and the camera chain across freezes and false cuts, and returns the
time of the first freeze. That freeze is the editor pointing at the play: the contact follows it almost at once.
"""
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import skeleton as sk
from . import stabilize as stab


def person_extent(raw):
    """Larger bbox side of each person in each frame, [N,T]; NaN where fewer than 8 keypoints are visible."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        w = np.nanmax(raw[..., 0], -1) - np.nanmin(raw[..., 0], -1)
        h = np.nanmax(raw[..., 1], -1) - np.nanmin(raw[..., 1], -1)
    return np.where((~np.isnan(raw[..., 0])).sum(-1) >= 8, np.maximum(w, h), np.nan)


def frozen_frames(tr):
    """Boolean [T]: frame t shows the same picture as frame t-1 (no person moved and the camera did not move)."""
    raw, cam = tr["raw"], tr["cam"]
    T = raw.shape[1]
    ext, c = person_extent(raw), sk.center(raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        step = np.linalg.norm(np.diff(c, axis=1), axis=-1) / ext[:, 1:]
        med = np.nanmedian(step, axis=0)
    n = (~np.isnan(step)).sum(0)
    shift = np.array([np.linalg.norm((np.linalg.inv(cam[t - 1]) @ cam[t])[:2, 2]) for t in range(1, T)])
    out = np.zeros(T, bool)
    out[1:] = ((med < 0.004) | (n == 0)) & (shift < 0.5)
    return out


def _runs(mask, min_len):
    out, t, T = [], 0, len(mask)
    while t < T:
        if mask[t]:
            s = t
            while t < T and mask[t]:
                t += 1
            if t - s >= min_len:
                out.append((s, t))
        else:
            t += 1
    return out


def _stitch(raw, j, reach=4, tol=0.2):
    """Match tracks that end just before frame j with tracks that begin at or just after it, by image position.

    Returns (pairs [(old, new)], n_ending, n_starting). Position is compared in raw image coordinates, so a real
    change of camera matches nothing while a freeze or a false cut matches nearly everything.
    """
    N, T = raw.shape[:2]
    seen = ~np.isnan(raw[..., 0]).all(-1)
    first = np.array([np.flatnonzero(s)[0] if s.any() else T for s in seen])
    last = np.array([np.flatnonzero(s)[-1] if s.any() else -1 for s in seen])
    ending = [n for n in range(N) if j - reach <= last[n] < j]
    starting = [n for n in range(N) if j <= first[n] < j + reach]
    if not ending or not starting:
        return [], len(ending), len(starting)
    ext = person_extent(raw)
    C = np.full((len(ending), len(starting)), 1e6)
    for a, e in enumerate(ending):
        ce, se = sk.center(raw[e, last[e]]), ext[e, last[e]]
        for b, s in enumerate(starting):
            cs = sk.center(raw[s, first[s]])
            if not (np.isnan(ce).any() or np.isnan(cs).any() or np.isnan(se)):
                d = np.linalg.norm(ce - cs) / se
                if d < tol:
                    C[a, b] = d
    pairs = [(ending[a], starting[b]) for a, b in zip(*linear_sum_assignment(C)) if C[a, b] < 1e5]
    return pairs, len(ending), len(starting)


def repair(tr, min_freeze_s=0.3):
    """Return (repaired track dict, info). info: freeze_frame (index in the repaired clip, or None), n_frozen,
    n_stitched, slowmo [T] (share of duplicated frames nearby), keep (original frame index of each kept frame)."""
    fps = float(tr["fps"])
    T = tr["raw"].shape[1]
    fz = frozen_frames(tr)
    runs = _runs(fz, int(round(min_freeze_s * fps)))
    drop = np.zeros(T, bool)
    for s, e in runs:
        drop[s:e] = True
    keep = np.flatnonzero(~drop)
    raw, sc = tr["raw"][:, keep].copy(), tr["sc"][:, keep].copy()
    shot, inl, cam = tr["shot"][keep].copy(), tr["inlier"][keep].copy(), tr["cam"][keep].copy()
    # duplicated single frames are how slow motion is made; their local density marks replays
    dup = (fz & ~drop)[keep].astype(float)
    k = max(int(fps), 3)
    slowmo = np.convolve(dup, np.ones(k) / k, mode="same")

    # junctions: where a freeze was cut out, and where the cut detector fired
    junctions = sorted({int(np.searchsorted(keep, s)) for s, _ in runs} | {int(t) for t in np.flatnonzero(np.diff(shot) != 0) + 1})
    junctions = [j for j in junctions if 0 < j < len(keep)]
    freeze_frame = int(np.searchsorted(keep, runs[0][0])) if runs else None
    n_st = 0
    real_cut = np.zeros(len(keep), bool)
    for j in junctions:
        pairs, n_end, n_start = _stitch(raw, j)
        seen = ~np.isnan(raw[..., 0]).all(-1)
        through = int((seen[:, max(j - 3, 0):j].any(1) & seen[:, j:j + 3].any(1)).sum())  # tracks that never broke
        same_view = through >= 2 or (len(pairs) >= 2 and len(pairs) >= 0.6 * max(n_end, n_start))
        if not same_view:
            real_cut[j] = True
            continue
        for old, new in pairs:  # one player, two identities: fold the later track into the earlier one
            m = ~np.isnan(raw[new, :, :, 0]).all(-1)
            raw[old, m], sc[old, m] = raw[new, m], sc[new, m]
            raw[new], sc[new] = np.nan, 0.0
            n_st += 1
    # rebuild shots and the camera chain so stabilised coordinates run continuously through false cuts
    new_shot = np.cumsum(real_cut)
    step = [np.eye(3)] + [np.linalg.inv(cam[t - 1]) @ cam[t] for t in range(1, len(keep))]
    was_reset = np.zeros(len(keep), bool)
    was_reset[1:] = np.diff(shot) != 0
    chain = np.empty_like(cam)
    acc = np.eye(3)
    for t in range(len(keep)):
        if real_cut[t]:
            acc = np.eye(3)
        elif t > 0 and not was_reset[t]:
            acc = acc @ step[t]   # a reset at a false cut carries no motion information: hold the chain
        chain[t] = acc
    alive = ~np.isnan(raw[..., 0]).all(-1).all(-1)
    raw, sc = raw[alive], sc[alive]
    col = tr["col"][alive] if "col" in tr else None
    kp = np.stack([np.stack([stab.apply(chain[t], raw[n, t]) for t in range(len(keep))]) for n in range(len(raw))]) \
        if len(raw) else raw
    out = dict(kp=kp, raw=raw, sc=sc, fps=fps, shot=new_shot, inlier=inl, cam=chain)
    if col is not None:
        out["col"] = col
    return out, dict(freeze_frame=freeze_frame, n_frozen=int(drop.sum()), n_stitched=n_st, slowmo=slowmo, keep=keep,
                     n_real_cuts=int(real_cut.sum()))


WINDOW_S = (-0.2, 1.3)   # the contact is looked for from just before the freeze to 1.3 s of play after it
MIN_CLOSING = 0.3        # body heights / s: the two players must be closing on each other
SAME_TEAM = 20.0         # Lab distance between two torsos below which they are taken to be teammates

# Fallback used only when the strict rule finds nothing. About half the clips fail the strict rule: the editors
# sometimes freeze a moment after the first touch, slow grabs and holds close at well under 0.3 body heights / s,
# and torso colour is a noisy team label. These numbers were chosen from the reasons clips were rejected, before
# looking at how the recovered clips were ruled.
RELAXED = dict(window=(-0.5, 1.3), closing=0.1, same_team=10.0)


def _opponents(r, e, thr=SAME_TEAM):
    """False only when both jersey colours are known and nearly identical. Contact between teammates (a screen
    brushing the ball handler, two defenders converging) is not what a foul clip is about."""
    if "col" not in r:
        return True
    a, b = r["col"][e["i"]], r["col"][e["j"]]
    return bool(np.isnan(a).any() or np.isnan(b).any() or np.linalg.norm(a - b) >= thr)


def pick_event(r, info, events, relaxed=False):
    """Choose the contact event the clip is about. Returns (event or None, how).

    With a freeze: the earliest plausible contact in the window after it. Plausible means the two players were
    actually closing on each other, both are full-size players and not people in the stands, and the event is not
    dwarfed by another in the same window. Without a freeze: the best-scoring event in the first shot, before any
    slow motion starts.
    """
    fps = r["fps"]
    ext = person_extent(r["raw"])
    ff = info["freeze_frame"]
    win, min_c, team = (RELAXED["window"], RELAXED["closing"], RELAXED["same_team"]) if relaxed \
        else (WINDOW_S, MIN_CLOSING, SAME_TEAM)
    if ff is not None:
        lo, hi = ff + win[0] * fps, ff + win[1] * fps
        a, b = max(int(lo), 0), min(int(hi) + 1, ext.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sizes = np.sort(np.nanmedian(ext[:, a:b], axis=1))
        sizes = sizes[~np.isnan(sizes)]
        player = np.median(sizes[-6:]) if len(sizes) else np.nan
        cand = [e for e in events if lo <= e["frame"] <= hi and e["closing"] >= min_c
                and (np.isnan(player) or e["H"] >= 0.6 * player) and _opponents(r, e, team)]
        if not cand:
            return None, "freeze_no_contact"
        best = max(e["score"] for e in cand)
        cand = [e for e in cand if e["score"] >= 0.5 * best]
        return min(cand, key=lambda e: e["frame"]), "after_freeze"
    slow = np.flatnonzero(info["slowmo"] > 0.05)
    limit = slow[0] if len(slow) else len(info["slowmo"])
    cand = [e for e in events if r["shot"][e["frame"]] == 0 and e["frame"] < limit and e["closing"] >= min_c
            and _opponents(r, e, team)]
    return (max(cand, key=lambda e: e["score"]), "no_freeze_best") if cand else (None, "no_contact")
