"""The four kinematic features, all computed without metric calibration.

Lengths are in body heights (each pair is normalised by its own pixel height), times are in seconds, and the
remaining quantities are ratios, signs and angles. Nothing here needs a court homography or 3D pose.

Roles: the *reactor* is the player whose motion departs most from his own pre-contact trajectory after the touch
(the player who "goes flying"); the *other* is his counterpart. Whether the reactor is on offence or defence is a
label-side question and is not assumed here.
"""
import warnings

import numpy as np

from . import skeleton as sk
from .contact import linfit_velocity
from .smooth import interp_nan

EPS = 1e-6
WIN_S = (0.70, 0.50)     # trajectory window around contact used for the hinge fit: [t_c-0.70, t_c+0.50]
SEARCH_S = (0.25, 0.45)  # the velocity change may sit anywhere in [t_c-0.25, t_c+0.45]


def hinge_fit(x, t_c, fps):
    """Fit x(t) = x0 + v*t + dv*max(t - t0, 0): constant velocity with one change of velocity at t0.

    This is the reaction model. A player hit at t0 keeps his own velocity until then and a different one after;
    t0 is found by grid search (quarter-frame steps) with closed-form least squares at each candidate. Using the
    whole window instead of thresholding an acceleration signal makes the estimate robust to pose jitter, and
    when the real change takes ~0.1 s the fitted t0 lands at its midpoint.

    x: [T,2] trajectory (NaN allowed), t_c: contact time in frames. Returns dict(t0 [frames], v, dv, gain, n) or
    None when there is not enough data. gain = 1 - SSE_hinge / SSE_line, in [0, 1].
    """
    T = len(x)
    a = max(int(np.floor(t_c - WIN_S[0] * fps)), 0)
    b = min(int(np.ceil(t_c + WIN_S[1] * fps)) + 1, T)
    idx = np.arange(a, b)
    ok = ~np.isnan(x[a:b]).any(axis=1)
    idx, y = idx[ok], x[a:b][ok]
    tau = (idx - t_c) / fps
    if len(idx) < 8 or np.sum(tau < -0.05) < 4 or np.sum(tau > 0.05) < 3:
        return None
    A0 = np.stack([np.ones_like(tau), tau], 1)
    sse0 = float(np.sum((y - A0 @ np.linalg.lstsq(A0, y, rcond=None)[0]) ** 2))
    best = None
    for t0 in np.arange(-SEARCH_S[0], SEARCH_S[1] + 1e-9, 0.25 / fps):
        h = np.clip(tau - t0, 0, None)
        if np.sum(tau < t0) < 3 or np.sum(h > 0) < 3:
            continue
        A = np.stack([np.ones_like(tau), tau, h], 1)
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        sse = float(np.sum((y - A @ coef) ** 2))
        if best is None or sse < best[0]:
            best = (sse, t0, coef)
    if best is None:
        return None
    sse, t0, coef = best
    return dict(t0=t_c + t0 * fps, v=coef[1], dv=coef[2], gain=1.0 - sse / max(sse0, 1e-12), n=int(len(idx)))


def compute(tr, ev, fps=None):
    """Feature dict for one contact event `ev` (from contact.find_events) on track dict `tr` (from pose.extract)."""
    fps = float(fps or tr["fps"])
    sc = tr["sc"]
    kp = sk.fill(tr["kp"], int(0.25 * float(fps or tr["fps"])))
    T = kp.shape[1]
    H = ev["H"]
    t_c = ev["t"]
    i_c = min(int(round(t_c)), T - 1)
    gap = int(0.25 * fps)
    raw_c = {n: sk.center(kp[n]) / H for n in (ev["i"], ev["j"])}
    cen = {n: interp_nan(c, max_gap=gap) for n, c in raw_c.items()}
    f = dict(contact_frame=ev["frame"], contact_time_s=t_c / fps, min_dist=ev["min_dist"],
             contact_dur_s=ev["duration_s"], body_px=H, n_tracks=int(kp.shape[0]))

    fit = {n: hinge_fit(raw_c[n], t_c, fps) for n in cen}
    size = {n: (float(np.linalg.norm(fit[n]["dv"])) if fit[n] else -1.0) for n in cen}
    r = max(size, key=size.get)
    o = ev["j"] if r == ev["i"] else ev["i"]
    f["reactor_track"], f["other_track"] = int(r), int(o)
    f["reactor_dv"], f["other_dv"] = size[r], size[o]
    pre = int(round(0.30 * fps))
    nan_out = dict(closing=np.nan, initiator_index=np.nan, latency_ms=np.nan, mag_ratio=np.nan, dir_cos=np.nan,
                   reaction_gain=np.nan)
    f.update(nan_out)
    n = cen[r][i_c] - cen[o][i_c]  # direction contact pushes the reactor: from the other player toward him
    if fit[r] is not None and not np.isnan(n).any():
        # approach velocities are measured before whichever comes first, the touch or the player's own reaction,
        # so an early reaction cannot leak into the estimate of who was closing the gap
        end = {m: int(np.floor(min(t_c, fit[m]["t0"] if fit[m] else t_c))) for m in (r, o)}
        v_r = linfit_velocity(cen[r], end[r] - pre, end[r] + 1, fps)
        v_o = linfit_velocity(cen[o], end[o] - pre, end[o] + 1, fps)
        if not (np.isnan(v_r).any() or np.isnan(v_o).any()):
            n = n / (np.linalg.norm(n) + EPS)
            app_o = float(v_o @ n)     # other moving toward the reactor
            app_r = float(-(v_r @ n))  # reactor moving toward the other
            closing = app_o + app_r
            dv = fit[r]["dv"]
            f.update(approach_reactor=app_r, approach_other=app_o, closing=closing,
                     # +1: the reactor did all the closing (he moved into the contact). -1: the other player did.
                     initiator_index=(app_r - app_o) / (abs(app_r) + abs(app_o) + EPS),
                     # time of the reactor's velocity change relative to first touch; negative = it came first
                     latency_ms=(fit[r]["t0"] - t_c) / fps * 1000.0,
                     # a collision cannot hand the reactor more speed than the closing speed present at impact
                     mag_ratio=float(np.clip(np.linalg.norm(dv) / max(abs(closing), 0.05), 0, 20)),
                     dir_cos=float(dv @ n / (np.linalg.norm(dv) + EPS)),
                     reaction_gain=float(fit[r]["gain"]))

    # secondary descriptors of the fall
    w1 = slice(i_c, min(i_c + int(1.0 * fps), T))
    y = cen[r][w1, 1]
    f["fall_drop"] = float(np.nanmax(y) - cen[r][i_c, 1]) if np.any(~np.isnan(y)) and not np.isnan(cen[r][i_c, 1]) else np.nan
    k = kp[r]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        axis = np.nanmean(k[:, [sk.LSHO, sk.RSHO]], axis=1) - np.nanmean(k[:, [sk.LHIP, sk.RHIP]], axis=1)
    ang = np.degrees(np.arctan2(axis[:, 0], -axis[:, 1]))
    a1 = ang[w1]
    f["tilt_change_deg"] = float(np.nanmax(np.abs(a1 - ang[i_c]))) if not np.isnan(ang[i_c]) and np.any(~np.isnan(a1)) else np.nan
    head = interp_nan(k[:, sk.NOSE] / H, max_gap=gap) - cen[r]
    hs = np.linalg.norm(np.diff(head[w1], axis=0), axis=1) * fps
    f["head_whip"] = float(np.nanpercentile(hs, 90)) if np.sum(~np.isnan(hs)) > 3 else np.nan
    f.update(limb_features(k / H, cen[r], i_c, fps))

    # measurement quality, used for abstention
    w = slice(max(i_c - pre, 0), min(i_c + int(0.4 * fps) + 1, T))
    conf = float(np.mean([sc[m][w][:, sk.CONTACT_KP].mean() for m in (r, o)]))
    seen = {m: (sc[m][:, sk.TORSO] > 0).sum(axis=1) >= 2 for m in (r, o)}
    vis = float(np.mean(seen[r][w] & seen[o][w]))
    inl = float(np.mean(tr["inlier"][w])) if "inlier" in tr else 1.0
    fit_ok = not np.isnan(f["initiator_index"])
    modes = [sk.center(kp[m], return_mode=True)[1][w] for m in (r, o)]
    switches = int(sum(np.sum((np.diff(md) != 0) & (md[1:] >= 0) & (md[:-1] >= 0)) for md in modes))
    f.update(q_conf=conf, q_visible=vis, q_camera=inl, q_fit=float(fit_ok), q_switches=switches,
             quality=float(conf * vis * np.clip(inl / 0.5, 0, 1) * fit_ok * 0.7 ** switches))
    f["measurable"] = bool(fit_ok and vis >= 0.7 and conf >= 0.35)
    return f


def _rel_speed(p, ref, sl, fps):
    """90th percentile speed of point track p [T,2] relative to ref [T,2] over slice sl; NaN if too few frames."""
    v = np.linalg.norm(np.diff((p - ref)[sl], axis=0), axis=1) * fps
    return float(np.nanpercentile(v, 90)) if np.sum(~np.isnan(v)) > 3 else np.nan


def limb_features(k, c, i_c, fps):
    """What the head and hands of the reactor do, measured relative to his own torso so that being knocked across
    the floor does not count. k: [T,17,2] keypoints in body heights, c: [T,2] torso centre, i_c: contact frame.

    head_snap  speed of the head relative to the torso in the 0.6 s after contact, minus the 0.4 s before
    arm_fling  the same for the faster wrist
    arms_up    how much higher the higher wrist gets (relative to the shoulders) after contact than before

    The idea: a body that is hit moves as one piece first. A sold contact shows up as a head thrown back and arms
    thrown out while the torso has barely changed speed.
    """
    T = len(k)
    gap = int(0.25 * fps)
    pre, post = slice(max(i_c - int(0.4 * fps), 0), i_c + 1), slice(i_c, min(i_c + int(0.6 * fps) + 1, T))
    out = dict(head_snap=np.nan, arm_fling=np.nan, arms_up=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        head = interp_nan(np.nanmean(k[:, [sk.NOSE, sk.LEYE, sk.REYE, sk.LEAR, sk.REAR]], axis=1), max_gap=gap)
        out["head_snap"] = _rel_speed(head, c, post, fps) - _rel_speed(head, c, pre, fps)
        fl, up = [], []
        sho_y = np.nanmean(k[:, [sk.LSHO, sk.RSHO], 1], axis=1)
        for w in (sk.LWRI, sk.RWRI):
            p = interp_nan(k[:, w], max_gap=gap)
            fl.append(_rel_speed(p, c, post, fps) - _rel_speed(p, c, pre, fps))
            h = sho_y - p[:, 1]   # image y points down, so this is height above the shoulders
            if np.any(~np.isnan(h[post])) and np.any(~np.isnan(h[pre])):
                up.append(float(np.nanmax(h[post]) - np.nanmedian(h[pre])))
        if not np.all(np.isnan(fl)):
            out["arm_fling"] = float(np.nanmax(fl))
        if up:
            out["arms_up"] = float(max(up))
    return out


FEATURES = ["initiator_index", "latency_ms", "mag_ratio", "dir_cos"]
EXTRA = ["closing", "fall_drop", "tilt_change_deg", "head_whip", "min_dist", "contact_dur_s"]
LIMB = ["head_snap", "arm_fling", "arms_up"]


def analyse(tr, top=1, first_shot=False):
    """Find the best contact event(s) in a raw broadcast track dict and compute features. Returns a list."""
    from .contact import find_events
    evs = find_events(tr["kp"], tr["fps"], tr.get("shot"))
    n_all = len(evs)
    if first_shot and evs and tr.get("shot") is not None:
        shots = [int(tr["shot"][ev["frame"]]) for ev in evs]
        evs = [ev for ev, sh in zip(evs, shots) if sh == min(shots)]
    out = []
    for ev in evs[:top]:
        row = compute(tr, ev)
        row["event_score"] = ev["score"]
        row["n_events"] = n_all
        out.append(row)
    return out


MAX_DV = 5.0  # body heights / s. Faster "reactions" are tracking glitches, not people (about 9 m/s)


def analyse_edited(tr):
    """Analyse an edited clip (see edited.py). Returns (row dict, repaired tracks, info).

    The row always exists: when no contact is found it carries only the bookkeeping fields, so coverage can be
    reported honestly.
    """
    from . import edited
    r, info = edited.repair(tr)
    return analyse_repaired(r, info), r, info


def analyse_repaired(r, info):
    """Same as analyse_edited, starting from tracks that are already repaired (edited.repair or pack.load)."""
    from . import edited
    from .contact import find_events
    evs = find_events(r["kp"], r["fps"], r["shot"]) if r["kp"].shape[0] >= 2 else []
    ev, how = edited.pick_event(r, info, evs)
    tier = "strict"
    if ev is None and evs:      # same events, looser window, closing speed and team test
        ev, how2 = edited.pick_event(r, info, evs, relaxed=True)
        tier = "relaxed"
    if ev is not None and tier != "strict":
        how = how2
    row = dict(selection=how, freeze_found=info["freeze_frame"] is not None, n_frozen=info["n_frozen"],
               n_stitched=info["n_stitched"], n_events=len(evs))
    if ev is None:
        return row
    row.update(compute(r, ev))
    row["tier"] = tier
    row["event_score"] = ev["score"]
    if info["freeze_frame"] is not None:
        row["s_after_freeze"] = (ev["frame"] - info["freeze_frame"]) / r["fps"]
    row["slowmo_share"] = float(info["slowmo"][ev["frame"]])
    row["orig_frame"] = int(info["keep"][ev["frame"]])
    lat = row.get("latency_ms", np.nan)
    # a change point pinned to the edge of the search window means no clear change was found inside it
    row["fit_at_bound"] = bool(not np.isnan(lat) and (lat <= -1000 * SEARCH_S[0] + 12 or lat >= 1000 * SEARCH_S[1] - 12))
    glitch = (row.get("reactor_dv", 0) > MAX_DV) or (row.get("mag_ratio", 0) >= 19.9) or row["slowmo_share"] > 0.05 \
        or row["fit_at_bound"]
    if glitch:
        row["measurable"] = False
        row["quality"] = 0.0
    return row
