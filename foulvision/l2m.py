"""Raw broadcast clips from the NBA's Last Two Minute reports.

Every graded play in a report links a 20 s clip. The clips are cut the same way: the whistle comes 11 s in (checked
on the game clock in five clips: it stops between 11.0 and 11.2 s). That replaces the freeze frame of the teaching
clips as the pointer to the play: the foul is the contact just before the whistle.

Only a window of each clip is processed: 6.5 s to 12.5 s. Wide 1080p shots are run as two tiles (pose.tiled).
"""
import csv
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://ak-static.cms.nba.com/wp-content/uploads/referee-clips/{g}_{e}_DF%20BCAST_1509kbps.mp4"
PLACEHOLDER_MD5 = "ba77f14c629236bdb1e13d116d9fb07b"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

WHISTLE_S = 11.0          # seconds into the clip
WINDOW_S = (6.5, 12.5)    # part of the clip that is processed
LOOKBACK_S = (2.5, 0.1)   # the foul is looked for from 2.5 s before the whistle to 0.1 s after it


def read_study(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def download(row, dest):
    """Fetch one clip. Returns None on success, or a short reason."""
    req = urllib.request.Request(URL.format(g=row["game_id"], e=row["event_num"]), headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            if int(r.headers.get("Content-Length") or 0) > 40e6:
                return "too large"
            data = r.read()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__ + " " + str(getattr(e, "code", ""))
    if len(data) < 50_000 or hashlib.md5(data).hexdigest() == PLACEHOLDER_MD5:
        return "placeholder or tiny"
    Path(dest).write_bytes(data)
    return None


def process(clip, backend):
    """Pose on the window, second tracking pass, and the compact (tracks, info) pair pack.save takes."""
    from . import pose, retrack
    tr = pose.extract(clip, backend, start_seconds=WINDOW_S[0], max_seconds=WINDOW_S[1] - WINDOW_S[0])
    r = retrack.retrack(tr, clip)
    T = r["raw"].shape[1]
    info = dict(freeze_frame=None, slowmo=np.zeros(T), keep=np.arange(T) + int(r["start_frame"]))
    return r, info


def pick_event(r, events, relaxed=False):
    """The contact that drew the whistle: the best-scoring plausible contact between opponents in the window
    before it. Returns (event or None, how)."""
    from . import edited
    fps = r["fps"]
    tw = (WHISTLE_S - WINDOW_S[0]) * fps
    lo, hi = tw - LOOKBACK_S[0] * fps, tw + LOOKBACK_S[1] * fps
    min_c, team = (edited.RELAXED["closing"], edited.RELAXED["same_team"]) if relaxed \
        else (edited.MIN_CLOSING, edited.SAME_TEAM)
    ext = edited.person_extent(r["raw"])
    a, b = max(int(lo), 0), min(int(hi) + 1, ext.shape[1])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            moving = np.nanstd(np.nanmean(r["kp"][:, a:b, :, 0], axis=2), axis=1)   # spectators do not move
            sizes = np.nanmedian(ext[:, a:b], axis=1)
    ok = ~np.isnan(sizes) & (moving > 0.05 * np.nan_to_num(sizes, nan=1e9))
    player = np.median(np.sort(sizes[ok])[-10:]) if ok.sum() >= 2 else np.nan
    cand = [e for e in events if lo <= e["frame"] <= hi and e["closing"] >= min_c and ok[e["i"]] and ok[e["j"]]
            and (np.isnan(player) or 0.6 * player <= e["H"] <= 1.6 * player) and edited._opponents(r, e, team)]
    if not cand:
        return None, "no_contact_before_whistle"
    return max(cand, key=lambda e: e["score"]), "before_whistle"


def analyse(r, info):
    """Feature row for one clip (always returned, so coverage can be counted)."""
    from . import features
    from .contact import find_events
    evs = find_events(r["kp"], r["fps"], r["shot"]) if r["kp"].shape[0] >= 2 else []
    ev, how = pick_event(r, evs)
    tier = "strict"
    if ev is None and evs:
        ev, how2 = pick_event(r, evs, relaxed=True)
        tier = "relaxed"
        how = how2 if ev is not None else how
    row = dict(selection=how, n_events=len(evs), n_tracks=int(r["kp"].shape[0]))
    if ev is None:
        return row
    row.update(features.compute(r, ev))
    row["tier"] = tier
    row["event_score"] = ev["score"]
    row["s_before_whistle"] = (WHISTLE_S - WINDOW_S[0]) - ev["t"] / r["fps"]
    lat = row.get("latency_ms", np.nan)
    row["fit_at_bound"] = bool(not np.isnan(lat) and (lat <= -1000 * features.SEARCH_S[0] + 12
                                                      or lat >= 1000 * features.SEARCH_S[1] - 12))
    if row.get("reactor_dv", 0) > features.MAX_DV or row.get("mag_ratio", 0) >= 19.9 or row["fit_at_bound"]:
        row["measurable"] = False
        row["quality"] = 0.0
    return row
