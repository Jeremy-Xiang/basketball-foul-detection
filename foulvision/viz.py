"""Annotated clips and per-play timelines."""
import subprocess

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import skeleton as sk
from .contact import TAU, pair_distance
from .features import hinge_fit
from .model import PALETTE
from .smooth import interp_nan

BGR = {"reactor": (0, 94, 213), "other": (178, 114, 0), "bystander": (150, 150, 150)}


def _draw(frame, k, colour, thick):
    for a, b in sk.LIMBS:
        if not (np.isnan(k[a]).any() or np.isnan(k[b]).any()):
            cv2.line(frame, tuple(k[a].astype(int)), tuple(k[b].astype(int)), colour, thick, cv2.LINE_AA)


def overlay(video, tr, row, out_path, h264=True, keep=None, pad_s=(3.0, 3.0)):
    """Draw both skeletons, the contact marker and a feature read-out onto the clip.

    keep: for repaired edited clips, the original frame index of each track frame (frozen frames were removed).
    With keep given, only pad_s seconds either side of the contact are written.
    """
    cap = cv2.VideoCapture(str(video))
    fps = tr["fps"]
    W, H = int(cap.get(3)), int(cap.get(4))
    tmp = str(out_path) + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    r, o = int(row["reactor_track"]), int(row["other_track"])
    raw = sk.fill(tr["raw"], int(0.25 * fps))
    t_c = row["contact_time_s"] * fps
    t_r = t_c + row["latency_ms"] / 1000 * fps if not np.isnan(row["latency_ms"]) else None
    lines = [f"who closed the gap: {row['initiator_index']:+.2f}  (+1 reactor, -1 other)",
             f"reaction latency:   {row['latency_ms']:+.0f} ms", f"reaction / closing: {row['mag_ratio']:.2f}",
             f"direction match:    {row['dir_cos']:+.2f}"]
    i = 0
    stop = raw.shape[1]
    if keep is not None:
        i = max(int(t_c - pad_s[0] * fps), 0)
        stop = min(int(t_c + pad_s[1] * fps), raw.shape[1])
    while True:
        if keep is not None:
            if i >= stop:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(keep[i]))
        ok, frame = cap.read()
        if not ok or i >= stop:
            break
        for n in range(raw.shape[0]):
            role = "reactor" if n == r else "other" if n == o else "bystander"
            _draw(frame, raw[n, i], BGR[role], 4 if role != "bystander" else 2)
        if i >= t_c:
            cr, co = sk.center(raw[r, i]), sk.center(raw[o, i])
            if not (np.isnan(cr).any() or np.isnan(co).any()):
                cv2.arrowedLine(frame, tuple(co.astype(int)), tuple(cr.astype(int)), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
        cv2.rectangle(frame, (12, 12), (560, 44 + 26 * len(lines)), (20, 20, 20), -1)
        stage = "before contact" if i < min(t_c, t_r or t_c) else "REACTION BEFORE CONTACT" if t_r is not None and t_r <= i < t_c \
            else "contact" if t_r is None or i < t_r else "reaction"
        cv2.putText(frame, f"t = {(i - t_c) / fps * 1000:+5.0f} ms   {stage}", (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        if i >= t_c:
            for j, ln in enumerate(lines):
                cv2.putText(frame, ln, (22, 64 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)
        vw.write(frame)
        i += 1
    cap.release()
    vw.release()
    if h264:  # browsers will not play mp4v
        code = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-crf", "26", "-movflags", "+faststart", str(out_path)]).returncode
        if code == 0:
            subprocess.run(["rm", "-f", tmp])
            return out_path
    subprocess.run(["mv", tmp, str(out_path)])
    return out_path


def timeline(tr, row, out_path, title=""):
    """Distance between the two bodies and each player's speed around the contact, with both events marked."""
    fps = tr["fps"]
    kp = sk.fill(tr["kp"], int(0.25 * fps))
    r, o = int(row["reactor_track"]), int(row["other_track"])
    Hpx = row["body_px"]
    t_c = row["contact_time_s"] * fps
    T = kp.shape[1]
    t = (np.arange(T) - t_c) / fps * 1000
    d = pair_distance(kp[r], kp[o]) / Hpx
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=True)
    a0.plot(t, d, color="k", lw=1.5)
    a0.axhline(TAU, color="k", ls=":", lw=0.8)
    a0.set_ylabel("gap between bodies\n(body heights)")
    for n, col, lab in ((r, PALETTE[1], "reactor"), (o, PALETTE[0], "other")):
        c = interp_nan(sk.center(kp[n]) / Hpx, max_gap=int(0.25 * fps))
        sp = np.linalg.norm(np.gradient(c, axis=0), axis=1) * fps
        a1.plot(t, sp, color=col, lw=1, alpha=0.45)
        fit = hinge_fit(sk.center(tr["kp"][n]) / Hpx, t_c, fps)
        if fit:
            tau = (np.arange(T) - t_c) / fps
            t0 = (fit["t0"] - t_c) / fps
            model_sp = np.where(tau < t0, np.linalg.norm(fit["v"]), np.linalg.norm(fit["v"] + fit["dv"]))
            w = (tau > -0.7) & (tau < 0.5)
            a1.plot(t[w], model_sp[w], color=col, lw=2.2, label=f"{lab} (fitted)")
    for a in (a0, a1):
        a.axvline(0, color="k", ls="--", lw=1)
        if not np.isnan(row["latency_ms"]):
            a.axvline(row["latency_ms"], color=PALETTE[1], ls="--", lw=1)
    a0.set_ylim(0, 2.0)
    a0.text(0, 1.95, " first touch", va="top", fontsize=8)
    if not np.isnan(row["latency_ms"]):
        a0.text(row["latency_ms"], 1.65, " reaction", va="top", fontsize=8, color=PALETTE[1],
                ha="right" if row["latency_ms"] < 0 else "left")
    a1.set_ylabel("speed\n(body heights / s)")
    a1.set_xlabel("time relative to first touch (ms)")
    a1.set_xlim(-800, 700)
    a1.legend(frameon=False, fontsize=8)
    a0.set_title(title or f"latency {row['latency_ms']:+.0f} ms, reaction/closing {row['mag_ratio']:.2f}")
    fig.savefig(out_path)
    plt.close(fig)


def contact_sheet(video, tr, row, keep, out_path, offsets=(-0.5, -0.25, 0.0, 0.15, 0.3, 0.6), label=""):
    """One JPEG strip of crops around the chosen contact, reactor in orange and the other player in blue.

    This is the fastest way to check by eye that the pipeline picked the right two players at the right moment.
    """
    cap = cv2.VideoCapture(str(video))
    fps = tr["fps"]
    r, o, f = int(row["reactor_track"]), int(row["other_track"]), int(row["contact_frame"])
    raw = sk.fill(tr["raw"], int(0.25 * fps))
    c = np.nanmean(np.stack([sk.center(raw[r, f]), sk.center(raw[o, f])]), axis=0)
    W, H = int(cap.get(3)), int(cap.get(4))
    half = int(max(1.6 * row["body_px"], 160))
    if np.isnan(c).any():
        c = np.array([W / 2, H / 2])
    x0 = int(np.clip(c[0] - half, 0, max(W - 2 * half, 0)))
    y0 = int(np.clip(c[1] - half, 0, max(H - 2 * half, 0)))
    tiles = []
    for off in offsets:
        t = int(np.clip(f + off * fps, 0, raw.shape[1] - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(keep[t]))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((H, W, 3), np.uint8)
        _draw(frame, raw[o, t], BGR["other"], 3)
        _draw(frame, raw[r, t], BGR["reactor"], 3)
        tile = cv2.resize(frame[y0:y0 + 2 * half, x0:x0 + 2 * half], (300, 300))
        cv2.putText(tile, f"{off * 1000:+.0f} ms", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    strip = np.hstack(tiles)
    bar = np.full((54, strip.shape[1], 3), 24, np.uint8)
    txt = (f"closing {row['initiator_index']:+.2f}   latency {row['latency_ms']:+.0f} ms   magnitude {row['mag_ratio']:.2f}"
           f"   direction {row['dir_cos']:+.2f}   {'measurable' if row['measurable'] else 'NOT measurable'}")
    cv2.putText(bar, label[:110], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, txt, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.vstack([bar, strip]), [cv2.IMWRITE_JPEG_QUALITY, 82])


def replay(r, row, out_path, title="", size=(960, 540), span_s=(1.2, 1.2), slow=2):
    """Stick-figure replay of a real play, drawn from stored poses alone (no footage), at 1/slow speed.

    r: repaired tracks (edited.repair or pack.load), row: its feature row. Orange is the reactor, blue the other
    player, grey everyone else. The bar at the bottom marks first touch and the fitted velocity change.
    """
    fps = r["fps"]
    kp = sk.fill(r["kp"], int(0.25 * fps))
    a_, o_ = int(row["reactor_track"]), int(row["other_track"])
    t_c = row["contact_time_s"] * fps
    lat = row.get("latency_ms", np.nan)
    i0, i1 = max(int(t_c - span_s[0] * fps), 0), min(int(t_c + span_s[1] * fps), kp.shape[1])
    pts = kp[[a_, o_], i0:i1].reshape(-1, 2)
    pts = pts[~np.isnan(pts).any(1)]
    pad = 0.5 * row["body_px"]
    x0, y0, x1, y1 = pts[:, 0].min() - pad, pts[:, 1].min() - pad, pts[:, 0].max() + pad, pts[:, 1].max() + pad
    W, H = size
    top, bot = 56, 70
    s = min(W / (x1 - x0), (H - top - bot) / (y1 - y0))
    off = np.array([(W - s * (x1 - x0)) / 2 - s * x0, top + (H - top - bot - s * (y1 - y0)) / 2 - s * y0])
    tmp = str(out_path) + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps / slow, (W, H))
    font, bg, ink, dim = cv2.FONT_HERSHEY_SIMPLEX, (24, 22, 20), (235, 232, 228), (150, 146, 140)
    bx0, bx1, by = 60, W - 60, H - 34

    def bar_x(i):
        return int(bx0 + (bx1 - bx0) * (i - i0) / max(i1 - 1 - i0, 1))
    for i in range(i0, i1):
        f = np.full((H, W, 3), bg, np.uint8)
        for n in range(kp.shape[0]):
            if n not in (a_, o_):
                _draw(f, kp[n, i] * s + off, (90, 88, 84), 2)
        for n, role in ((o_, "other"), (a_, "reactor")):
            k = kp[n, i] * s + off
            _draw(f, k, BGR[role], 5)
            if not np.isnan(k[sk.NOSE]).any():
                cv2.circle(f, tuple(k[sk.NOSE].astype(int)), max(int(0.045 * row["body_px"] * s), 4), BGR[role], -1, cv2.LINE_AA)
        cv2.putText(f, title[:70], (24, 36), font, 0.7, ink, 2, cv2.LINE_AA)
        cv2.putText(f, f"{1 / slow:g}x speed", (W - 150, 36), font, 0.55, dim, 1, cv2.LINE_AA)
        cv2.line(f, (bx0, by), (bx1, by), dim, 2, cv2.LINE_AA)
        xc = bar_x(t_c)
        cv2.line(f, (xc, by - 12), (xc, by + 12), ink, 2, cv2.LINE_AA)
        cv2.putText(f, "first touch", (xc - 42, by + 28), font, 0.45, ink, 1, cv2.LINE_AA)
        if not np.isnan(lat):
            xr = bar_x(t_c + lat / 1000 * fps)
            cv2.line(f, (xr, by - 12), (xr, by + 12), BGR["reactor"], 2, cv2.LINE_AA)
            cv2.putText(f, f"velocity change ({lat:+.0f} ms)", (xr - (190 if lat < 0 else -8), by - 18), font, 0.45,
                        BGR["reactor"], 1, cv2.LINE_AA)
        cv2.circle(f, (bar_x(i), by), 7, ink, -1, cv2.LINE_AA)
        cv2.putText(f, f"{(i - t_c) / fps * 1000:+.0f} ms", (24, H - 28 - 32), font, 0.6, ink, 1, cv2.LINE_AA)
        vw.write(f)
    vw.release()
    code = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "24", "-movflags", "+faststart", str(out_path)]).returncode
    subprocess.run(["rm", "-f", tmp] if code == 0 else ["mv", tmp, str(out_path)])
    return out_path
