"""Second-pass tracking on saved detections, with a jersey-colour gate.

The first-pass tracker lets a track hop to a neighbouring player when its own player is hidden for a frame, which
is exactly what happens inside a contact. A hop looks like a huge velocity change and wrecks every feature. Pose
inference is the expensive step and is already saved, so this pass re-associates the saved keypoints from scratch:

  * each detection gets the mean Lab colour of its torso, read from the video frame;
  * a detection may only join a track whose colour is close (opponents wear different colours);
  * the motion gate is tight: a player cannot move half a body height in one frame.

Cuts are re-detected from frame differences, and the saved camera transforms are reused.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import skeleton as sk
from . import stabilize as stab

COLOR_GATE = 32.0   # Lab distance above which two torsos are different jerseys
MOTION_GATE = 0.45  # body extents per frame


def torso_lab(lab_frame, k):
    pts = k[sk.TORSO]
    if np.isnan(pts).any():
        return None
    c = pts.mean(0)
    quad = (c + 0.6 * (pts[[0, 1, 3, 2]] - c)).astype(np.int32)  # shrink toward the centre: less background
    h, w = lab_frame.shape[:2]
    x0, y0 = np.clip(quad.min(0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(quad.max(0) + 1, 1, [w, h])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, quad - [x0, y0], 255)
    if mask.sum() == 0:
        return None
    m = cv2.mean(lab_frame[y0:y1, x0:x1], mask=mask)[:3]
    return np.array([m[0] * 100.0 / 255.0, m[1] - 128.0, m[2] - 128.0])


class _T:
    def __init__(self, det, t):
        self.frames, self.raw, self.kp, self.sc = [t], [det["raw"]], [det["kp"]], [det["sc"]]
        self.col = det["col"]
        self.vel = np.zeros(2)
        self.c = sk.center(det["kp"])
        self.size = det["size"]

    def add(self, det, t):
        c = sk.center(det["kp"])
        gap = t - self.frames[-1]
        if not (np.isnan(c).any() or np.isnan(self.c).any()):
            self.vel = 0.5 * self.vel + 0.5 * (c - self.c) / gap
        if not np.isnan(c).any():
            self.c = c
        if det["col"] is not None:
            self.col = det["col"] if self.col is None else 0.85 * self.col + 0.15 * det["col"]
        self.size = 0.8 * self.size + 0.2 * det["size"]
        self.frames.append(t); self.raw.append(det["raw"]); self.kp.append(det["kp"]); self.sc.append(det["sc"])


def _cost(trk, det, t):
    gap = t - trk.frames[-1]
    pred = trk.kp[-1] + trk.vel * gap
    both = ~np.isnan(pred[:, 0]) & ~np.isnan(det["kp"][:, 0])
    if both.sum() < 4:
        return None
    size = max(0.5 * (trk.size + det["size"]), 1.0)
    d = np.linalg.norm(pred[both] - det["kp"][both], axis=1).mean() / size
    if d > MOTION_GATE * (1 + 0.25 * (gap - 1)) or not 0.6 < det["size"] / trk.size < 1.6:
        return None
    col = 0.0
    if trk.col is not None and det["col"] is not None:
        col = float(np.linalg.norm(trk.col - det["col"]))
        if col > COLOR_GATE:
            return None
    return d + 0.01 * col


def retrack(tr, video, max_age=12, min_len=6):
    """Re-associate the detections stored in a track dict, reading `video` for torso colours and cuts."""
    raw_all, sc_all, cam_old, shot_old = tr["raw"], tr["sc"], tr["cam"], tr["shot"]
    T = raw_all.shape[1]
    cap = cv2.VideoCapture(str(video))
    for _ in range(int(tr.get("start_frame", 0))):   # tracks made from a window of the clip
        cap.grab()
    step = [np.eye(3)] + [np.linalg.inv(cam_old[t - 1]) @ cam_old[t] if shot_old[t] == shot_old[t - 1] else np.eye(3)
                          for t in range(1, T)]
    active, done = [], []
    acc = np.eye(3)
    cams, shots, diffs = [], [], []
    shot, prev_small = 0, None
    for t in range(T):
        ok, frame = cap.read()
        if not ok:
            T = t
            break
        small = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = float(np.abs(small - prev_small).mean()) if prev_small is not None else 0.0
        recent = np.median(diffs[-15:]) if len(diffs) >= 5 else 2.0
        cut = prev_small is not None and diff > 22.0 and diff > 4.0 * max(recent, 1.0)
        diffs.append(diff)
        prev_small = small
        if cut:
            shot += 1
            acc = np.eye(3)
            done += active
            active = []
        else:
            acc = acc @ step[t]
        cams.append(acc.copy()); shots.append(shot)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        dets = []
        for n in np.flatnonzero(~np.isnan(raw_all[:, t, :, 0]).all(-1)):
            k = raw_all[n, t]
            b = sk.bbox(k)
            dets.append(dict(raw=k, kp=stab.apply(acc, k), sc=sc_all[n, t], col=torso_lab(lab, k),
                             size=max(b[2] - b[0], b[3] - b[1], 1.0)))
        done += [k for k in active if t - k.frames[-1] > max_age]
        active = [k for k in active if t - k.frames[-1] <= max_age]
        used = set()
        if active and dets:
            C = np.full((len(active), len(dets)), 1e6)
            for i, trk in enumerate(active):
                for j, det in enumerate(dets):
                    c = _cost(trk, det, t)
                    if c is not None:
                        C[i, j] = c
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e5:
                    active[i].add(dets[j], t)
                    used.add(j)
        active += [_T(det, t) for j, det in enumerate(dets) if j not in used]
    cap.release()
    tracks = [k for k in done + active if len(k.frames) >= min_len]
    N = len(tracks)
    kp = np.full((N, T, 17, 2), np.nan); raw = np.full((N, T, 17, 2), np.nan); sc = np.zeros((N, T, 17))
    for n, k in enumerate(tracks):
        f = np.array(k.frames)
        kp[n, f], raw[n, f], sc[n, f] = np.array(k.kp), np.array(k.raw), np.array(k.sc)
    col = np.array([k.col if k.col is not None else [np.nan] * 3 for k in tracks], float).reshape(N, 3)
    return dict(kp=kp, raw=raw, sc=sc, fps=float(tr["fps"]), shot=np.array(shots), inlier=tr["inlier"][:T].copy(),
                cam=np.array(cams), col=col, start_frame=int(tr.get("start_frame", 0)))
