"""Keypoint tracker built for collisions.

Association cost mixes three cues: pose distance to a constant-velocity prediction, box IoU, and a jersey-colour
histogram. Colour matters most exactly when it is needed: the two players in a contact play are usually on
opposite teams, so their torsos differ in colour even while their boxes overlap completely.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import skeleton as sk


def _iou(a, b):
    if np.isnan(a).any() or np.isnan(b).any():
        return 0.0
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class _Track:
    def __init__(self, tid, det, t):
        self.id, self.start = tid, t
        self.kp, self.raw, self.sc, self.frames = [det["kp"]], [det["raw"]], [det["sc"]], [t]
        self.hist = det["hist"].copy()
        self.vel = np.zeros(2)
        self.c = sk.center(det["kp"])
        self.last = t

    def predict(self, t):
        return self.kp[-1] + self.vel * (t - self.last)

    def update(self, det, t):
        c = sk.center(det["kp"])
        if not np.isnan(c).any() and not np.isnan(self.c).any():
            self.vel = 0.6 * self.vel + 0.4 * (c - self.c) / max(t - self.last, 1)
        self.c = c if not np.isnan(c).any() else self.c
        self.kp.append(det["kp"]); self.raw.append(det["raw"]); self.sc.append(det["sc"]); self.frames.append(t)
        if det["hist"].sum() > 0:
            self.hist = 0.9 * self.hist + 0.1 * det["hist"] if self.hist.sum() > 0 else det["hist"].copy()
        self.last = t


class Tracker:
    def __init__(self, max_age=20, gate=1.0, w_color=0.6, w_iou=0.4):
        self.max_age, self.gate, self.w_color, self.w_iou = max_age, gate, w_color, w_iou
        self.active, self.done, self.next_id = [], [], 0

    def cut(self):
        """A shot cut invalidates every track: positions before and after are unrelated."""
        self.done += self.active
        self.active = []

    def _cost(self, trk, det, t):
        pred = trk.predict(t)
        both = ~np.isnan(pred[:, 0]) & ~np.isnan(det["kp"][:, 0])
        bd = sk.bbox(det["kp"])
        size = max(bd[2] - bd[0], bd[3] - bd[1], 1.0)
        if both.sum() >= 3:
            d = np.linalg.norm(pred[both] - det["kp"][both], axis=1).mean() / size
        else:
            cp, cd = sk.center(pred), sk.center(det["kp"])
            d = np.linalg.norm(cp - cd) / size if not (np.isnan(cp).any() or np.isnan(cd).any()) else 9.0
        iou = _iou(sk.bbox(pred), bd)
        col = 0.0
        if trk.hist.sum() > 0 and det["hist"].sum() > 0:
            col = 1.0 - float(np.minimum(trk.hist, det["hist"]).sum())  # histogram-intersection distance
        return d, d + self.w_color * col + self.w_iou * (1.0 - iou)

    def step(self, dets, t):
        self.done += [k for k in self.active if t - k.last > self.max_age]
        self.active = [k for k in self.active if t - k.last <= self.max_age]
        nT, nD = len(self.active), len(dets)
        used = set()
        if nT and nD:
            C = np.full((nT, nD), 1e6)
            for i, trk in enumerate(self.active):
                for j, det in enumerate(dets):
                    d, c = self._cost(trk, det, t)
                    if d < self.gate * (1 + 0.15 * (t - trk.last)):
                        C[i, j] = c
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e5:
                    self.active[i].update(dets[j], t)
                    used.add(j)
        for j, det in enumerate(dets):
            if j not in used:
                self.active.append(_Track(self.next_id, det, t))
                self.next_id += 1

    def export(self, T, min_len=8):
        tracks = [k for k in self.done + self.active if len(k.frames) >= min_len]
        N = len(tracks)
        kp = np.full((N, T, 17, 2), np.nan); raw = np.full((N, T, 17, 2), np.nan); sc = np.zeros((N, T, 17))
        for n, k in enumerate(tracks):
            f = np.array(k.frames)
            kp[n, f], raw[n, f], sc[n, f] = np.array(k.kp), np.array(k.raw), np.array(k.sc)
        return dict(kp=kp, raw=raw, sc=sc)
