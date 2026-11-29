"""Synthetic contact plays with known ground truth.

Real broadcast clips never come with ground truth for "the fall began 40 ms before contact", so the measurement
code cannot be validated on them. This simulator generates two-player collisions where the contact time, who
closed the gap, the reaction latency, and the size and direction of the reaction are all known, then corrupts them
with pose noise, keypoint dropout, bystanders and a panning, zooming camera.

It validates the instrument. It says nothing about whether real fouls and flops differ in these quantities.
"""
import cv2
import numpy as np

from . import skeleton as sk
from .contact import TAU, pair_distance
from .smooth import interp_nan

CLASSES = ["defense_initiated", "offense_initiated", "embellished"]

_T = np.array([[0, -.42], [-.02, -.44], [.02, -.44], [-.04, -.43], [.04, -.43], [-.11, -.30], [.11, -.30],
               [-.15, -.12], [.15, -.12], [-.16, .04], [.16, .04], [-.07, .06], [.07, .06], [-.075, .32],
               [.075, .32], [-.08, .58], [.08, .58]], float)
TEMPLATE = _T - _T[sk.TORSO].mean(0)  # torso centre at the origin, total extent = 1 body height


def _figure(c, tilt, phase, S):
    """Keypoints [17,2] in pixels for a figure at centre c (px), rotated by tilt (rad) with a small limb swing."""
    k = TEMPLATE.copy()
    sw = 0.03 * np.sin(phase)
    k[[sk.LWRI, sk.RANK, sk.RKNE], 0] += sw
    k[[sk.RWRI, sk.LANK, sk.LKNE], 0] -= sw
    R = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
    return c + S * (k @ R.T)


def _ramp(t, t0, dur):
    """Integral of a 0->1 linear ramp starting at t0 lasting dur: displacement per unit of final velocity."""
    x = np.clip(t - t0, 0, None)
    return np.where(x < dur, 0.5 * x ** 2 / dur, x - 0.5 * dur)


def simulate(rng, cls=None, fps=30, sigma_px=2.5, dropout=0.03, n_bystanders=4, camera=True, duration=4.0,
             pan_std=60.0):
    """One synthetic clip. Returns a dict with clean/observed keypoints, camera transforms and `truth`."""
    cls = int(rng.integers(3)) if cls is None else int(cls)
    for _ in range(50):
        out = _simulate_once(rng, cls, fps, sigma_px, dropout, n_bystanders, camera, duration, pan_std)
        if out is not None:
            return out
    raise RuntimeError("could not generate a valid contact")


def _simulate_once(rng, cls, fps, sigma_px, dropout, n_by, camera, duration, pan_std):
    T = int(duration * fps)
    t = np.arange(T) / fps
    S = rng.uniform(150, 240)                       # body height in pixels
    t_imp = rng.uniform(1.8, 2.4)
    phi = rng.uniform(-0.5, 0.5) + (np.pi if rng.random() < 0.5 else 0)
    n = np.array([np.cos(phi), np.sin(phi)])        # from the other player toward the reactor
    C = rng.uniform(1.0, 3.0)                       # closing speed, body heights / s
    emb = cls == 2
    off_init = cls == 1 or (emb and rng.random() < 0.5)
    share = rng.uniform(0.75, 1.0)                  # fraction of the closing done by the initiator
    app_r, app_o = (share * C, (1 - share) * C) if off_init else ((1 - share) * C, share * C)
    # shared drift is perpendicular to the contact normal, so in the floor frame the class decides who closes
    u = rng.normal(0, 0.6) * np.array([-n[1], n[0]])
    v_r, v_o = u - app_r * n, u + app_o * n
    D = 0.47 if abs(n[0]) > 0.9 else 0.42           # centre distance at impact
    mid = np.array([640.0, 380.0]) / S + rng.normal(0, 0.3, 2)
    c_r = mid + 0.5 * D * n + np.outer(t - t_imp, v_r)
    c_o = mid - 0.5 * D * n + np.outer(t - t_imp, v_o)

    lat = rng.uniform(-0.18, -0.01) if emb else rng.uniform(0.02, 0.10)
    m = rng.uniform(1.6, 3.5) if emb else rng.uniform(0.35, 0.95)
    m = min(m, max(3.5 / C, 1.15))                  # keep exaggerated reactions under ~3.5 body heights / s
    delta = rng.normal(0, np.radians(50 if emb else 12))
    d_dir = np.array([np.cos(phi + delta), np.sin(phi + delta)])
    if emb:
        d_dir = d_dir + np.array([0, rng.uniform(0.2, 0.8)])  # flops go down as well as back
        d_dir /= np.linalg.norm(d_dir)
    dv = m * C * d_dir
    ramp = 0.12
    tilt_max = np.radians(rng.uniform(40, 85) if emb else rng.uniform(8, 40)) * (1 if rng.random() < 0.5 else -1)
    m_o = rng.uniform(0.1, 0.3)

    def build(t_r):
        cr = c_r + np.outer(_ramp(t, t_r, ramp), dv)
        co = c_o + np.outer(_ramp(t, t_imp, 0.10), -m_o * app_o * n)
        tilt = tilt_max * np.clip((t - t_r) / 0.5, 0, 1)
        kr = np.stack([_figure(cr[i] * S, tilt[i], 12 * t[i], S) for i in range(T)])
        ko = np.stack([_figure(co[i] * S, 0.0, 12 * t[i] + 1.0, S) for i in range(T)])
        return kr, ko

    def touch_time(kr, ko):
        d = pair_distance(kr, ko) / S
        idx = np.flatnonzero(d < TAU)
        if len(idx) == 0 or idx[0] == 0:
            return None
        s = idx[0]
        return (s - 1) + (d[s - 1] - TAU) / max(d[s - 1] - d[s], 1e-9)

    t0 = touch_time(*build(1e9))
    if t0 is None:
        return None
    t_r = t0 / fps + lat
    kr, ko = build(t_r)
    tc = touch_time(kr, ko)
    if tc is None or abs(tc - t0) > 0.2 * fps:
        return None

    kps = [kr, ko]
    for _ in range(n_by):
        for _try in range(20):
            p0 = np.array([rng.uniform(100, 1180), rng.uniform(200, 560)])
            vb = rng.normal(0, 0.5, 2) * S
            cb = p0 + np.outer(t, vb)
            # bystanders stay clear of everyone so the ground-truth event is the only contact in the clip
            if min(np.linalg.norm(cb - k.mean(1), axis=1).min() for k in kps) > 1.3 * S:
                Sb = S * rng.uniform(0.85, 1.15)
                kps.append(np.stack([_figure(cb[i], 0.0, 10 * t[i] + rng.uniform(0, 6), Sb) for i in range(T)]))
                break
    clean = np.stack(kps)                           # [N,T,17,2] world pixels
    N = len(clean)

    cam = np.tile(np.eye(3), (T, 1, 1))             # world -> image
    pan = np.zeros(2)
    if camera:
        pan = rng.normal(0, [pan_std, pan_std / 6.0])
        zr = rng.normal(0, 0.03)
        for i in range(T):
            z = 1.0 + zr * t[i]
            ctr = np.array([640.0, 360.0]) + pan * t[i]
            cam[i] = [[z, 0, 640 - z * ctr[0]], [0, z, 360 - z * ctr[1]], [0, 0, 1]]
    obs = np.einsum("tij,ntkj->ntki", cam[:, :2, :2], clean) + cam[None, :, None, :2, 2]
    obs = obs + rng.normal(0, sigma_px, obs.shape)
    sc = np.clip(rng.normal(0.85, 0.07, obs.shape[:3]), 0.4, 1.0)
    drop = rng.random(obs.shape[:3]) < dropout
    close = pair_distance(kr, ko) / S < 2 * TAU     # heavier dropout while the two bodies overlap
    drop[:2] |= (rng.random((2, T, 17)) < 4 * dropout) & close[None, :, None]
    obs[drop] = np.nan
    sc[drop] = 0.0
    truth = dict(cls=cls, label=CLASSES[cls], reactor=0, other=1, t_c=float(tc), latency_ms=float((t_r + 0.5 * ramp - tc / fps) * 1000),
                 initiator_index=float((app_r - app_o) / (app_r + app_o)), mag_ratio=float(m),
                 dir_cos=float(d_dir @ n), closing=float(C), S=float(S), offense_initiated=bool(off_init),
                 pan=float(np.hypot(*pan)) if camera else 0.0)
    return dict(clean=clean, obs=obs, sc=sc, cam=cam, fps=fps, truth=truth, colors=_colors(rng, N))


def _colors(rng, N):
    a, b = (30, 30, 200), (220, 220, 220)
    return [a, b] + [a if rng.random() < 0.5 else b for _ in range(N - 2)]


def to_tracks(sim, stabilise="oracle"):
    """Track dict (as pose.extract returns) with ground-truth identities.

    stabilise='oracle' undoes the camera exactly; 'none' leaves keypoints in moving-camera image coordinates.
    """
    obs = sim["obs"]
    if stabilise == "oracle":
        inv = np.linalg.inv(sim["cam"])
        kp = np.einsum("tij,ntkj->ntki", inv[:, :2, :2], obs) + inv[None, :, None, :2, 2]
    else:
        kp = obs.copy()
    T = obs.shape[1]
    return dict(kp=kp, raw=obs.copy(), sc=sim["sc"].copy(), fps=float(sim["fps"]), shot=np.zeros(T, int),
                inlier=np.ones(T), cam=np.linalg.inv(sim["cam"]))


def render(sim, path, seed=0):
    """Write the clip as a video with a textured, camera-moved background. Returns the mock pose backend."""
    rng = np.random.default_rng(seed)
    W, Hh = 1280, 720
    bg = cv2.resize(rng.integers(60, 200, (60, 110, 3), dtype=np.uint8), (4400, 2400), interpolation=cv2.INTER_CUBIC)
    for _ in range(400):  # court-like clutter: lines and blobs give the stabiliser corners to track
        p = (int(rng.integers(0, 4400)), int(rng.integers(0, 2400)))
        if rng.random() < 0.5:
            q = (p[0] + int(rng.integers(-300, 300)), p[1] + int(rng.integers(-300, 300)))
            cv2.line(bg, p, q, tuple(int(x) for x in rng.integers(0, 255, 3)), int(rng.integers(2, 6)))
        else:
            cv2.circle(bg, p, int(rng.integers(5, 25)), tuple(int(x) for x in rng.integers(0, 255, 3)), -1)
    bg = cv2.addWeighted(bg, 0.3, np.full_like(bg, (150, 185, 205)), 0.7, 0)  # muted hardwood tone
    off = np.array([[1, 0, 1500.0], [0, 1, 800.0], [0, 0, 1]])  # world origin sits inside the big texture
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), sim["fps"], (W, Hh))
    obs = sim["obs"]
    filled = np.stack([interp_nan(o.reshape(len(o), -1)).reshape(o.shape) for o in obs])
    for i in range(obs.shape[1]):
        M = sim["cam"][i] @ np.linalg.inv(off)
        frame = cv2.warpAffine(bg, M[:2], (W, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for n in range(obs.shape[0]):
            k = filled[n, i]
            if np.isnan(k).any():
                continue
            th = max(int(0.05 * sim["truth"]["S"]), 3)
            quad = k[[sk.LSHO, sk.RSHO, sk.RHIP, sk.LHIP]].astype(np.int32)
            cv2.fillPoly(frame, [quad], sim["colors"][n])
            for a, b in sk.LIMBS:
                cv2.line(frame, tuple(k[a].astype(int)), tuple(k[b].astype(int)), sim["colors"][n], th)
        vw.write(frame)
    vw.release()
    state = dict(i=0)

    def backend(_frame):
        i = state["i"]
        state["i"] += 1
        order = rng.permutation(obs.shape[0])
        return np.nan_to_num(obs[order, i], nan=0.0), sim["sc"][order, i]
    return backend
