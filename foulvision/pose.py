"""Video -> tracked, camera-stabilised multi-person keypoints.

The pose network is behind a tiny backend interface so the rest of the pipeline can be tested without it:
a backend is any callable `frame_bgr -> (keypoints [N,17,2], scores [N,17])`.
"""
import cv2
import numpy as np

from . import skeleton as sk
from . import stabilize as stab
from .track import Tracker


def rtmo_backend(mode="balanced", device="cuda"):
    """RTMO one-stage multi-person pose through rtmlib (ONNX Runtime, no mmcv needed)."""
    from rtmlib import Body
    body = Body(pose="rtmo", mode=mode, backend="onnxruntime", device=device)

    def run(frame):
        kp, sc = body(frame)
        return np.asarray(kp, float).reshape(-1, 17, 2), np.asarray(sc, float).reshape(-1, 17)
    return run


def tiled(backend, n=2, dup=0.35):
    """Wrap a backend so it sees the frame as n overlapping square tiles instead of one shrunken picture.

    A 1920x1080 wide shot is scaled to a third before RTMO looks at it, which leaves players about 50 px tall.
    Two 1080x1080 tiles are scaled to 0.59 instead. People found in both tiles (the overlap) are merged: two
    detections whose keypoints sit within `dup` body sizes of each other are one person, and the higher-scoring
    one is kept.
    """
    def run(frame):
        h, w = frame.shape[:2]
        if w <= h or n < 2:
            return backend(frame)
        xs = np.linspace(0, w - h, n).round().astype(int)
        K, S = [], []
        for x0 in xs:
            k, s = backend(np.ascontiguousarray(frame[:, x0:x0 + h]))
            if len(k):
                k = k.copy()
                k[..., 0] += x0
                K.append(k), S.append(s)
        if not K:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        K, S = np.concatenate(K), np.concatenate(S)
        order = np.argsort(-S.mean(1))
        keep = []
        for i in order:
            size = max(np.ptp(K[i, :, 0]), np.ptp(K[i, :, 1]), 1.0)
            if all(np.linalg.norm(K[i] - K[j], axis=1).mean() > dup * size for j in keep):
                keep.append(i)
        return K[keep], S[keep]
    return run


def torso_hist(frame, kp):
    """Hue/saturation histogram of the torso quad: a cheap jersey-colour cue for the tracker."""
    pts = kp[sk.TORSO]
    if np.isnan(pts).any():
        return np.zeros(32, np.float32)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return np.zeros(32, np.float32)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    s = hist.sum()
    return (hist / s).astype(np.float32) if s > 0 else hist.astype(np.float32)


def extract(video_path, backend, score_thr=0.3, min_kp=6, stabilise=True, max_frames=None, progress=None,
            max_seconds=None, start_seconds=0.0):
    """Run pose + camera stabilisation + tracking over a clip.

    Returns a dict:
      kp   [N,T,17,2]  keypoints in shot-stabilised coordinates (NaN = missing)
      raw  [N,T,17,2]  same keypoints in original image coordinates (for drawing)
      sc   [N,T,17]    keypoint confidences (0 = missing)
      fps, shot [T] shot index per frame, inlier [T] camera-motion inlier ratio, cam [T,3,3] frame->shot transform
      start_frame  index in the video of the first frame processed (start_seconds lets a long clip be windowed)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (5 < fps < 240):
        fps = 30.0
    if max_seconds:
        max_frames = int(round(max_seconds * fps))
    start_frame = int(round(start_seconds * fps))
    for _ in range(start_frame):   # decode-and-drop is slower than seeking but lands on the exact frame
        if not cap.grab():
            break
    tracker = Tracker()
    prev_gray = prev_sig = None
    prev_boxes = []
    M_acc = np.eye(3)
    shot = 0
    shots, inliers, cams = [], [], []
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and t >= max_frames):
            break
        sc_f = 0.5 if frame.shape[1] > 1300 else 1.0   # camera motion does not need 1080p
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if sc_f != 1.0:
            gray = cv2.resize(gray, None, fx=sc_f, fy=sc_f, interpolation=cv2.INTER_AREA)
        sig = stab.hist_signature(frame)
        inl = 1.0
        if prev_gray is not None:
            if stab.is_cut(prev_sig, sig):
                shot += 1
                M_acc = np.eye(3)
                tracker.cut()
            elif stabilise:
                M, inl = stab.frame_motion(prev_gray, gray, [np.asarray(b) * sc_f for b in prev_boxes])
                M[:2, 2] /= sc_f   # motion was estimated on a reduced frame: put the translation back in pixels
                M_acc = M_acc @ M
        kps, scs = backend(frame)
        dets = []
        for k, s in zip(kps, scs):
            km = sk.mask_low(k, s, score_thr)
            if np.sum(~np.isnan(km[:, 0])) < min_kp:
                continue
            dets.append(dict(raw=km, kp=stab.apply(M_acc, km), sc=np.where(np.isnan(km[:, 0]), 0.0, s),
                             hist=torso_hist(frame, km)))
        tracker.step(dets, t)
        prev_boxes = [sk.bbox(d["raw"]) for d in dets]
        prev_gray, prev_sig = gray, sig
        shots.append(shot)
        inliers.append(inl)
        cams.append(M_acc.copy())
        t += 1
        if progress and t % 30 == 0:
            progress(t)
    cap.release()
    out = tracker.export(t)
    out.update(fps=float(fps), shot=np.array(shots), inlier=np.array(inliers), cam=np.array(cams),
               start_frame=start_frame)
    return out


def save(path, d):
    np.savez_compressed(path, **d)


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
