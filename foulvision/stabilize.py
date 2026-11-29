"""Shot-cut detection and camera-motion compensation for broadcast footage.

Broadcast cameras pan and zoom, so raw pixel velocities mix player motion with camera motion. We estimate a
frame-to-frame similarity transform from background feature tracks (people masked out) and chain it, so every
keypoint can be expressed in the coordinate frame of the first frame of its shot.
"""
import cv2
import numpy as np


def hist_signature(frame_bgr):
    small = cv2.resize(frame_bgr, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, None).flatten()


def is_cut(sig_prev, sig_cur, thr=0.5):
    """True when the HSV histogram correlation between consecutive frames collapses."""
    return float(cv2.compareHist(sig_prev.astype(np.float32), sig_cur.astype(np.float32), cv2.HISTCMP_CORREL)) < thr


def frame_motion(prev_gray, gray, boxes, max_corners=400):
    """Similarity transform mapping points in `gray` back to `prev_gray` coordinates.

    boxes: iterable of (x0,y0,x1,y1) person boxes in `prev_gray` that are excluded from feature detection.
    Returns (M 3x3, inlier_ratio). Identity with ratio 0 when estimation fails.
    """
    h, w = prev_gray.shape
    mask = np.full((h, w), 255, np.uint8)
    for b in boxes:
        if np.any(np.isnan(b)):
            continue
        x0, y0, x1, y1 = b
        pad = 0.1 * max(x1 - x0, y1 - y0)
        cv2.rectangle(mask, (int(x0 - pad), int(y0 - pad)), (int(x1 + pad), int(y1 + pad)), 0, -1)
    p0 = cv2.goodFeaturesToTrack(prev_gray, max_corners, 0.01, 8, mask=mask)
    eye = np.eye(3)
    if p0 is None or len(p0) < 12:
        return eye, 0.0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 12:
        return eye, 0.0
    A, inl = cv2.estimateAffinePartial2D(p1[good], p0[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None:
        return eye, 0.0
    M = np.vstack([A, [0, 0, 1]])
    return M, float(inl.mean())


def apply(M, pts):
    """Apply a 3x3 transform to [...,2] points, propagating NaNs."""
    pts = np.asarray(pts, dtype=float)
    return pts @ M[:2, :2].T + M[:2, 2]
