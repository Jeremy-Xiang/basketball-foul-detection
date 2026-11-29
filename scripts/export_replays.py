"""Write results/real/replay/plays.js: three real plays as compact keypoint data for the canvas player on the page.

    python scripts/export_replays.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from foulvision import features, pack, skeleton as sk  # noqa: E402

PLAYS = [("flopping-violation-committed-by-offensive-shooter-2", "flop", "Ruled a flop by the shooter"),
         ("blocking-secondary-defender-moves-into-path-of-airborne-shooter-after-upward-motion-starts", "blocking",
          "Ruled a blocking foul"),
         ("offensive-foul-ra-does-not-apply-shooter-wards-off-with-off-arm-2", "offensive", "Ruled an offensive foul")]
out = {}
for vid, key, title in PLAYS:
    r, info = pack.load(f"data/poses/{vid}.npz")
    row = features.analyse_repaired(r, info)
    fps = r["fps"]
    kp = sk.fill(r["kp"], int(0.25 * fps))
    a, o = int(row["reactor_track"]), int(row["other_track"])
    t_c = row["contact_time_s"] * fps
    i0, i1 = max(int(t_c - 1.2 * fps), 0), min(int(t_c + 1.2 * fps), kp.shape[1])
    pts = kp[[a, o], i0:i1].reshape(-1, 2)
    pts = pts[~np.isnan(pts).any(1)]
    pad = 0.55 * row["body_px"]
    x0, y0, x1, y1 = pts[:, 0].min() - pad, pts[:, 1].min() - pad, pts[:, 0].max() + pad, pts[:, 1].max() + pad
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    w = max(w, h * 1.5)          # 3:2 viewport
    h = w / 1.5
    x0, y0 = cx - w / 2, cy - h / 2
    seg = (kp[:, i0:i1] - [x0, y0]) / w * 1000
    inside = np.nanmean((seg[..., 0] > -50) & (seg[..., 0] < 1050) & (seg[..., 1] > -50) & (seg[..., 1] < 720), axis=(1, 2))
    seen = (~np.isnan(seg[..., 0])).mean(axis=(1, 2))
    keep = [n for n in range(len(seg)) if n in (a, o) or (inside[n] > 0.5 and seen[n] > 0.3)]
    q = np.where(np.isnan(seg[keep]), -1, np.round(seg[keep])).astype(int)
    out[key] = dict(title=title, fps=round(fps, 2), tc=round(t_c - i0, 2), latency=round(row["latency_ms"], 1),
                    mag=round(row["mag_ratio"], 2), dir=round(row["dir_cos"], 2), init=round(row["initiator_index"], 2),
                    reactor=keep.index(a), other=keep.index(o), body=round(row["body_px"] / w * 1000),
                    kp=q.reshape(len(keep), i1 - i0, 34).tolist())
    print(key, q.shape)
Path("results/real/replay/plays.js").write_text("window.PLAYS=" + json.dumps(out, separators=(",", ":")) + ";\n")
