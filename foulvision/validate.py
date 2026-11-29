"""Instrument validation on synthetic collisions (see synth.py for what this does and does not show)."""
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import features, model, pose, synth
from .model import PALETTE


def _row(sim, tr, fps):
    t = sim["truth"]
    rows = features.analyse(tr)
    base = dict(cls=t["label"], true_latency=t["latency_ms"], true_init=t["initiator_index"], true_mag=t["mag_ratio"],
                true_dir=t["dir_cos"], pan=t["pan"], found=bool(rows))
    if not rows:
        return base
    r = rows[0]
    base.update({k: r.get(k) for k in features.FEATURES + features.EXTRA + ["quality", "measurable"]})
    base.update(pair_ok={r["reactor_track"], r["other_track"]} == {0, 1}, roles_ok=r["reactor_track"] == 0,
                onset_err_ms=(r["contact_time_s"] - t["t_c"] / fps) * 1000)
    return base


def batch(n, seed=0, stabilise="oracle", **kw):
    rng = np.random.default_rng(seed)
    fps = kw.get("fps", 30)
    return pd.DataFrame([_row(s, synth.to_tracks(s, stabilise), fps) for s in (synth.simulate(rng, **kw) for _ in range(n))])


def summarise(df):
    g = df[df.found & (df.pair_ok == True) & (df.roles_ok == True)]  # noqa: E712
    clear = g[g.true_init.abs() > 0.3]
    return dict(n=int(len(df)), event_found=float(df.found.mean()),
                pair_correct=float((df.pair_ok == True).sum() / max(df.found.sum(), 1)),  # noqa: E712
                roles_correct=float(len(g) / max(df.found.sum(), 1)),
                onset_mae_ms=float(g.onset_err_ms.abs().mean()), onset_bias_ms=float(g.onset_err_ms.mean()),
                latency_mae_ms=float((g.latency_ms - g.true_latency).abs().mean()),
                latency_median_abs_ms=float((g.latency_ms - g.true_latency).abs().median()),
                latency_sign_acc=float((np.sign(g.latency_ms) == np.sign(g.true_latency))[g.true_latency.abs() > 30].mean()),
                initiator_sign_acc=float((np.sign(clear.initiator_index) == np.sign(clear.true_init)).mean()),
                mag_mae=float((g.mag_ratio - g.true_mag).abs().mean()),
                mag_exceeds_1_acc=float(((g.mag_ratio > 1) == (g.true_mag > 1)).mean()),
                dir_mae=float((g.dir_cos - g.true_dir).abs().mean()))


def rendered(n=24, seed=100, pan_std=150.0):
    """Full pipeline on rendered video: real cut detection, camera stabilisation and tracking; pose is simulated."""
    rng = np.random.default_rng(seed)
    out = []
    with tempfile.TemporaryDirectory() as d:
        for k in range(n):
            sim = synth.simulate(rng, n_bystanders=5, pan_std=pan_std)
            path = Path(d) / f"c{k}.mp4"
            backend = synth.render(sim, path, seed=k)
            tr = pose.extract(path, backend)
            t = sim["truth"]
            rows = features.analyse(tr)
            rec = dict(found=bool(rows), n_tracks=tr["kp"].shape[0], n_people=sim["obs"].shape[0], pan=t["pan"],
                       inlier=float(tr["inlier"].mean()))
            if rows:
                r = rows[0]
                i = r["contact_frame"]

                def who(n_):
                    dist = [np.nanmean(np.linalg.norm(tr["raw"][n_, i] - sim["obs"][m, i], axis=1)) for m in range(sim["obs"].shape[0])]
                    return int(np.nanargmin(dist))
                rec.update(pair_ok=(who(r["reactor_track"]), who(r["other_track"])) == (0, 1),
                           latency_err=r["latency_ms"] - t["latency_ms"],
                           init_ok=bool(np.sign(r["initiator_index"]) == np.sign(t["initiator_index"])),
                           mag_err=r["mag_ratio"] - t["mag_ratio"])
            out.append(rec)
    df = pd.DataFrame(out)
    g = df[df.found & (df.pair_ok == True)]  # noqa: E712
    return dict(n=int(n), mean_pan_px_s=float(df.pan.mean()), event_found=float(df.found.mean()),
                pair_correct=float(len(g) / max(df.found.sum(), 1)),
                tracks_equal_people=float((df.n_tracks == df.n_people).mean()),
                camera_inlier_ratio=float(df.inlier.mean()), latency_mae_ms=float(g.latency_err.abs().mean()),
                initiator_sign_acc=float(g.init_ok.mean()), mag_mae=float(g.mag_err.abs().mean()))


def plots(res, out_dir):
    out_dir = Path(out_dir)
    noise, cam = res["noise_sweep"], res["camera_sweep"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), constrained_layout=True)
    for fps, col in ((30, PALETTE[0]), (60, PALETTE[1])):
        rows = [v for v in noise.values() if v["fps"] == fps]
        x = [100 * v["sigma_px"] / 195 for v in rows]
        axes[0].plot(x, [v["latency_mae_ms"] for v in rows], "o-", color=col, label=f"{fps} fps")
        axes[1].plot(x, [100 * v["initiator_sign_acc"] for v in rows], "o-", color=col, label=f"{fps} fps")
        axes[2].plot(x, [v["mag_mae"] for v in rows], "o-", color=col, label=f"{fps} fps")
    axes[0].axhline(1000 / 30, color="k", ls="--", lw=0.8)
    axes[0].text(0.05, 1000 / 30 - 2.6, "one frame at 30 fps", fontsize=8)
    axes[0].set_ylim(0, 38)
    axes[1].set_ylim(50, 101)
    axes[2].set_ylim(0, 0.2)
    for a, yl in zip(axes, ("reaction latency error, mean abs (ms)", "who-closed-the-gap sign correct (%)",
                            "reaction / closing ratio error, mean abs")):
        a.set_xlabel("pose noise (% of body height)")
        a.set_ylabel(yl)
        a.legend(frameon=False, fontsize=9, loc="upper left" if a is axes[2] else "lower right")
    fig.suptitle("Measurement accuracy on synthetic collisions with known ground truth")
    fig.savefig(out_dir / "noise_sweep.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    for mode, col, lab in (("none", PALETTE[1], "no stabilisation"), ("oracle", PALETTE[0], "camera motion removed")):
        rows = [v for v in cam.values() if v["stabilise"] == mode]
        axes[0].plot([v["pan_std"] for v in rows], [100 * v["initiator_sign_acc"] for v in rows], "o-", color=col, label=lab)
        axes[1].plot([v["pan_std"] for v in rows], [v["latency_mae_ms"] for v in rows], "o-", color=col, label=lab)
    axes[0].axhline(50, color="k", ls="--", lw=0.8)
    axes[0].text(420, 51.5, "coin flip", fontsize=8)
    axes[0].set_ylim(45, 102)
    axes[0].set_ylabel("who-closed-the-gap sign correct (%)")
    axes[0].set_title("Direction of approach needs stabilisation")
    axes[1].set_ylim(0, 38)
    axes[1].set_ylabel("reaction latency error, mean abs (ms)")
    axes[1].set_title("Timing does not")
    for a in axes:
        a.set_xlabel("camera pan speed, std (px/s)")
        a.legend(frameon=False, fontsize=9, loc="center left" if a is axes[0] else "upper left")
    fig.savefig(out_dir / "camera_sweep.png")
    plt.close(fig)


def run(out_dir="results/synthetic", n=400, quick=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if quick:
        n = 80
    res = dict(note="Synthetic collisions with known ground truth. Validates the measurement code only.", n_per_setting=n)

    # A. accuracy against pose noise and frame rate (body height ~195 px, so 2 px ~ 1% of body height)
    noise = {}
    for fps in (30, 60):
        for sig in (0.0, 1.0, 2.5, 4.0, 6.0, 9.0):
            noise[f"fps{fps}_sigma{sig}"] = dict(fps=fps, sigma_px=sig, **summarise(batch(n, seed=1, fps=fps, sigma_px=sig)))
    res["noise_sweep"] = noise
    # B. camera motion: what an uncompensated pan does to "who moved into whom"
    cam = {}
    for pan in (0, 60, 150, 300, 500):
        for mode in ("none", "oracle"):
            cam[f"pan{pan}_{mode}"] = dict(pan_std=pan, stabilise=mode, **summarise(batch(n, seed=2, stabilise=mode, pan_std=float(pan))))
    res["camera_sweep"] = cam
    # C. the simulated classes are separable by construction; this checks the features carry them through noise
    df = batch(3 * n, seed=3)
    d = df[df.found & (df.measurable == True)].copy()  # noqa: E712
    res["classification"] = model.task_report(d, "cls", out_dir, "synthetic", "Synthetic classes (separable by construction)", group=None)
    d.to_csv(out_dir / "features.csv", index=False)

    # D. end to end on rendered video
    res["rendered_pipeline"] = rendered(8 if quick else 24)
    json.dump(res, open(out_dir / "metrics.json", "w"), indent=1, default=float)
    plots(res, out_dir)
    return res
