"""Command line entry point: python -m foulvision.cli <command> [options]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cmd_extract(a):
    from . import pose
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = sorted(Path(a.clips).glob("*.mp4"))
    backend = pose.rtmo_backend(a.mode, a.device)
    for i, c in enumerate(clips, 1):
        dest = out / (c.stem + ".npz")
        if dest.exists():
            continue
        try:
            pose.save(dest, pose.extract(c, backend, max_seconds=a.max_seconds or None))
        except Exception as e:  # noqa: BLE001 - one bad clip must not stop a long batch
            print("FAILED", c.name, e)
        if i % 10 == 0:
            print(f"{i}/{len(clips)}")


def cmd_features(a):
    from . import features, pack, pose
    rows = []
    src = Path(a.tracks) if a.tracks else Path(a.poses)
    for p in sorted(src.glob("*.npz")):
        try:
            if a.tracks and a.raw_broadcast:
                r = features.analyse(pose.load(p), first_shot=not a.all_shots)
                row = r[0] if r else {}
            elif a.tracks:
                row = features.analyse_edited(pose.load(p))[0]
            else:
                row = features.analyse_repaired(*pack.load(p))
            rows.append(dict(video_id=p.stem, **row))
        except Exception as e:  # noqa: BLE001 - one bad clip must not stop the batch
            print("FAILED", p.stem, type(e).__name__, e)
            rows.append(dict(video_id=p.stem, selection="error"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} clips, contact event found in {int(df.get('contact_frame', pd.Series(dtype=float)).notna().sum())}")
    if 'selection' in df:
        print(df.selection.value_counts().to_dict())


def cmd_pack(a):
    """Repair every retracked clip and store the part around the freeze in the compact format."""
    from . import edited, pack, pose
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(a.tracks).glob("*.npz")):
        try:
            pack.save(out / p.name, *edited.repair(pose.load(p)))
            n += 1
        except Exception as e:  # noqa: BLE001
            print("FAILED", p.stem, type(e).__name__, e)
    print(n, "clips packed to", out)


def cmd_replay(a):
    """Stick-figure replay of one real play from its stored poses. No video needed."""
    from . import features, pack, viz
    r, info = pack.load(Path(a.poses) / f"{a.video_id}.npz")
    row = features.analyse_repaired(r, info)
    if "contact_frame" not in row:
        raise SystemExit(f"no contact event found in this clip ({row['selection']})")
    viz.replay(r, row, a.out, title=a.title or a.video_id.replace("-", " "))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, indent=1))


def cmd_report(a):
    from . import model
    res = model.real_report(a.features, a.study, a.out)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tasks", "flop_rows", "l2m_graded")}, indent=1, default=str))
    for name, t in res["tasks"].items():
        m = t["all_features"]
        print(name, "n =", m["n"], "| balanced accuracy", round(m["models"][m["best_model"]]["balanced_accuracy"], 3),
              "| majority baseline", round(m["majority_accuracy"], 3))


def cmd_overlay(a):
    from . import features, pose, viz
    tr = pose.load(a.tracks)
    if a.raw_broadcast:
        rows = features.analyse(tr)
        if not rows:
            raise SystemExit("no contact event found in this clip")
        viz.overlay(a.video, tr, rows[0], a.out)
    else:
        row, tr, info = features.analyse_edited(tr)
        if "contact_frame" not in row:
            raise SystemExit(f"no contact event found in this clip ({row['selection']})")
        rows = [row]
        viz.overlay(a.video, tr, row, a.out, keep=info["keep"])
    viz.timeline(tr, rows[0], str(Path(a.out).with_suffix(".png")))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[0].items()}, indent=1))


def cmd_retrack(a):
    from . import pose, retrack
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.tracks).glob("*.npz"))
    for i, p in enumerate(files, 1):
        dest, clip = out / p.name, Path(a.clips) / f"{p.stem}.mp4"
        if dest.exists() or not clip.exists():
            continue
        try:
            pose.save(dest, retrack.retrack(pose.load(p), clip))
        except Exception as e:  # noqa: BLE001
            print("FAILED", p.stem, type(e).__name__, e)
        if i % 20 == 0:
            print(f"{i}/{len(files)}")
    print("retracked:", len(list(out.glob("*.npz"))), "of", len(files))


def cmd_review(a):
    """Contact sheets for a sample of clips, so the chosen play can be checked by eye."""
    from . import features, pose, viz
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    study = pd.read_csv(a.study, dtype=str).set_index("video_id") if Path(a.study).exists() else None
    ids = sorted(p.stem for p in Path(a.tracks).glob("*.npz"))
    cls = {v: (study.study_class.get(v, "") if study is not None else "") for v in ids}
    first = [v for v in ids if cls[v] in ("flop", "not_flop")]
    rest = [v for v in ids if v not in first]
    rng = np.random.default_rng(0)
    pick = first + list(rng.permutation(rest)[:max(a.n - len(first), 0)])
    done = 0
    for v in pick:
        clip = Path(a.clips) / f"{v}.mp4"
        if not clip.exists():
            continue
        try:
            row, r, info = features.analyse_edited(pose.load(Path(a.tracks) / f"{v}.npz"))
            if "contact_frame" in row:
                viz.contact_sheet(clip, r, row, info["keep"], out / f"{cls[v] or 'x'}__{v[:80]}.jpg", label=f"[{cls[v]}] {v}")
                done += 1
        except Exception as e:  # noqa: BLE001
            print("FAILED", v, type(e).__name__, e)
    print(f"{done} contact sheets written to {out}")


def cmd_validate(a):
    from . import validate
    res = validate.run(a.out, a.n, a.quick)
    print(json.dumps(res["noise_sweep"]["fps30_sigma2.5"], indent=1))
    print(json.dumps(res["rendered_pipeline"], indent=1))


def cmd_demo(a):
    """Render one synthetic play of each class and run the whole pipeline on the videos."""
    from . import features, pose, synth, viz
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for cls, name in enumerate(synth.CLASSES):
        sim = synth.simulate(rng, cls=cls, pan_std=120.0)
        while cls == 2 and sim["truth"]["latency_ms"] > -60:  # show a clear reaction-before-contact example
            sim = synth.simulate(rng, cls=cls, pan_std=120.0)
        raw = out / f"{name}_raw.mp4"
        tr = pose.extract(raw, synth.render(sim, raw, seed=cls))
        rows = features.analyse(tr)
        if rows:
            viz.overlay(raw, tr, rows[0], out / f"{name}.mp4")
            viz.timeline(tr, rows[0], out / f"{name}_timeline.png")
            t = sim["truth"]
            print(f"{name}: latency {rows[0]['latency_ms']:+.0f} ms (true {t['latency_ms']:+.0f}), "
                  f"initiator {rows[0]['initiator_index']:+.2f} (true {t['initiator_index']:+.2f}), "
                  f"magnitude {rows[0]['mag_ratio']:.2f} (true {t['mag_ratio']:.2f})")
        raw.unlink()


def main(argv=None):
    p = argparse.ArgumentParser(prog="foulvision")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract", help="pose + stabilisation + tracking for every clip")
    s.add_argument("--clips", default="data/clips"); s.add_argument("--out", default="data/tracks")
    s.add_argument("--mode", default="balanced", choices=["lightweight", "balanced", "performance"])
    s.add_argument("--device", default="cuda")
    s.add_argument("--max-seconds", type=float, default=25.0, help="only process the start of each clip (0 = all)")
    s.set_defaults(fn=cmd_extract)
    s = sub.add_parser("features", help="contact detection + kinematic features")
    s.add_argument("--poses", default="data/poses", help="packed poses shipped with the repository (default)")
    s.add_argument("--tracks", help="use full track files from `retrack` instead of the packed poses")
    s.add_argument("--out", default="results/real/features.csv")
    s.add_argument("--all-shots", action="store_true", help="consider replays too, not only the first showing")
    s.add_argument("--raw-broadcast", action="store_true", help="clips are unedited broadcast (no freeze frames or replays)")
    s.set_defaults(fn=cmd_features)
    s = sub.add_parser("report", help="classification, abstention curve and figures on real clips")
    s.add_argument("--features", default="results/real/features.csv"); s.add_argument("--study", default="data/study_set.csv")
    s.add_argument("--out", default="results/real"); s.set_defaults(fn=cmd_report)
    s = sub.add_parser("overlay", help="annotated video + timeline for one clip")
    s.add_argument("video"); s.add_argument("tracks"); s.add_argument("out")
    s.add_argument("--raw-broadcast", action="store_true"); s.set_defaults(fn=cmd_overlay)
    s = sub.add_parser("retrack", help="second-pass tracking with a jersey-colour gate (fast, no pose model)")
    s.add_argument("--clips", default="data/clips"); s.add_argument("--tracks", default="data/tracks")
    s.add_argument("--out", default="data/tracks2"); s.set_defaults(fn=cmd_retrack)
    s = sub.add_parser("pack", help="store repaired poses around each freeze in a compact format")
    s.add_argument("--tracks", default="data/tracks2"); s.add_argument("--out", default="data/poses")
    s.set_defaults(fn=cmd_pack)
    s = sub.add_parser("replay", help="stick-figure replay of one real play from the packed poses")
    s.add_argument("video_id"); s.add_argument("out"); s.add_argument("--poses", default="data/poses")
    s.add_argument("--title", default=""); s.set_defaults(fn=cmd_replay)
    s = sub.add_parser("review", help="contact-sheet images for a sample of clips")
    s.add_argument("--clips", default="data/clips"); s.add_argument("--tracks", default="data/tracks2")
    s.add_argument("--study", default="data/study_set.csv"); s.add_argument("--out", default="results/real/review")
    s.add_argument("--n", type=int, default=60); s.set_defaults(fn=cmd_review)
    s = sub.add_parser("validate", help="synthetic validation of the measurement code")
    s.add_argument("--out", default="results/synthetic"); s.add_argument("--n", type=int, default=400)
    s.add_argument("--quick", action="store_true"); s.set_defaults(fn=cmd_validate)
    s = sub.add_parser("demo", help="end-to-end demo on rendered synthetic plays (no downloads needed)")
    s.add_argument("--out", default="results/demo"); s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_demo)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
