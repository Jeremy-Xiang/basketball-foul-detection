"""Two follow-up experiments on the stored poses. Both were specified before they were run, and each was run once.

1. Contact localisation. The league's editors freeze each teaching clip just before the foul. That is a human mark
   of WHEN the contact happens. Here the freeze is hidden from the pipeline: it ranks every contact between
   opponents in the six seconds of play around it and we ask whether its top choice lands where the editors
   pointed (from 0.2 s before the freeze to 1.3 s of play after it, the window fixed in edited.WINDOW_S).

2. Learned baseline. A classifier trained directly on the two players' keypoint trajectories around the contact,
   compared with the hand-built features on exactly the same clips.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import edited, pack, skeleton as sk
from .contact import find_events
from .features import EXTRA, FEATURES, LIMB
from .smooth import interp_nan


def _candidates(r):
    """Every plausible contact in the clip, best first: opponents, closing on each other, player-sized."""
    if r["kp"].shape[0] < 2:
        return []
    evs = find_events(r["kp"], r["fps"], r["shot"])
    ext = edited.person_extent(r["raw"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sizes = np.sort(np.nanmedian(ext, axis=1))
    sizes = sizes[~np.isnan(sizes)]
    player = np.median(sizes[-6:]) if len(sizes) else np.nan
    return [e for e in evs if e["closing"] >= edited.MIN_CLOSING and edited._opponents(r, e)
            and (np.isnan(player) or e["H"] >= 0.6 * player)]


def localisation(poses="data/poses", seed=0):
    lo, hi = edited.WINDOW_S
    rows = []
    for p in sorted(Path(poses).glob("*.npz")):
        r, info = pack.load(p)
        ff = info["freeze_frame"]
        if ff is None:
            continue
        fps, T = r["fps"], r["raw"].shape[1]
        cand = _candidates(r)
        off = np.array([(e["frame"] - ff) / fps for e in cand])
        inwin = (off >= lo) & (off <= hi)
        rows.append(dict(video_id=p.stem, n_candidates=len(cand),
                         top_offset_s=float(off[0]) if len(off) else np.nan,
                         top1=bool(inwin[0]) if len(off) else False, top3=bool(inwin[:3].any()) if len(off) else False,
                         random_pick=float(inwin.mean()) if len(off) else 0.0,   # a random candidate from this clip
                         uniform=float((min(hi, T / fps - ff / fps) - max(lo, -ff / fps)) * fps / T)))
    d = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    boot = [d.top1.to_numpy()[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    has = d[d.n_candidates > 0]
    return dict(clips=int(len(d)), clips_with_a_candidate=int(len(has)), median_candidates=float(has.n_candidates.median()),
                top1_hit=float(d.top1.mean()), top1_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                top3_hit=float(d.top3.mean()), random_candidate_hit=float(d.random_pick.mean()),
                uniform_time_hit=float(d.uniform.mean()),
                top1_hit_given_candidate=float(has.top1.mean()), random_hit_given_candidate=float(has.random_pick.mean()),
                median_offset_s=float(has.top_offset_s.median()),
                offsets=[round(float(x), 3) for x in has.top_offset_s]), d


N_STEPS, SPAN_S = 12, (-0.5, 0.6)


def pair_descriptor(r, row):
    """[2 players x N_STEPS x 17 keypoints x 2] positions around the contact, in body heights, centred on the pair
    at contact and mirrored so the reactor starts on the left. Missing keypoints are NaN."""
    fps = r["fps"]
    a, o = int(row["reactor_track"]), int(row["other_track"])
    H = float(row["body_px"])
    kp = sk.fill(r["kp"], int(0.25 * fps))[[a, o]] / H
    T = kp.shape[1]
    t_c = float(row["contact_time_s"]) * fps
    ts = np.clip(t_c + np.linspace(SPAN_S[0], SPAN_S[1], N_STEPS) * fps, 0, T - 1)
    flat = kp.reshape(2, T, 34)
    samp = np.stack([np.stack([np.interp(ts, np.arange(T), interp_nan(flat[n], max_gap=T)[:, j]) if
                               np.any(~np.isnan(flat[n][:, j])) else np.full(N_STEPS, np.nan) for j in range(34)], axis=1)
                     for n in range(2)]).reshape(2, N_STEPS, 17, 2)
    i_c = int(np.argmin(np.abs(ts - t_c)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = [np.nanmean(samp[n, i_c][sk.TORSO], axis=0) for n in range(2)]
    mid = np.nanmean(np.stack(c), axis=0)
    samp = samp - mid
    if not np.isnan(c[0][0] + c[1][0]) and c[0][0] > c[1][0]:
        samp[..., 0] *= -1
    return samp


def learned_baseline(poses="data/poses", features_csv="results/real/features.csv", study_csv="data/study_set.csv", seed=0):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    f = pd.read_csv(study_csv, dtype=str).merge(pd.read_csv(features_csv, dtype={"video_id": str}), on="video_id")
    f = f[f.contact_frame.notna() & f.reactor_track.notna()].reset_index(drop=True)
    X = []
    for _, row in f.iterrows():
        r, _ = pack.load(Path(poses) / f"{row.video_id}.npz")
        d = pair_descriptor(r, row)
        vel = np.diff(d, axis=1)
        X.append(np.concatenate([d.ravel(), vel.ravel()]))
    X = np.array(X)

    def learned():
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(20, random_state=0),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))

    def hand():
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))

    def cv(model_fn, Xs, y):
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs, y):
            pred[te] = model_fn().fit(Xs[tr], y[tr]).predict(Xs[te])
        return pred

    def score(y, pred, other=None):
        rng = np.random.default_rng(seed)
        boot, diff = [], []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2:
                b = balanced_accuracy_score(y[i], pred[i])
                boot.append(b)
                if other is not None:
                    diff.append(b - balanced_accuracy_score(y[i], other[i]))
        out = dict(balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                   ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
        if other is not None:   # paired bootstrap: this model minus the learned baseline, same resampled clips
            out["minus_learned"] = float(np.mean(diff))
            out["minus_learned_ci95"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
        return out

    tasks = {"offense_vs_defense": {"offense": ["offense"], "defense": ["defense"]},
             "foul_vs_legal": {"foul": ["offense", "defense"], "legal": ["legal", "not_flop"]}}
    out = {}
    for name, classes in tasks.items():
        lookup = {v: k for k, vals in classes.items() for v in vals}
        m = f.study_class.isin(list(lookup)).to_numpy()
        y = f.study_class[m].map(lookup).to_numpy()
        res = dict(n=int(m.sum()), counts={k: int((y == k).sum()) for k in sorted(set(y))},
                   majority_accuracy=float(max((y == k).mean() for k in set(y))),
                   measurable_share=float((f.measurable[m].astype(str) == "True").mean()))
        p_l = cv(learned, X[m], y)
        res["learned_pose_sequence"] = score(y, p_l)
        res["four_features"] = score(y, cv(hand, f.loc[m, FEATURES].to_numpy(float), y), p_l)
        res["thirteen_features"] = score(y, cv(hand, f.loc[m, FEATURES + EXTRA + LIMB].to_numpy(float), y), p_l)
        out[name] = res
    out["input_dimensions"] = int(X.shape[1])
    return out


def run(out="results/real/experiments.json"):
    loc, table = localisation()
    res = dict(contact_localisation=loc, learned_baseline=learned_baseline())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    table.to_csv(Path(out).with_name("localisation.csv"), index=False)
    return res
