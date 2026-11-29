"""Classification, abstention and figures on top of the feature table."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import EXTRA, FEATURES, LIMB

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]  # Okabe-Ito, colour-blind safe
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.bbox": "tight"})


def _models():
    return {"logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                      LogisticRegression(max_iter=2000, class_weight="balanced")),
            "boosted_trees": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                            class_weight="balanced", random_state=0)}


def oof_proba(X, y, groups=None, seed=0, n_splits=5):
    """Out-of-fold class probabilities for each model. Folds never split a game across train and test."""
    classes = np.unique(y)
    n_splits = int(min(n_splits, np.bincount(np.searchsorted(classes, y)).min()))
    if groups is not None and len(np.unique(groups)) >= n_splits:
        folds = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y))
    out = {}
    for name, mdl in _models().items():
        P = np.zeros((len(y), len(classes)))
        for tr, te in folds:
            P[te] = mdl.fit(X[tr], y[tr]).predict_proba(X[te])
        out[name] = P
    return out, classes


def _scores(y, P, classes):
    pred = classes[P.argmax(1)]
    s = dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)))
    try:
        s["auc"] = float(roc_auc_score(y, P[:, 1]) if len(classes) == 2 else roc_auc_score(y, P, multi_class="ovr"))
    except ValueError:
        s["auc"] = float("nan")
    return s


def _boot_ci(y, P, classes, key, n=500, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < len(classes):
            continue
        vals.append(_scores(y[i], P[i], classes)[key])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def evaluate(df, label, feats, group=None, quality="quality", seed=0):
    """Cross-validated evaluation of one task. df must already be restricted to the rows of the task."""
    df = df.reset_index(drop=True)
    y = df[label].astype(str).to_numpy()
    X = df[feats].to_numpy(float)
    groups = df[group].astype(str).to_numpy() if group and group in df else None
    P, classes = oof_proba(X, y, groups, seed)
    counts = {c: int((y == c).sum()) for c in classes}
    res = dict(n=int(len(y)), classes=list(classes), counts=counts, features=list(feats),
               majority_accuracy=float(max(counts.values()) / len(y)), chance_balanced=1.0 / len(classes), models={})
    for name, p in P.items():
        s = _scores(y, p, classes)
        s["balanced_accuracy_ci95"] = _boot_ci(y, p, classes, "balanced_accuracy", seed=seed)
        s["confusion"] = confusion_matrix(y, classes[p.argmax(1)], labels=classes).tolist()
        res["models"][name] = s
    best = max(res["models"], key=lambda k: res["models"][k]["balanced_accuracy"])
    res["best_model"] = best
    # single-feature discrimination: AUC of each feature alone (binary tasks), direction-free
    if len(classes) == 2:
        fa = {}
        for f in feats:
            v = df[f].to_numpy(float)
            ok = ~np.isnan(v)
            if ok.sum() > 10 and len(np.unique(y[ok])) == 2:
                a = roc_auc_score(y[ok] == classes[1], v[ok])
                fa[f] = dict(auc=float(max(a, 1 - a)), higher_in=str(classes[1] if a >= 0.5 else classes[0]))
        res["single_feature_auc"] = fa
    # abstention: keep only the most measurable plays and see what accuracy that buys
    if quality in df:
        q = df[quality].to_numpy(float)
        order = np.argsort(-np.nan_to_num(q, nan=-1))
        pred = classes[P[best].argmax(1)]
        cov = []
        for frac in np.linspace(0.2, 1.0, 9):
            k = max(int(round(frac * len(y))), 5)
            idx = order[:k]
            cov.append(dict(coverage=float(frac), n=int(k), accuracy=float(accuracy_score(y[idx], pred[idx])),
                            balanced_accuracy=float(balanced_accuracy_score(y[idx], pred[idx]))))
        res["coverage_curve"] = cov
    return res, P[best], classes


# ---------------------------------------------------------------- figures

def fig_scatter(df, label, path, title):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for c, col in zip(sorted(df[label].dropna().unique()), PALETTE):
        d = df[df[label] == c]
        ax.scatter(d.latency_ms, d.mag_ratio, s=14, alpha=0.6, color=col, label=f"{c} (n={len(d)})", linewidths=0)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("reaction latency after first touch (ms)")
    ax.set_ylabel("reaction magnitude / closing speed")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_hist(df, label, feat, path, xlabel, title):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    v = df[feat].dropna()
    bins = np.linspace(v.quantile(0.01), v.quantile(0.99), 31)
    for c, col in zip(sorted(df[label].dropna().unique()), PALETTE):
        ax.hist(df[df[label] == c][feat].dropna(), bins=bins, alpha=0.55, color=col, label=str(c), density=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_coverage(res, path, title):
    c = res["coverage_curve"]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot([x["coverage"] * 100 for x in c], [x["balanced_accuracy"] * 100 for x in c], "o-", color=PALETTE[0])
    ax.axhline(100 * res["chance_balanced"], color="k", lw=0.8, ls="--", label="chance")
    ax.set_xlabel("plays called (%), most measurable first")
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_feature_auc(res, path, title):
    fa = res.get("single_feature_auc", {})
    if not fa:
        return
    names = sorted(fa, key=lambda k: fa[k]["auc"])
    fig, ax = plt.subplots(figsize=(5.8, 0.36 * len(names) + 1.4))
    ax.barh(names, [fa[n]["auc"] for n in names], color=[PALETTE[0] if n in FEATURES else "#9aa5ad" for n in names])
    ax.axvline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUC of the feature on its own (0.5 = uninformative)")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def fig_confusion(res, path, title):
    m = res["models"][res["best_model"]]
    cm = np.array(m["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(0.9 * len(cm) + 2.4, 0.9 * len(cm) + 1.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(cm)), res["classes"], rotation=20, ha="right")
    ax.set_yticks(range(len(cm)), res["classes"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def task_report(df, label, out_dir, name, title, group="game_id", feats=None):
    """Run one task on three nested feature sets and write its figures. Returns the metrics dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core, _, _ = evaluate(df, label, FEATURES, group)
    extra, _, _ = evaluate(df, label, FEATURES + EXTRA, group)
    full_feats = feats or FEATURES + EXTRA + LIMB
    full, _, _ = evaluate(df, label, full_feats, group)
    fig_scatter(df, label, out_dir / f"{name}_scatter.png", title)
    fig_hist(df, label, "initiator_index", out_dir / f"{name}_initiator.png",
             "initiator index  (-1: the other player closed the gap,  +1: the reactor did)", title)
    fig_hist(df, label, "latency_ms", out_dir / f"{name}_latency.png", "reaction latency after first touch (ms)", title)
    fig_coverage(full, out_dir / f"{name}_coverage.png", title)
    fig_feature_auc(full, out_dir / f"{name}_feature_auc.png", title)
    fig_confusion(full, out_dir / f"{name}_confusion.png", title)
    return dict(four_features=core, plus_extra=extra, all_features=full)


# (task name, title, {class label: [study_class values]}). A task runs when both sides have enough clips.
TASKS = [
    ("offense_vs_defense", "Who was responsible: offence vs defence",
     {"offense": ["offense"], "defense": ["defense"]}),
    ("flop_vs_not_flop", "League ruling: flop vs not a flop", {"flop": ["flop"], "not_flop": ["not_flop"]}),
    ("flop_vs_foul", "Flop vs genuine foul", {"flop": ["flop"], "foul": ["offense", "defense"]}),
    ("foul_vs_legal", "Foul vs legal contact", {"foul": ["offense", "defense"], "legal": ["legal", "not_flop"]}),
    ("foul_vs_no_call", "Whistle vs no whistle", {"foul": ["offense", "defense"], "no_call": ["no_call"]}),
]


def real_report(features_csv="results/real/features.csv", study_csv="data/study_set.csv", out_dir="results/real",
                min_per_class=8):
    """Evaluate every task the labels support and write metrics.json plus figures."""
    f = pd.read_csv(features_csv, dtype={"video_id": str})
    s = pd.read_csv(study_csv, dtype=str)
    df = s.merge(f, on="video_id", how="inner")  # clips that were actually processed
    found = df.contact_frame.notna()
    meas = found & (df.measurable.astype(str) == "True")
    out = dict(clips=int(len(df)), event_found=int(found.sum()), measurable=int(meas.sum()),
               clips_by_class=df.study_class.value_counts().to_dict(),
               measurable_by_class=df[meas].study_class.value_counts().to_dict(), tasks={}, task_titles={})
    d = df[meas].copy()
    if "tier" in df:
        out["found_by_tier"] = df[found].tier.value_counts().to_dict()
        out["measurable_by_tier"] = d.tier.value_counts().to_dict()
    group = "game_id" if "game_id" in d and d.game_id.nunique() < len(d) else None
    for name, title, classes in TASKS:
        lookup = {v: k for k, vals in classes.items() for v in vals}
        t = d[d.study_class.isin(list(lookup))].copy()
        t["label"] = t.study_class.map(lookup)
        if t.label.nunique() < 2 or t.label.value_counts().min() < min_per_class:
            continue
        out["tasks"][name] = task_report(t, "label", out_dir, name, title, group=group)
        out["task_titles"][name] = title
        # the same task on the clips the strict selection rule found, numbers only
        ts = t[t.tier == "strict"] if "tier" in t else t.iloc[:0]
        if len(ts) and ts.label.nunique() == 2 and ts.label.value_counts().min() >= min_per_class:
            out.setdefault("tasks_strict_only", {})[name] = {
                k: evaluate(ts, "label", fs, group)[0] for k, fs in
                (("four_features", FEATURES), ("all_features", FEATURES + EXTRA + LIMB))}
    # per-class medians: readable even when a class is too small to classify
    out["class_medians"] = d.groupby("study_class")[FEATURES + ["fall_drop", "tilt_change_deg"] + LIMB].median().round(3).to_dict("index")
    g = df[df.l2m_decision.notna()] if "l2m_decision" in df else df.iloc[:0]
    out["l2m_graded"] = dict(n=int(len(g)), rows=g[g.video_id.isin(d.video_id)][["video_id", "l2m_decision", "foul_type"] + FEATURES].round(3).to_dict("records") if len(g) else [])
    flops = d[d.study_class.isin(["flop", "not_flop"])]
    out["flop_rows"] = flops[["video_id", "study_class"] + FEATURES + LIMB].round(3).to_dict("records")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(out_dir) / "metrics.json", "w"), indent=1, default=float)
    return out
