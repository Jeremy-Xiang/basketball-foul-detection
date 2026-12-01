"""Draw the three inline SVG charts used on the project page from results/real. Run from the repository root:

    python scripts/page_charts.py        # writes results/real/chart_*.svg
"""
import json
from html import escape

import numpy as np
import pandas as pd

M = json.load(open("results/real/metrics.json"))
F = pd.read_csv("data/study_set.csv").merge(pd.read_csv("results/real/features.csv"), on="video_id")
TXT = 'font-family="ui-sans-serif,system-ui,sans-serif"'


def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}" class="chart" '
            f'xmlns="http://www.w3.org/2000/svg" {TXT}>{body}</svg>')


def funnel():
    rows = [("Clips", M["clips"]), ("Freeze frame found", int(F.freeze_found.fillna(False).astype(bool).sum())),
            ("Contact found", M["event_found"]), ("Passed the quality gate", M["measurable"])]
    w, x0, bar_w, rh = 720, 190, 460, 38
    out = []
    for i, (name, n) in enumerate(rows):
        y = 10 + i * rh
        bw = bar_w * n / rows[0][1]
        out.append(f'<text x="{x0 - 12}" y="{y + 17}" text-anchor="end" class="lab">{name}</text>'
                   f'<path d="M{x0},{y} h{bw - 4:.1f} a4,4 0 0 1 4,4 v16 a4,4 0 0 1 -4,4 h-{bw - 4:.1f} z" class="s1">'
                   f'<title>{name}: {n} of {rows[0][1]}</title></path>'
                   f'<text x="{x0 + bw + 8:.1f}" y="{y + 17}" class="val">{n}</text>')
    return svg(w, 10 + len(rows) * rh, "".join(out), "Clips surviving each stage: " + ", ".join(f"{a} {b}" for a, b in rows))


def forest():
    names = {"offense_vs_defense": "Offence vs defence", "foul_vs_legal": "Foul vs legal contact"}
    sets = [("four_features", "4 features"), ("all_features", "13 features")]
    w, x0, x1, rh = 720, 250, 690, 40
    def X(v):
        return x0 + (x1 - x0) * (v - 0.2) / 0.8
    out = [f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="22" y2="{8 + 4 * rh}" class="grid"/>'
           f'<text x="{X(v):.1f}" y="{8 + 4 * rh + 18}" text-anchor="middle" class="tick">{int(v * 100)}%</text>'
           for v in (0.2, 0.4, 0.6, 0.8, 1.0)]
    out.append(f'<line x1="{X(.5):.1f}" x2="{X(.5):.1f}" y1="16" y2="{8 + 4 * rh}" class="ref"/>'
               f'<text x="{X(.5):.1f}" y="11" text-anchor="middle" class="tick">chance (50%)</text>')
    i = 0
    for t, tn in names.items():
        for k, kn in sets:
            r = M["tasks"][t][k]
            m = r["models"][r["best_model"]]
            lo, hi = m["balanced_accuracy_ci95"]
            y = 22 + i * (rh - 3) + (rh - 3) / 2
            tip = f'{tn}, {kn}: {m["balanced_accuracy"]:.0%} (95% interval {lo:.0%} to {hi:.0%}), n = {r["n"]}'
            out.append(f'<text x="{x0 - 14}" y="{y - 2:.1f}" text-anchor="end" class="lab">{tn}</text>'
                       f'<text x="{x0 - 14}" y="{y + 13:.1f}" text-anchor="end" class="tick">{kn}, n = {r["n"]}</text>'
                       f'<g><title>{tip}</title><line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y}" y2="{y}" class="whisk"/>'
                       f'<circle cx="{X(m["balanced_accuracy"]):.1f}" cy="{y}" r="6" class="s1 ring"/></g>'
                       f'<text x="{X(hi) + 10:.1f}" y="{y + 4.5:.1f}" class="val">{m["balanced_accuracy"]:.0%}</text>')
            i += 1
    return svg(w, 8 + 4 * rh + 28, "".join(out), "Balanced accuracy with 95% intervals for each task")


def direction():
    d = F[F.measurable.astype(str) == "True"]
    rows = [("defense", "Foul on the defence"), ("offense", "Foul on the offence"), ("legal", "Legal contact"),
            ("not_flop", "Ruled not a flop"), ("flop", "Ruled a flop")]
    w, x0, x1, rh = 720, 190, 690, 40
    def X(v):
        return x0 + (x1 - x0) * (v + 1) / 2
    hgt = 8 + len(rows) * rh
    out = [f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="8" y2="{hgt}" class="{"ref" if v == 0 else "grid"}"/>'
           f'<text x="{X(v):.1f}" y="{hgt + 18}" text-anchor="middle" class="tick">{v:+.1f}</text>' for v in (-1, -.5, 0, .5, 1)]
    out.append(f'<text x="{X(-1)}" y="{hgt + 36}" class="tick">moved toward the other player</text>'
               f'<text x="{X(1)}" y="{hgt + 36}" text-anchor="end" class="tick">moved the way he was pushed</text>')
    rng = np.random.default_rng(0)
    for i, (c, name) in enumerate(rows):
        v = d[d.study_class == c]
        y = 8 + i * rh + rh / 2
        out.append(f'<text x="{x0 - 14}" y="{y - 2:.1f}" text-anchor="end" class="lab">{name}</text>'
                   f'<text x="{x0 - 14}" y="{y + 13:.1f}" text-anchor="end" class="tick">n = {len(v)}</text>')
        for _, r in v.iterrows():
            out.append(f'<circle cx="{X(r.dir_cos):.1f}" cy="{y + rng.uniform(-9, 9):.1f}" r="5" class="s1 ring dot">'
                       f'<title>{escape(r.video_id.replace("-", " "))}: {r.dir_cos:+.2f}</title></circle>')
        med = X(v.dir_cos.median())
        out.append(f'<line x1="{med:.1f}" x2="{med:.1f}" y1="{y - 15}" y2="{y + 15}" class="med"><title>median {v.dir_cos.median():+.2f}</title></line>')
    return svg(w, hgt + 44, "".join(out), "Direction consistency of every measurable clip, by league ruling")


if __name__ == "__main__":
    for name, fn in (("funnel", funnel), ("forest", forest), ("direction", direction)):
        open(f"results/real/chart_{name}.svg", "w").write(fn())
        print("wrote", name)


def comparison():
    """Learned baseline against the four features, with 95% intervals (results/real/experiments.json)."""
    E = json.load(open("results/real/experiments.json"))["learned_baseline"]
    tasks = [("foul_vs_legal", "Foul vs legal contact"), ("offense_vs_defense", "Offence vs defence")]
    models = [("learned_pose_sequence", "Learned on raw poses", "s2"), ("four_features", "Our four features", "s1")]
    w, x0, x1, rh = 720, 250, 690, 34

    def X(v):
        return x0 + (x1 - x0) * v
    out = [f'<line x1="{X(.5):.1f}" x2="{X(.5):.1f}" y1="16" y2="{30 + 4 * rh + 18}" class="ref"/>'
           f'<text x="{X(.5):.1f}" y="11" text-anchor="middle" class="tick">chance (50%)</text>']
    y = 26
    for t, tn in tasks:
        for i, (k, kn, cls) in enumerate(models):
            r = E[t][k]
            v, (lo, hi) = r["balanced_accuracy"], r["ci95"]
            tip = f"{tn}, {kn}: {v:.0%} (95% interval {lo:.0%} to {hi:.0%}), {E[t]['n']} clips"
            if i == 0:
                out.append(f'<text x="{x0 - 14}" y="{y + rh - 4}" text-anchor="end" class="lab">{tn}</text>'
                           f'<text x="{x0 - 14}" y="{y + rh + 12}" text-anchor="end" class="tick">{E[t]["n"]} clips</text>')
            bw = X(v) - x0
            out.append(f'<g><title>{tip}</title>'
                       f'<path d="M{x0},{y} h{bw - 4:.1f} a4,4 0 0 1 4,4 v{rh - 14} a4,4 0 0 1 -4,4 h-{bw - 4:.1f} z" class="{cls}"/>'
                       f'<line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y + (rh - 6) / 2}" y2="{y + (rh - 6) / 2}" class="err"/></g>'
                       f'<text x="{X(hi) + 10:.1f}" y="{y + (rh - 6) / 2 + 4.5}" class="val">{v:.0%}</text>')
            y += rh
        y += 18
    leg = (f'<rect x="{x0}" y="{y}" width="12" height="12" rx="2" class="s1"/><text x="{x0 + 18}" y="{y + 10.5}" class="tick">Our four features</text>'
           f'<rect x="{x0 + 150}" y="{y}" width="12" height="12" rx="2" class="s2"/><text x="{x0 + 168}" y="{y + 10.5}" class="tick">Learned on raw poses</text>'
           f'<line x1="{x0 + 320}" x2="{x0 + 344}" y1="{y + 6}" y2="{y + 6}" class="err"/><text x="{x0 + 350}" y="{y + 10.5}" class="tick">95% interval</text>')
    return svg(w, y + 20, "".join(out) + leg, "Balanced accuracy of the learned baseline and the four features on the same clips")


def offsets():
    """Where the pipeline's top-ranked contact falls relative to the editors' freeze, with the freeze hidden."""
    L = json.load(open("results/real/experiments.json"))["contact_localisation"]
    off = np.array(L["offsets"])
    edges = np.arange(-2.5, 3.51, 0.25)
    cnt, _ = np.histogram(off, edges)
    w, x0, x1, y0, y1 = 720, 50, 700, 20, 190

    def X(v):
        return x0 + (x1 - x0) * (v + 2.5) / 6.0

    def Y(c):
        return y1 - (y1 - y0) * c / max(cnt.max(), 1)
    out = [f'<rect x="{X(-.2):.1f}" y="{y0 - 6}" width="{X(1.3) - X(-.2):.1f}" height="{y1 - y0 + 6}" class="band"/>'
           f'<text x="{(X(-.2) + X(1.3)) / 2:.1f}" y="{y0 + 8}" text-anchor="middle" class="tick">where the editors pointed</text>']
    for c in (5, 10, 15):
        if c <= cnt.max():
            out.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(c):.1f}" y2="{Y(c):.1f}" class="grid"/>'
                       f'<text x="{x0 - 8}" y="{Y(c) + 4:.1f}" text-anchor="end" class="tick">{c}</text>')
    for a, c in zip(edges[:-1], cnt):
        if c:
            inside = a >= -0.25 and a + 0.25 <= 1.31
            bw = X(a + 0.25) - X(a) - 2
            out.append(f'<path d="M{X(a) + 1:.1f},{y1} v-{y1 - Y(c) - 3:.1f} a3,3 0 0 1 3,-3 h{bw - 6:.1f} a3,3 0 0 1 3,3 v{y1 - Y(c) - 3:.1f} z" '
                       f'class="{"s1" if inside else "s2"} vbar"><title>{a:+.2f} to {a + 0.25:+.2f} s from the freeze: {c} clips</title></path>')
    out.append(f'<line x1="{x0}" x2="{x1}" y1="{y1}" y2="{y1}" class="grid"/><line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{y0 - 6}" y2="{y1 + 4}" class="ref"/>')
    for v in (-2, -1, 0, 1, 2, 3):
        out.append(f'<text x="{X(v):.1f}" y="{y1 + 18}" text-anchor="middle" class="tick">{v:+d} s</text>')
    out.append(f'<text x="{X(0):.1f}" y="{y1 + 36}" text-anchor="middle" class="tick">freeze frame</text>'
               f'<text x="{x1}" y="{y1 + 36}" text-anchor="end" class="tick">later in the clip</text>')
    return svg(w, y1 + 44, "".join(out), "Histogram of where the pipeline's top contact falls relative to the freeze frame")


if __name__ == "__main__":
    for name, fn in (("comparison", comparison), ("offsets", offsets)):
        open(f"results/real/chart_{name}.svg", "w").write(fn())
        print("wrote", name)
