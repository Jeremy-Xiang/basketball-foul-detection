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
