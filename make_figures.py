"""Generate the result figures (SVG, no matplotlib) from the synthetic Task-1 demo scene."""
import numpy as np
from pingmapper_confidence.demo import make_scene
from pingmapper_confidence.confidence import (
    summarize_patch, optimize_thresholds, apply_threshold, UNKNOWN,
)
from pingmapper_confidence.viz import precision_vs_threshold_svg, confidence_scatter_svg

CLS = "cobble_boulder"

probs, truth = make_scene()
summaries = [summarize_patch(pid, p) for pid, p in probs.items()]
opt_t = optimize_thresholds(summaries, truth)[CLS]

grid = [round(float(t), 2) for t in np.arange(0, 1.0001, 0.05)]
prec, unk = [], []
for t in grid:
    calls = [(apply_threshold(s, {CLS: t}), truth[s.patch_id]) for s in summaries]
    tp = sum(1 for c, a in calls if c == CLS and a == CLS)
    fp = sum(1 for c, a in calls if c == CLS and a != CLS)
    prec.append(tp / (tp + fp) if (tp + fp) else 1.0)
    unk.append(sum(1 for c, _ in calls if c == UNKNOWN) / len(calls))
precision_vs_threshold_svg(grid, prec, unk, opt_t, "figures/precision_vs_threshold.svg")

items = sorted(summaries, key=lambda s: s.confidence)
n = len(items)
confident, confuser = [], []
for i, s in enumerate(items):
    pt = (i / (n - 1), s.confidence)
    (confuser if s.patch_id.startswith("confuser") else confident).append(pt)
confidence_scatter_svg(confident, confuser, opt_t, "figures/confidence_scatter.svg")
print(f"figures written. optimized cobble threshold = {opt_t:.2f}")
