"""
viz.py — tiny dependency-free SVG charts for the Task-1 demo result.

No matplotlib: a USGS evaluator can regenerate every figure with only numpy installed. SVG renders
natively in GitHub READMEs. Two charts tell the story:
  • precision / "Unknown"-rate vs. confidence threshold (the optimization),
  • per-patch confidence coloured by truth, with the chosen threshold (why it works).
"""
from __future__ import annotations

W, H = 720, 420
ML, MR, MT, MB = 70, 150, 48, 56          # margins (right margin holds the legend)
PW, PH = W - ML - MR, H - MT - MB         # plot area
INK, GRID, MUTE = "#1f2933", "#e4e7eb", "#7b8794"
GREEN, RED, BLUE, ORANGE = "#2f9e44", "#e03131", "#1c7ed6", "#f08c00"


def _x(v, lo, hi):
    return ML + (v - lo) / (hi - lo) * PW if hi > lo else ML


def _y(v, lo, hi):
    return MT + PH - (v - lo) / (hi - lo) * PH if hi > lo else MT + PH


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _frame(title, xlabel, ylabel, xlo, xhi, ylo, yhi, xticks, yticks, yfmt):
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="-apple-system,Segoe UI,Roboto,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{ML}" y="26" font-size="17" font-weight="700" fill="{INK}">{_esc(title)}</text>',
    ]
    for t in yticks:                                   # horizontal grid + y ticks
        yy = _y(t, ylo, yhi)
        p.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{ML+PW}" y2="{yy:.1f}" stroke="{GRID}"/>')
        p.append(f'<text x="{ML-10}" y="{yy+4:.1f}" font-size="12" fill="{MUTE}" text-anchor="end">{yfmt(t)}</text>')
    for t in xticks:                                   # x ticks
        xx = _x(t, xlo, xhi)
        p.append(f'<text x="{xx:.1f}" y="{MT+PH+22}" font-size="12" fill="{MUTE}" text-anchor="middle">{t:g}</text>')
    p.append(f'<line x1="{ML}" y1="{MT+PH}" x2="{ML+PW}" y2="{MT+PH}" stroke="{INK}"/>')   # axes
    p.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+PH}" stroke="{INK}"/>')
    p.append(f'<text x="{ML+PW/2:.0f}" y="{H-14}" font-size="13" fill="{INK}" text-anchor="middle">{_esc(xlabel)}</text>')
    p.append(f'<text transform="translate(20,{MT+PH/2:.0f}) rotate(-90)" font-size="13" fill="{INK}" text-anchor="middle">{_esc(ylabel)}</text>')
    return p


def _polyline(pts, lo, hi, ylo, yhi, color):
    d = " ".join(f"{_x(x,lo,hi):.1f},{_y(y,ylo,yhi):.1f}" for x, y in pts)
    return f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.5"/>'


def _legend(items):
    p, y0 = [], MT + 6
    for i, (label, color) in enumerate(items):
        y = y0 + i * 22
        p.append(f'<rect x="{ML+PW+16}" y="{y-9}" width="12" height="12" rx="2" fill="{color}"/>')
        p.append(f'<text x="{ML+PW+34}" y="{y+1}" font-size="12" fill="{INK}">{_esc(label)}</text>')
    return p


def precision_vs_threshold_svg(grid, precision, unknown, opt_t, out_path):
    """Line chart: cobble_boulder precision and 'Unknown' rate as the confidence threshold sweeps 0→1."""
    p = _frame(
        "Confidence thresholding suppresses false positives",
        "confidence threshold", "rate",
        0, 1, 0, 1, [0, 0.2, 0.4, 0.6, 0.8, 1.0], [0, 0.25, 0.5, 0.75, 1.0],
        lambda v: f"{v:.0%}",
    )
    p.append(_polyline(list(zip(grid, precision)), 0, 1, 0, 1, GREEN))
    p.append(_polyline(list(zip(grid, unknown)), 0, 1, 0, 1, ORANGE))
    ox = _x(opt_t, 0, 1)
    p.append(f'<line x1="{ox:.1f}" y1="{MT}" x2="{ox:.1f}" y2="{MT+PH}" stroke="{BLUE}" stroke-width="2" stroke-dasharray="5 4"/>')
    p.append(f'<text x="{ox+6:.1f}" y="{MT+16}" font-size="12" fill="{BLUE}">optimized t={opt_t:.2f}</text>')
    p += _legend([("cobble precision", GREEN), ("→ Unknown rate", ORANGE), ("chosen threshold", BLUE)])
    p.append("</svg>")
    open(out_path, "w").write("\n".join(p))
    return out_path


def confidence_scatter_svg(confident_pts, confuser_pts, opt_t, out_path):
    """Per-patch confidence; confident-correct (green) vs low-confidence false positives (red); threshold line."""
    p = _frame(
        "Per-patch confidence — low-confidence calls fall to 'Unknown'",
        "patch (sorted by confidence)", "model confidence",
        0, 1, 0, 1, [], [0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}",
    )
    oy = _y(opt_t, 0, 1)
    p.append(f'<line x1="{ML}" y1="{oy:.1f}" x2="{ML+PW}" y2="{oy:.1f}" stroke="{BLUE}" stroke-width="2" stroke-dasharray="5 4"/>')
    p.append(f'<text x="{ML+PW-4}" y="{oy-7:.1f}" font-size="12" fill="{BLUE}" text-anchor="end">threshold {opt_t:.2f} → below = Unknown</text>')
    for xs, color in ((confident_pts, GREEN), (confuser_pts, RED)):
        for x, y in xs:
            p.append(f'<circle cx="{_x(x,0,1):.1f}" cy="{_y(y,0,1):.1f}" r="4.5" fill="{color}" fill-opacity="0.85"/>')
    p += _legend([("correct (kept)", GREEN), ("false positive (→Unknown)", RED), ("threshold", BLUE)])
    p.append("</svg>")
    open(out_path, "w").write("\n".join(p))
    return out_path
