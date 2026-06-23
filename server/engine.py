"""
engine.py — pure (numpy-only, web-framework-free) compute for the interactive demo.

Input: a CSV the user uploads. One row per patch (or per pixel — rows sharing a patch_id are
aggregated). Columns: patch_id, then the seven class-probability columns, then optional true_class.

    patch_id,fines_ripple,fines_flat,cobble_boulder,hard_bottom,wood,other,shadow,true_class

Output: a JSON-able dict with per-patch confidence + a precomputed THRESHOLD SWEEP, so the browser
slider updates instantly client-side (no per-tick server calls). Testable without FastAPI.
"""
from __future__ import annotations

import csv
import io
import numpy as np

from pingmapper_confidence.confidence import (
    SUBSTRATE_CLASSES, UNKNOWN, summarize_patch, apply_threshold,
)

MAX_BYTES = 2_000_000          # 2 MB upload cap — keep demo datasets small
MAX_ROWS = 20_000
SWEEP = [round(t, 2) for t in np.arange(0, 1.0001, 0.02)]   # 51 threshold steps


def template_csv() -> str:
    """A small, valid example file users can download, edit, and re-upload."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["patch_id", *SUBSTRATE_CLASSES, "true_class"])
    rng = np.random.default_rng(7)
    # (tag, peak_class, true_class, peakedness). Confusers peak on cobble but are truly shadow —
    # low-confidence false positives the threshold slider should send to 'Unknown'.
    plan = (
        [("cobble", "cobble_boulder", "cobble_boulder", 16.0)] * 6
        + [("ripple", "fines_ripple", "fines_ripple", 9.0)] * 4
        + [("hard", "hard_bottom", "hard_bottom", 12.0)] * 4
        + [("confuser", "cobble_boulder", "shadow", 1.3)] * 4
    )
    for i, (tag, peak_cls, truth, peak) in enumerate(plan):
        a = np.ones(len(SUBSTRATE_CLASSES)); a[SUBSTRATE_CLASSES.index(peak_cls)] += peak
        p = rng.dirichlet(a)
        w.writerow([f"{tag}_{i:02d}", *[f"{x:.4f}" for x in p], truth])
    return out.getvalue()


def _parse(text: str):
    """CSV text -> ({patch_id: (n,7) probs}, {patch_id: true_class|None}). Raises ValueError on bad input."""
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"file too large (>{MAX_BYTES // 1_000_000} MB)")
    reader = csv.DictReader(io.StringIO(text))
    cols = reader.fieldnames or []
    missing = [c for c in (["patch_id"] + SUBSTRATE_CLASSES) if c not in cols]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)} (see the template)")
    rows = {}
    truth = {}
    n = 0
    for r in reader:
        n += 1
        if n > MAX_ROWS:
            raise ValueError(f"too many rows (>{MAX_ROWS})")
        pid = (r.get("patch_id") or f"row_{n}").strip()
        try:
            vec = [float(r[c]) for c in SUBSTRATE_CLASSES]
        except (TypeError, ValueError):
            raise ValueError(f"non-numeric probability in patch '{pid}'")
        rows.setdefault(pid, []).append(vec)
        tc = (r.get("true_class") or "").strip()
        if tc:
            truth[pid] = tc
    if not rows:
        raise ValueError("no data rows")
    probs = {pid: np.asarray(v, dtype=float) for pid, v in rows.items()}
    return probs, truth


def _precision_recall_unknown(summaries, truth, cls, t):
    tp = fp = fn = unk = 0
    for s in summaries:
        called = s.predicted_class if s.confidence >= t else UNKNOWN
        actual = truth.get(s.patch_id)
        if called == UNKNOWN:
            unk += 1
        if actual is None:
            continue
        if called == cls and actual == cls:
            tp += 1
        elif called == cls and actual != cls:
            fp += 1
        elif called != cls and actual == cls:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    return prec, rec, tp, fp, fn


def analyze_csv(text: str) -> dict:
    """Parse + summarize + precompute the threshold sweep for the slider."""
    probs, truth = _parse(text)
    summaries = [summarize_patch(pid, p) for pid, p in probs.items()]
    has_truth = len(truth) > 0
    n = len(summaries)

    # classes actually predicted, most common first -> the slider's default focus
    from collections import Counter
    pred_counts = Counter(s.predicted_class for s in summaries)
    classes_present = [c for c, _ in pred_counts.most_common()]
    default_class = classes_present[0] if classes_present else SUBSTRATE_CLASSES[0]

    patches = [
        {
            "id": s.patch_id, "predicted": s.predicted_class,
            "confidence": round(s.confidence, 4), "margin": round(s.margin, 4),
            "entropy": round(s.entropy, 4), "true_class": truth.get(s.patch_id),
            "n_pixels": s.n_pixels,
        }
        for s in sorted(summaries, key=lambda s: s.confidence)
    ]

    # sweep: per focus-class precision/recall + overall unknown rate at each threshold
    sweep = {}
    for cls in classes_present:
        series = []
        for t in SWEEP:
            prec, rec, tp, fp, fn = _precision_recall_unknown(summaries, truth, cls, t)
            unk = sum(1 for s in summaries if s.predicted_class == cls and s.confidence < t)
            kept = sum(1 for s in summaries if s.predicted_class == cls and s.confidence >= t)
            series.append({
                "t": t, "precision": prec, "recall": rec,
                "kept": kept, "unknown": unk,
            })
        sweep[cls] = series

    # optimized thresholds (only meaningful with truth)
    optimized = {}
    if has_truth:
        from pingmapper_confidence.confidence import optimize_thresholds
        opt = optimize_thresholds(summaries, truth)
        optimized = {c: opt[c] for c in classes_present}

    return {
        "classes": SUBSTRATE_CLASSES,
        "classes_present": classes_present,
        "default_class": default_class,
        "n_patches": n,
        "has_truth": has_truth,
        "optimized": optimized,
        "patches": patches,
        "sweep": sweep,
    }
