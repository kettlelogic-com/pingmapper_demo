"""
pingmapper_confidence — Task 1 (Confidence Thresholding) reference implementation.

USGS RFQ 140G0326Q0120, PWS §6.1. PINGMapper classifies side-scan sonar into seven substrate
classes via a deep-learning segmentation model whose final layer is a per-pixel softmax over the
classes. This module turns those raw softmax outputs into:

  1. per-patch *confidence scores* for each substrate class (computed directly from model outputs),
  2. per-patch multi-class summary statistics (mean / min / max / std),
  3. class-specific *thresholds* (optimizable from validation labels — e.g. the USGS ripple-mark
     shapefile) that reclassify low-confidence patches to "Unknown" to suppress false positives.

It is dependency-light (numpy only) so it drops into a PINGMapper fork. In the real pipeline,
`patch_probs` comes from the segmentation model's softmax raster, tiled into patches; here the same
functions run on any (n_pixels, n_classes) array, which is what `demo.py` feeds them.

Author: Matthew Loschiavo / KettleLogic.  Open-source, to contribute upstream to PINGMapper.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
import numpy as np

# PINGMapper substrate classes (PWS §1.0). Order is the softmax channel order.
SUBSTRATE_CLASSES = [
    "fines_ripple",
    "fines_flat",
    "cobble_boulder",
    "hard_bottom",
    "wood",
    "other",
    "shadow",
]
UNKNOWN = "Unknown"


@dataclass
class PatchSummary:
    """Per-patch confidence summary — one row of the Task-1 CSV deliverable."""
    patch_id: str
    predicted_class: str          # argmax of the per-class mean probability
    confidence: float             # mean softmax prob of the predicted class across the patch
    margin: float                 # mean(top1 - top2) — separation from the runner-up class
    entropy: float                # mean Shannon entropy (nats) — patch uncertainty
    n_pixels: int
    class_mean: dict[str, float]  # per-class mean / min / max / std across the patch's pixels
    class_min: dict[str, float]
    class_max: dict[str, float]
    class_std: dict[str, float]


def _as_2d(patch_probs: np.ndarray) -> np.ndarray:
    """Accept (H, W, C) or (n_pixels, C); return (n_pixels, C) float array."""
    a = np.asarray(patch_probs, dtype=np.float64)
    if a.ndim == 3:
        a = a.reshape(-1, a.shape[-1])
    if a.ndim != 2 or a.shape[1] != len(SUBSTRATE_CLASSES):
        raise ValueError(
            f"expected (..., {len(SUBSTRATE_CLASSES)}) softmax array, got {patch_probs.shape}"
        )
    # numerical hygiene: clip and renormalize so each pixel's probs sum to 1
    a = np.clip(a, 1e-12, 1.0)
    return a / a.sum(axis=1, keepdims=True)


def summarize_patch(patch_id: str, patch_probs: np.ndarray) -> PatchSummary:
    """Compute the per-patch confidence summary directly from segmentation softmax outputs."""
    p = _as_2d(patch_probs)                      # (n_pixels, n_classes)
    mean = p.mean(axis=0)                         # per-class mean probability across pixels
    pred_idx = int(np.argmax(mean))
    # margin: per-pixel (top1 - top2), then averaged
    part = np.partition(p, -2, axis=1)
    margin = float((part[:, -1] - part[:, -2]).mean())
    entropy = float((-(p * np.log(p)).sum(axis=1)).mean())
    cls = SUBSTRATE_CLASSES
    return PatchSummary(
        patch_id=patch_id,
        predicted_class=cls[pred_idx],
        confidence=float(mean[pred_idx]),
        margin=margin,
        entropy=entropy,
        n_pixels=int(p.shape[0]),
        class_mean={c: float(v) for c, v in zip(cls, mean)},
        class_min={c: float(v) for c, v in zip(cls, p.min(axis=0))},
        class_max={c: float(v) for c, v in zip(cls, p.max(axis=0))},
        class_std={c: float(v) for c, v in zip(cls, p.std(axis=0))},
    )


def apply_threshold(summary: PatchSummary, thresholds: dict[str, float]) -> str:
    """Return the predicted class, or 'Unknown' if its confidence is below its class threshold.

    Per PWS §6.1(3): reclassify low-confidence patches to 'Unknown' to minimize false positives.
    `thresholds` is class-specific; a missing class defaults to 0.0 (never Unknown).
    """
    thr = thresholds.get(summary.predicted_class, 0.0)
    return summary.predicted_class if summary.confidence >= thr else UNKNOWN


def optimize_thresholds(
    summaries: list[PatchSummary],
    truth: dict[str, str],
    grid: np.ndarray | None = None,
) -> dict[str, float]:
    """Find the per-class confidence threshold that maximizes F1 against validation labels.

    `truth` maps patch_id -> true class (e.g. derived from the USGS ripple-mark shapefile, Q&A #18,
    for the fines_ripple class). For each class we sweep candidate thresholds and pick the one whose
    'predict this class only when confidence >= t, else Unknown' rule maximizes F1 for that class.
    Coarse-grained-river optimization (PWS §6.1) = run this per class on the Klamath validation set.
    """
    if grid is None:
        grid = np.round(np.arange(0.0, 0.96, 0.05), 2)
    labeled = [s for s in summaries if s.patch_id in truth]
    out: dict[str, float] = {}
    for cls in SUBSTRATE_CLASSES:
        best_t, best_f1 = 0.0, -1.0
        for t in grid:
            tp = fp = fn = 0
            for s in labeled:
                actual = truth[s.patch_id]
                called = s.predicted_class if s.confidence >= t else UNKNOWN
                if called == cls and actual == cls:
                    tp += 1
                elif called == cls and actual != cls:
                    fp += 1
                elif called != cls and actual == cls:
                    fn += 1
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        out[cls] = best_t
    return out


def accuracy_estimate(summaries, truth, thresholds) -> dict[str, float]:
    """Overall + per-class accuracy on the labeled set after thresholding (Task-1 accuracy estimate)."""
    labeled = [s for s in summaries if s.patch_id in truth]
    correct = sum(1 for s in labeled if apply_threshold(s, thresholds) == truth[s.patch_id])
    overall = correct / len(labeled) if labeled else 0.0
    unknown_rate = (
        sum(1 for s in labeled if apply_threshold(s, thresholds) == UNKNOWN) / len(labeled)
        if labeled else 0.0
    )
    return {"n_labeled": len(labeled), "overall_accuracy": overall, "unknown_rate": unknown_rate}


def export_csv(summaries: list[PatchSummary], path: str, thresholds: dict[str, float] | None = None):
    """Write the Task-1 deliverable: exportable patch-level summary statistics in *.csv (PWS §6.1)."""
    thresholds = thresholds or {}
    cls = SUBSTRATE_CLASSES
    fields = (
        ["patch_id", "predicted_class", "final_class", "confidence", "margin", "entropy", "n_pixels"]
        + [f"mean_{c}" for c in cls]
        + [f"min_{c}" for c in cls]
        + [f"max_{c}" for c in cls]
        + [f"std_{c}" for c in cls]
    )
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            row = {
                "patch_id": s.patch_id,
                "predicted_class": s.predicted_class,
                "final_class": apply_threshold(s, thresholds),
                "confidence": round(s.confidence, 6),
                "margin": round(s.margin, 6),
                "entropy": round(s.entropy, 6),
                "n_pixels": s.n_pixels,
            }
            for c in cls:
                row[f"mean_{c}"] = round(s.class_mean[c], 6)
                row[f"min_{c}"] = round(s.class_min[c], 6)
                row[f"max_{c}"] = round(s.class_max[c], 6)
                row[f"std_{c}"] = round(s.class_std[c], 6)
            w.writerow(row)
    return path
