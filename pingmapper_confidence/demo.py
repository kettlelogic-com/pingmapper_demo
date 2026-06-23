"""
demo.py — end-to-end Task-1 demonstration on SYNTHETIC segmentation output.

The real PINGMapper Klamath data is unpublished (Q&A #5), so this demo fabricates per-patch softmax
rasters that mimic a coarse-grained river scene: confident cobble/hard-bottom patches, a set of
fines_ripple patches (the class the USGS ripple-mark shapefile validates), and deliberately ambiguous
patches that SHOULD be reclassified to 'Unknown'. It runs the exact pipeline the deliverable uses:

    summarize_patch -> optimize_thresholds (vs validation truth) -> accuracy_estimate -> export_csv

Run:  python -m pingmapper_confidence.demo   (writes task1_confidence_demo.csv)
"""
from __future__ import annotations

import numpy as np

from .confidence import (
    SUBSTRATE_CLASSES, summarize_patch, optimize_thresholds, accuracy_estimate, export_csv,
)

RNG = np.random.default_rng(42)  # fixed seed -> reproducible demo


def _patch(dominant: int, peakedness: float, n_pixels: int = 400) -> np.ndarray:
    """Synthesize a patch of softmax vectors concentrated on `dominant` with given peakedness.

    peakedness high  -> confident patch; low -> ambiguous patch (should fall to 'Unknown').
    """
    n_cls = len(SUBSTRATE_CLASSES)
    alpha = np.full(n_cls, 1.0)
    alpha[dominant] += peakedness          # Dirichlet concentration on the dominant class
    return RNG.dirichlet(alpha, size=n_pixels)


def _confuser(wrong_idx, n_pixels=400):
    """A genuinely unreliable patch: weak mass on `wrong_idx` so the model's arg-max lands there with
    LOW confidence even though the patch is not really that class — i.e. a false positive that
    confidence thresholding should reject. (Truth is set to 'shadow' below; never the arg-max class.)"""
    return _patch(wrong_idx, peakedness=1.4, n_pixels=n_pixels)


def make_scene():
    """Labeled synthetic scene with confident patches AND low-confidence false positives."""
    cls = SUBSTRATE_CLASSES
    probs, truth = {}, {}
    # confident, correctly-classified patches (predicted == truth)
    clean = (
        [("cobble", cls.index("cobble_boulder"), 18.0)] * 12 +
        [("hard", cls.index("hard_bottom"), 14.0)] * 10 +
        [("ripple", cls.index("fines_ripple"), 9.0)] * 8 +         # the ripple-shapefile-validated class
        [("flat", cls.index("fines_flat"), 7.0)] * 6 +
        [("wood", cls.index("wood"), 11.0)] * 3
    )
    for i, (tag, dom, peak) in enumerate(clean):
        pid = f"{tag}_{i:03d}"
        probs[pid], truth[pid] = _patch(dom, peak), cls[dom]
    # confuser patches: low-confidence FALSE POSITIVES for cobble_boulder (truth != cobble) — these
    # SHOULD be rejected to 'Unknown'. Their true substrate is shadow (acoustic shadow / no return).
    for i in range(10):
        pid = f"confuser_{i:03d}"
        probs[pid], truth[pid] = _confuser(cls.index("cobble_boulder")), "shadow"
    return probs, truth


def _precision(summaries, truth, cls, thresholds):
    from .confidence import apply_threshold
    tp = sum(1 for s in summaries if apply_threshold(s, thresholds) == cls and truth[s.patch_id] == cls)
    fp = sum(1 for s in summaries if apply_threshold(s, thresholds) == cls and truth[s.patch_id] != cls)
    return tp / (tp + fp) if (tp + fp) else 0.0


def main():
    from .confidence import apply_threshold
    probs, truth = make_scene()
    summaries = [summarize_patch(pid, p) for pid, p in probs.items()]

    no_thr = {c: 0.0 for c in SUBSTRATE_CLASSES}
    thresholds = optimize_thresholds(summaries, truth)
    acc = accuracy_estimate(summaries, truth, thresholds)
    out = export_csv(summaries, "task1_confidence_demo.csv", thresholds)

    print(f"patches: {len(summaries)}  |  validation-labeled: {acc['n_labeled']}")
    print("optimized class thresholds (non-zero where false positives were found):")
    print("  " + ", ".join(f"{c}={thresholds[c]:.2f}" for c in SUBSTRATE_CLASSES if thresholds[c] > 0)
          or "  (none)")
    # the headline: thresholding removes the low-confidence cobble false positives
    p_before = _precision(summaries, truth, "cobble_boulder", no_thr)
    p_after = _precision(summaries, truth, "cobble_boulder", thresholds)
    print(f"cobble_boulder precision: {p_before:.0%} (no threshold) -> {p_after:.0%} (optimized)")
    print(f"overall accuracy after thresholding: {acc['overall_accuracy']:.1%}")
    print(f"reclassified to 'Unknown': {acc['unknown_rate']:.1%}")
    conf = [s for s in summaries if s.patch_id.startswith("confuser")]
    n_unknown = sum(1 for s in conf if apply_threshold(s, thresholds) == "Unknown")
    print(f"low-confidence false positives sent to 'Unknown': {n_unknown}/{len(conf)}")
    print(f"wrote {out} (the Task-1 deliverable format)")


if __name__ == "__main__":
    main()
