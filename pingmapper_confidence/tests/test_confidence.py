"""Unit tests for the Task-1 confidence module. Run: python -m pytest  (or python -m unittest)."""
import csv
import os
import tempfile
import unittest

import numpy as np

from pingmapper_confidence.confidence import (
    SUBSTRATE_CLASSES, UNKNOWN, summarize_patch, apply_threshold, optimize_thresholds,
    accuracy_estimate, export_csv,
)

N = len(SUBSTRATE_CLASSES)


def _peaked(cls_idx, n=200, peak=20.0):
    a = np.full(N, 1.0); a[cls_idx] += peak
    return np.random.default_rng(0).dirichlet(a, size=n)


class TestConfidence(unittest.TestCase):
    def test_predicted_class_matches_dominant(self):
        s = summarize_patch("p", _peaked(2))  # cobble_boulder
        self.assertEqual(s.predicted_class, SUBSTRATE_CLASSES[2])
        self.assertGreater(s.confidence, 0.5)

    def test_confidence_in_unit_interval_and_margin_nonneg(self):
        s = summarize_patch("p", _peaked(0))
        self.assertTrue(0.0 <= s.confidence <= 1.0)
        self.assertGreaterEqual(s.margin, 0.0)
        self.assertGreaterEqual(s.entropy, 0.0)

    def test_class_stats_present_for_all_classes(self):
        s = summarize_patch("p", _peaked(1))
        for d in (s.class_mean, s.class_min, s.class_max, s.class_std):
            self.assertEqual(set(d), set(SUBSTRATE_CLASSES))

    def test_accepts_HWC_raster(self):
        raster = np.random.default_rng(1).dirichlet(np.ones(N), size=10 * 10).reshape(10, 10, N)
        s = summarize_patch("hwc", raster)
        self.assertEqual(s.n_pixels, 100)

    def test_rejects_wrong_channel_count(self):
        with self.assertRaises(ValueError):
            summarize_patch("bad", np.ones((5, 3)))

    def test_low_confidence_becomes_unknown(self):
        flat = np.full((50, N), 1.0 / N)            # maximally ambiguous
        s = summarize_patch("flat", flat)
        self.assertEqual(apply_threshold(s, {c: 0.5 for c in SUBSTRATE_CLASSES}), UNKNOWN)

    def test_high_confidence_kept(self):
        s = summarize_patch("p", _peaked(3, peak=40.0))
        self.assertEqual(apply_threshold(s, {SUBSTRATE_CLASSES[3]: 0.3}), SUBSTRATE_CLASSES[3])

    def test_optimize_thresholds_returns_all_classes(self):
        summaries = [summarize_patch(f"p{i}", _peaked(i % N)) for i in range(N * 2)]
        truth = {s.patch_id: s.predicted_class for s in summaries}
        thr = optimize_thresholds(summaries, truth)
        self.assertEqual(set(thr), set(SUBSTRATE_CLASSES))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in thr.values()))

    def test_export_csv_has_one_row_per_patch_and_final_class(self):
        summaries = [summarize_patch(f"p{i}", _peaked(i % N)) for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            path = export_csv(summaries, os.path.join(d, "out.csv"), {c: 0.9 for c in SUBSTRATE_CLASSES})
            with open(path) as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        self.assertIn("final_class", rows[0])
        self.assertIn("confidence", rows[0])


if __name__ == "__main__":
    unittest.main()
