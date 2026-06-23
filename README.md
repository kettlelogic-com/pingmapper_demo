# PINGMapper — Confidence Thresholding (Task-1 working demo)

A small, **tested, runnable** reference implementation of confidence-aware substrate classification for
[PINGMapper](https://github.com/CameronBodine/PINGMapper) — built by **[KettleLogic](https://kettlelogic.com)**
in support of our quote for **USGS RFQ 140G0326Q0120** (*D--PINGMapper Python Programming Services*,
PWS §6.1, “Task 1 — Confidence Thresholding”).

It turns PINGMapper's deep-learning segmentation outputs into **per-patch confidence scores**, summarizes the
**multi-class statistics**, optimizes **class-specific thresholds**, and reclassifies low-confidence patches to
**“Unknown”** to suppress false positives — exactly the Task-1 method — and exports the result as the CSV
deliverable. Core is **numpy-only**; figures are dependency-free SVG.

> This is a demonstration of capability on *synthetic* segmentation data (the Klamath data is unpublished —
> RFQ Q&A #5). Against an award it wires directly to PINGMapper's real softmax outputs and calibrates against
> the USGS ripple-mark shapefile (Q&A #18).

## The result, in one picture
Confidence thresholding lifts **`cobble_boulder` precision from 55% → 100%** by sending the low-confidence
false positives to *Unknown* (optimized threshold **0.30**), at the cost of flagging ~20% of patches as
*Unknown* for review — the precision/recall trade the PWS asks us to tune per class for coarse-grained rivers.

![Precision and Unknown-rate vs confidence threshold](figures/precision_vs_threshold.png)

The mechanism: confident, correct patches sit *above* the threshold and are kept; low-confidence calls (which
are disproportionately wrong) fall *below* it and become `Unknown` instead of false positives.

![Per-patch confidence with the chosen threshold](figures/confidence_scatter.png)

## How it maps to PWS §6.1 (Task 1)
| PWS requirement | Implementation |
|---|---|
| Compute per-patch **confidence scores** from model outputs | `summarize_patch` reads the segmentation **softmax** (per-pixel class probabilities) and derives patch confidence, margin (top-1 − top-2), and entropy |
| Summarize per-patch **multi-class statistics** (mean/min/max/std) | per-class stats across the patch's pixels |
| Set low-confidence patches to **“Unknown”** to minimize false positives | `apply_threshold` → `Unknown` when confidence < the class threshold |
| Optimize **class-specific thresholds** for coarse-grained rivers | `optimize_thresholds` maximizes per-class F1 against validation labels (the ripple-mark shapefile, Q&A #18) |
| Deliverable: exportable patch-level summary statistics in **`*.csv`** | `export_csv` |

## Run it
```bash
pip install numpy                                   # the only runtime dependency
python -m pytest pingmapper_confidence/tests        # 9 unit tests  (or: python -m unittest)
python -m pingmapper_confidence.demo                # end-to-end → task1_confidence_demo.csv
python make_figures.py                              # regenerate the SVG figures
```

## How it plugs into PINGMapper
In the real pipeline, the patch array is PINGMapper's segmentation **softmax raster** (the tensor *before*
arg-max, which PINGMapper currently discards), tiled into patches. The only integration point is exposing that
tensor and feeding patches to `summarize_patch`; everything downstream — statistics, thresholds, `Unknown`
reclassification, CSV — lives here and is model-agnostic. `confidence.py` is self-contained and structured for
**upstream contribution** to PINGMapper under its MIT license (RFQ PWS §7, Data Rights).

## Layout
```
pingmapper_confidence/
  confidence.py        # core: summarize / threshold / optimize / accuracy / CSV   (numpy only)
  demo.py              # synthetic end-to-end demonstration
  viz.py               # dependency-free SVG charts
  tests/               # 9 unit tests
make_figures.py        # regenerates figures/*.svg
figures/               # result figures (SVG)
```

## About
Built by **Matthew Loschiavo / KettleLogic** — 25+ years of Python, large-scale data engineering, and applied
ML, with a USCG Master mariner credential. Open-source (MIT), intended to contribute back to PINGMapper.
[kettlelogic.com](https://kettlelogic.com) · [github.com/kettlelogic-com](https://github.com/kettlelogic-com)
