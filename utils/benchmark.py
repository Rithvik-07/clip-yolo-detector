"""
utils/benchmark.py
------------------
Extended benchmarking & findings module for CLIP-YOLOv12.

Tracks every pipeline.run() and generates 19 figures grouped into 5 sections:

ACCURACY / QUALITY
  1.  Accuracy proxy per run        – % detections above confidence threshold
  2.  CLIP semantic accuracy band   – % detections above CLIP similarity threshold
  3.  CLIP vs YOLO agreement rate   – fraction where clip_label == class_name per run
  4.  Hybrid score distribution     – histogram of 0.4*conf + 0.6*clip_sim
  5.  Per-class mean confidence     – horizontal bar, sorted
  6.  Confidence threshold sensitivity – detections kept vs threshold sweep

PERFORMANCE / LATENCY
  7.  Latency per run               – bar, colour by mode
  8.  Average latency by mode       – grouped bar + std error
  9.  Latency trend                 – rolling-average line

DETECTION STATISTICS
  10. Detections per run            – line + scatter
  11. Top-N class frequency         – horizontal bar
  12. Class diversity per run       – unique classes per run line
  13. Bounding-box size distribution– pie (small/medium/large)

DISTRIBUTIONS
  14. YOLO confidence distribution  – histogram
  15. CLIP similarity distribution  – histogram
  16. Confidence vs CLIP scatter    – coloured by mode

OVERVIEW
  17. Mode usage pie
  18. Summary table
"""

from __future__ import annotations

import io
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# Palette & helpers
# ─────────────────────────────────────────────────────────────────────────────

_MODE_COLORS = {
    "standard":  "#4A90D9",
    "fewshot":   "#E87040",
    "zeroshot":  "#5CBF7A",
    "hybrid":    "#9B59B6",
}
_BG   = "#F8F9FA"
_GRID = "#E0E0E0"
_FS   = 9   # base font size


def _base_fig(nrows=1, ncols=1, figsize=(8, 4)):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                             facecolor=_BG, tight_layout=True)
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1 or ncols == 1:
        axes = np.array(axes).reshape(nrows, ncols)
    for row in axes:
        for ax in row:
            ax.set_facecolor(_BG)
            ax.tick_params(labelsize=_FS)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    return fig, axes


def _fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def _grid_on(ax, axis="y"):
    if axis in ("y", "both"):
        ax.yaxis.grid(True, color=_GRID, zorder=1)
    if axis in ("x", "both"):
        ax.xaxis.grid(True, color=_GRID, zorder=1)
    ax.set_axisbelow(True)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RunRecord:
    timestamp: float
    mode: str
    latency_ms: float
    num_detections: int
    class_counts: Dict[str, int]
    confidences: List[float]
    clip_similarities: List[float]
    clip_labels: List[str]
    yolo_labels: List[str]       # class_name from YOLO for each detection
    box_areas: List[float]       # (w*h) in pixels for each detection
    image_area: float            # total image pixels (0 if unknown)


# ─────────────────────────────────────────────────────────────────────────────
# Tracker
# ─────────────────────────────────────────────────────────────────────────────

class BenchmarkTracker:
    """Accumulates statistics across pipeline.run() calls."""

    def __init__(self) -> None:
        self.runs: List[RunRecord] = []

    def record(self, result: dict) -> None:
        dets = result.get("detections", [])
        class_counts: Dict[str, int] = defaultdict(int)
        confidences, clip_sims, clip_labels, yolo_labels, box_areas = [], [], [], [], []

        for d in dets:
            cn = d.get("class_name", "unknown")
            class_counts[cn] += 1
            confidences.append(float(d.get("confidence", 0.0)))
            yolo_labels.append(cn)
            if d.get("clip_similarity") is not None:
                clip_sims.append(float(d["clip_similarity"]))
            if d.get("clip_label"):
                clip_labels.append(str(d["clip_label"]))
            box = d.get("box")
            if box and len(box) == 4:
                w = abs(box[2] - box[0])
                h = abs(box[3] - box[1])
                box_areas.append(float(w * h))
            else:
                box_areas.append(0.0)

        self.runs.append(RunRecord(
            timestamp=time.time(),
            mode=result.get("mode", "standard"),
            latency_ms=float(result.get("latency_ms", 0.0)),
            num_detections=len(dets),
            class_counts=dict(class_counts),
            confidences=confidences,
            clip_similarities=clip_sims,
            clip_labels=clip_labels,
            yolo_labels=yolo_labels,
            box_areas=box_areas,
            image_area=float(result.get("image_area", 0.0)),
        ))

    def reset(self) -> None:
        self.runs.clear()

    def summary(self) -> dict:
        if not self.runs:
            return {}
        total_dets = sum(r.num_detections for r in self.runs)
        lats = [r.latency_ms for r in self.runs]
        all_confs = [c for r in self.runs for c in r.confidences]
        all_clip  = [s for r in self.runs for s in r.clip_similarities]

        mode_stats: Dict[str, dict] = defaultdict(lambda: {"runs": 0, "dets": 0, "latencies": []})
        for r in self.runs:
            mode_stats[r.mode]["runs"] += 1
            mode_stats[r.mode]["dets"] += r.num_detections
            mode_stats[r.mode]["latencies"].append(r.latency_ms)

        class_freq: Dict[str, int] = defaultdict(int)
        for r in self.runs:
            for cls, cnt in r.class_counts.items():
                class_freq[cls] += cnt

        # accuracy proxy: % detections with conf >= 0.5
        high_conf = sum(1 for c in all_confs if c >= 0.5)
        acc_proxy = round(high_conf / len(all_confs) * 100, 1) if all_confs else 0

        return {
            "total_runs": len(self.runs),
            "total_detections": total_dets,
            "avg_detections_per_run": round(total_dets / len(self.runs), 2),
            "avg_latency_ms": round(np.mean(lats), 2),
            "min_latency_ms": round(min(lats), 2),
            "max_latency_ms": round(max(lats), 2),
            "avg_yolo_confidence": round(np.mean(all_confs), 4) if all_confs else None,
            "avg_clip_similarity": round(np.mean(all_clip), 4) if all_clip else None,
            "accuracy_proxy_pct": acc_proxy,
            "mode_breakdown": {
                m: {
                    "runs": v["runs"],
                    "avg_latency_ms": round(np.mean(v["latencies"]), 2),
                    "total_detections": v["dets"],
                }
                for m, v in mode_stats.items()
            },
            "top_classes": sorted(class_freq.items(), key=lambda x: x[1], reverse=True)[:10],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Figure generator  – 18 figures
# ─────────────────────────────────────────────────────────────────────────────

class FigureGenerator:
    def __init__(self, tracker: BenchmarkTracker) -> None:
        self.t = tracker

    # ── helpers ──────────────────────────────────────────────────────────────

    def _no_data(self, title: str, msg: str = "Run detections first") -> Image.Image:
        fig, axes = _base_fig(1, 1, figsize=(5, 2))
        ax = axes[0, 0]
        ax.axis("off")
        ax.text(0.5, 0.6, title, ha="center", va="center",
                fontsize=_FS + 1, fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.35, msg, ha="center", va="center",
                fontsize=_FS - 1, color="#888", transform=ax.transAxes)
        return _fig_to_pil(fig)

    # ═════════════════════════════════════════════════════════════════════════
    # SECTION 1 – ACCURACY / QUALITY
    # ═════════════════════════════════════════════════════════════════════════

    def accuracy_proxy_per_run(self, threshold: float = 0.50) -> Image.Image:
        """% of detections per run whose confidence >= threshold."""
        runs = self.t.runs
        if not runs:
            return self._no_data("Accuracy Proxy per Run")

        x, y, colors = [], [], []
        for i, r in enumerate(runs, 1):
            if r.confidences:
                pct = 100 * sum(c >= threshold for c in r.confidences) / len(r.confidences)
            else:
                pct = 0.0
            x.append(i); y.append(pct)
            colors.append(_MODE_COLORS.get(r.mode, "#888"))

        fig, axes = _base_fig(1, 1, figsize=(8, 3.5))
        ax = axes[0, 0]
        ax.bar(x, y, color=colors, width=0.6, zorder=2)
        ax.axhline(np.mean(y), color="#E87040", linewidth=1.5, linestyle="--",
                   label=f"Mean {np.mean(y):.1f}%", zorder=3)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Run #", fontsize=_FS)
        ax.set_ylabel(f"% detections ≥ {threshold} conf", fontsize=_FS)
        ax.set_title(f"Accuracy Proxy per Run  (conf ≥ {threshold})", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1)
        _grid_on(ax)
        seen = list(dict.fromkeys(r.mode for r in runs))
        patches = [mpatches.Patch(color=_MODE_COLORS.get(m, "#888"), label=m) for m in seen]
        ax.legend(handles=patches + [
            plt.Line2D([0], [0], color="#E87040", linewidth=1.5, linestyle="--",
                       label=f"Mean {np.mean(y):.1f}%")
        ], fontsize=_FS - 1, framealpha=0.7)
        return _fig_to_pil(fig)

    def clip_accuracy_band(self, threshold: float = 0.30) -> Image.Image:
        """% of CLIP-matched detections per run with similarity >= threshold."""
        runs = [r for r in self.t.runs if r.clip_similarities]
        if not runs:
            return self._no_data("CLIP Semantic Accuracy Band",
                                 "Run fewshot / zeroshot / hybrid detections first")

        x, y, colors = [], [], []
        for i, r in enumerate(runs, 1):
            pct = 100 * sum(s >= threshold for s in r.clip_similarities) / len(r.clip_similarities)
            x.append(i); y.append(pct)
            colors.append(_MODE_COLORS.get(r.mode, "#888"))

        fig, axes = _base_fig(1, 1, figsize=(8, 3.5))
        ax = axes[0, 0]
        ax.fill_between(x, y, alpha=0.25, color="#9B59B6", zorder=1)
        ax.plot(x, y, marker="o", color="#9B59B6", linewidth=1.8, zorder=2)
        ax.scatter(x, y, c=colors, s=55, zorder=3)
        ax.axhline(np.mean(y), color="#E87040", linewidth=1.5, linestyle="--",
                   label=f"Mean {np.mean(y):.1f}%", zorder=4)
        ax.set_ylim(0, 105)
        ax.set_xlabel("CLIP Run #", fontsize=_FS)
        ax.set_ylabel(f"% matches ≥ {threshold} sim", fontsize=_FS)
        ax.set_title(f"CLIP Semantic Accuracy Band  (sim ≥ {threshold})", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1, framealpha=0.7)
        _grid_on(ax)
        return _fig_to_pil(fig)

    def clip_yolo_agreement(self) -> Image.Image:
        """Per-run fraction where CLIP label matches the YOLO class name."""
        runs = [r for r in self.t.runs if r.clip_labels and r.yolo_labels]
        if not runs:
            return self._no_data("CLIP vs YOLO Agreement",
                                 "Run fewshot / zeroshot / hybrid detections first")

        x, agree_pct, colors = [], [], []
        for i, r in enumerate(runs, 1):
            pairs = list(zip(r.clip_labels, r.yolo_labels))
            if pairs:
                match = sum(1 for cl, yl in pairs if cl.lower() == yl.lower())
                pct = 100 * match / len(pairs)
            else:
                pct = 0.0
            x.append(i); agree_pct.append(pct)
            colors.append(_MODE_COLORS.get(r.mode, "#888"))

        fig, axes = _base_fig(1, 1, figsize=(8, 3.5))
        ax = axes[0, 0]
        ax.bar(x, agree_pct, color=colors, width=0.6, zorder=2)
        ax.axhline(np.mean(agree_pct), color="#E87040", linewidth=1.5, linestyle="--",
                   label=f"Mean {np.mean(agree_pct):.1f}%", zorder=3)
        ax.set_ylim(0, 105)
        ax.set_xlabel("CLIP Run #", fontsize=_FS)
        ax.set_ylabel("Agreement %", fontsize=_FS)
        ax.set_title("CLIP vs YOLO Label Agreement per Run", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1, framealpha=0.7)
        _grid_on(ax)
        return _fig_to_pil(fig)

    def hybrid_score_distribution(self,
                                   yolo_w: float = 0.4,
                                   clip_w: float = 0.6) -> Image.Image:
        """Histogram of hybrid score = yolo_w*conf + clip_w*clip_sim."""
        scores, modes = [], []
        for r in self.t.runs:
            for conf, clip in zip(r.confidences, r.clip_similarities):
                scores.append(yolo_w * conf + clip_w * clip)
                modes.append(r.mode)
        if not scores:
            return self._no_data("Hybrid Score Distribution",
                                 "Run hybrid / fewshot / zeroshot detections first")

        fig, axes = _base_fig(1, 1, figsize=(6, 3.5))
        ax = axes[0, 0]
        ax.hist(scores, bins=25, range=(0, 1), color="#9B59B6",
                edgecolor="white", linewidth=0.5, zorder=2)
        ax.axvline(np.mean(scores), color="#E87040", linewidth=1.5, linestyle="--",
                   label=f"Mean {np.mean(scores):.2f}", zorder=3)
        ax.set_xlabel(f"Hybrid Score  ({yolo_w}×YOLO + {clip_w}×CLIP)", fontsize=_FS)
        ax.set_ylabel("Frequency", fontsize=_FS)
        ax.set_title("Hybrid Score Distribution", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1)
        _grid_on(ax)
        return _fig_to_pil(fig)

    def per_class_mean_confidence(self, top_n: int = 15) -> Image.Image:
        """Mean YOLO confidence per class."""
        class_confs: Dict[str, List[float]] = defaultdict(list)
        for r in self.t.runs:
            for cls, conf in zip(r.yolo_labels, r.confidences):
                class_confs[cls].append(conf)
        if not class_confs:
            return self._no_data("Per-Class Mean Confidence")

        items = sorted(class_confs.items(), key=lambda x: np.mean(x[1]), reverse=True)[:top_n]
        labels = [c for c, _ in items]
        means  = [np.mean(v) for _, v in items]
        stds   = [np.std(v) if len(v) > 1 else 0 for _, v in items]

        fig, axes = _base_fig(1, 1, figsize=(7, max(3, len(labels) * 0.45)))
        ax = axes[0, 0]
        y_pos = list(range(len(labels)))
        bars = ax.barh(y_pos, means, xerr=stds, color="#4A90D9", height=0.6,
                       capsize=3, zorder=2, error_kw={"elinewidth": 1, "ecolor": "#555"})
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=_FS)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.axvline(0.5, color="#E87040", linewidth=1.0, linestyle="--", alpha=0.6)
        for bar, val in zip(bars, means):
            ax.text(min(val + 0.01, 1.0), bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=_FS - 2)
        ax.set_xlabel("Mean YOLO Confidence", fontsize=_FS)
        ax.set_title(f"Per-Class Mean Confidence (top {len(labels)})", fontsize=10, fontweight="bold")
        _grid_on(ax, "x")
        return _fig_to_pil(fig)

    def confidence_threshold_sensitivity(self) -> Image.Image:
        """Sweep threshold 0→1 and plot how many detections survive."""
        all_confs = [c for r in self.t.runs for c in r.confidences]
        if not all_confs:
            return self._no_data("Confidence Threshold Sensitivity")

        thresholds = np.linspace(0, 1, 50)
        total = len(all_confs)
        kept = [sum(c >= t for c in all_confs) / total * 100 for t in thresholds]

        fig, axes = _base_fig(1, 1, figsize=(7, 3.5))
        ax = axes[0, 0]
        ax.plot(thresholds, kept, color="#4A90D9", linewidth=2, zorder=2)
        ax.fill_between(thresholds, kept, alpha=0.15, color="#4A90D9", zorder=1)
        for thresh, color in [(0.25, "#5CBF7A"), (0.5, "#E87040"), (0.75, "#9B59B6")]:
            pct = sum(c >= thresh for c in all_confs) / total * 100
            ax.axvline(thresh, color=color, linewidth=1.2, linestyle="--",
                       label=f"≥{thresh}: {pct:.1f}%")
        ax.set_xlabel("Confidence Threshold", fontsize=_FS)
        ax.set_ylabel("% Detections Kept", fontsize=_FS)
        ax.set_title("Confidence Threshold Sensitivity", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1, framealpha=0.7)
        ax.set_xlim(0, 1); ax.set_ylim(0, 105)
        _grid_on(ax)
        return _fig_to_pil(fig)

    # ═════════════════════════════════════════════════════════════════════════
    # SECTION 2 – PERFORMANCE / LATENCY
    # ═════════════════════════════════════════════════════════════════════════

    def latency_per_run(self) -> Image.Image:
        runs = self.t.runs
        if not runs:
            return self._no_data("Latency per Run")

        x = list(range(1, len(runs) + 1))
        y = [r.latency_ms for r in runs]
        colors = [_MODE_COLORS.get(r.mode, "#888") for r in runs]

        fig, axes = _base_fig(1, 1, figsize=(8, 3.2))
        ax = axes[0, 0]
        ax.bar(x, y, color=colors, width=0.6, zorder=2)
        seen = list(dict.fromkeys(r.mode for r in runs))
        patches = [mpatches.Patch(color=_MODE_COLORS.get(m, "#888"), label=m) for m in seen]
        ax.legend(handles=patches, fontsize=_FS - 1, framealpha=0.7)
        ax.set_xlabel("Run #", fontsize=_FS)
        ax.set_ylabel("Latency (ms)", fontsize=_FS)
        ax.set_title("Inference Latency per Run", fontsize=10, fontweight="bold")
        _grid_on(ax)
        return _fig_to_pil(fig)

    def avg_latency_by_mode(self) -> Image.Image:
        runs = self.t.runs
        if not runs:
            return self._no_data("Avg Latency by Mode")

        mode_lat: Dict[str, List[float]] = defaultdict(list)
        for r in runs:
            mode_lat[r.mode].append(r.latency_ms)

        modes  = list(mode_lat.keys())
        avgs   = [np.mean(mode_lat[m]) for m in modes]
        stds   = [np.std(mode_lat[m]) if len(mode_lat[m]) > 1 else 0 for m in modes]
        colors = [_MODE_COLORS.get(m, "#888") for m in modes]

        fig, axes = _base_fig(1, 1, figsize=(6, 3.5))
        ax = axes[0, 0]
        bars = ax.bar(modes, avgs, color=colors, width=0.5,
                      yerr=stds, capsize=4, zorder=2,
                      error_kw={"elinewidth": 1.2, "ecolor": "#555"})
        for bar, val in zip(bars, avgs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(stds, default=0) * 0.05 + 2,
                    f"{val:.0f} ms", ha="center", va="bottom", fontsize=_FS - 1)
        ax.set_ylabel("Avg Latency (ms)", fontsize=_FS)
        ax.set_title("Average Latency by Detection Mode", fontsize=10, fontweight="bold")
        _grid_on(ax)
        return _fig_to_pil(fig)

    def latency_trend(self, window: int = 3) -> Image.Image:
        runs = self.t.runs
        if not runs:
            return self._no_data("Latency Trend")

        x = list(range(1, len(runs) + 1))
        y = [r.latency_ms for r in runs]
        colors = [_MODE_COLORS.get(r.mode, "#888") for r in runs]

        # rolling average
        roll = []
        for i in range(len(y)):
            start = max(0, i - window + 1)
            roll.append(np.mean(y[start:i + 1]))

        fig, axes = _base_fig(1, 1, figsize=(8, 3.2))
        ax = axes[0, 0]
        ax.scatter(x, y, c=colors, s=45, zorder=3, label="Per-run latency")
        ax.plot(x, roll, color="#E87040", linewidth=2.0, zorder=2,
                label=f"Rolling avg (n={window})")
        seen = list(dict.fromkeys(r.mode for r in runs))
        patches = [mpatches.Patch(color=_MODE_COLORS.get(m, "#888"), label=m) for m in seen]
        patches.append(plt.Line2D([0], [0], color="#E87040", linewidth=2,
                                   label=f"Rolling avg (n={window})"))
        ax.legend(handles=patches, fontsize=_FS - 1, framealpha=0.7)
        ax.set_xlabel("Run #", fontsize=_FS)
        ax.set_ylabel("Latency (ms)", fontsize=_FS)
        ax.set_title("Latency Trend (Rolling Average)", fontsize=10, fontweight="bold")
        _grid_on(ax)
        return _fig_to_pil(fig)

    # ═════════════════════════════════════════════════════════════════════════
    # SECTION 3 – DETECTION STATISTICS
    # ═════════════════════════════════════════════════════════════════════════

    def detections_per_run(self) -> Image.Image:
        runs = self.t.runs
        if not runs:
            return self._no_data("Detections per Run")

        x = list(range(1, len(runs) + 1))
        y = [r.num_detections for r in runs]
        colors = [_MODE_COLORS.get(r.mode, "#888") for r in runs]

        fig, axes = _base_fig(1, 1, figsize=(8, 3.2))
        ax = axes[0, 0]
        ax.plot(x, y, color="#555", linewidth=1.4, zorder=1)
        ax.scatter(x, y, c=colors, s=60, zorder=2)
        seen = list(dict.fromkeys(r.mode for r in runs))
        patches = [mpatches.Patch(color=_MODE_COLORS.get(m, "#888"), label=m) for m in seen]
        ax.legend(handles=patches, fontsize=_FS - 1, framealpha=0.7)
        ax.set_xlabel("Run #", fontsize=_FS)
        ax.set_ylabel("# Detections", fontsize=_FS)
        ax.set_title("Number of Detections per Run", fontsize=10, fontweight="bold")
        _grid_on(ax)
        return _fig_to_pil(fig)

    def class_frequency(self, top_n: int = 15) -> Image.Image:
        class_freq: Dict[str, int] = defaultdict(int)
        for r in self.t.runs:
            for cls, cnt in r.class_counts.items():
                class_freq[cls] += cnt
        if not class_freq:
            return self._no_data("Top Classes Detected")

        items = sorted(class_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
        labels = [c for c, _ in items]
        values = [v for _, v in items]

        fig, axes = _base_fig(1, 1, figsize=(7, max(3, len(labels) * 0.45)))
        ax = axes[0, 0]
        y_pos = list(range(len(labels)))
        bars = ax.barh(y_pos, values, color="#4A90D9", height=0.6, zorder=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=_FS)
        ax.invert_yaxis()
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=_FS - 1)
        ax.set_xlabel("Total Detections", fontsize=_FS)
        ax.set_title(f"Top-{len(labels)} Detected Classes", fontsize=10, fontweight="bold")
        _grid_on(ax, "x")
        return _fig_to_pil(fig)

    def class_diversity_per_run(self) -> Image.Image:
        runs = self.t.runs
        if not runs:
            return self._no_data("Class Diversity per Run")

        x = list(range(1, len(runs) + 1))
        y = [len(r.class_counts) for r in runs]
        colors = [_MODE_COLORS.get(r.mode, "#888") for r in runs]

        fig, axes = _base_fig(1, 1, figsize=(8, 3.2))
        ax = axes[0, 0]
        ax.plot(x, y, color="#555", linewidth=1.4, zorder=1)
        ax.scatter(x, y, c=colors, s=60, zorder=2)
        seen = list(dict.fromkeys(r.mode for r in runs))
        patches = [mpatches.Patch(color=_MODE_COLORS.get(m, "#888"), label=m) for m in seen]
        ax.legend(handles=patches, fontsize=_FS - 1, framealpha=0.7)
        ax.set_xlabel("Run #", fontsize=_FS)
        ax.set_ylabel("Unique Classes", fontsize=_FS)
        ax.set_title("Class Diversity per Run", fontsize=10, fontweight="bold")
        _grid_on(ax)
        return _fig_to_pil(fig)

    def bbox_size_distribution(self) -> Image.Image:
        """Pie: small (<32²), medium (32²–96²), large (>96²) boxes."""
        all_areas = [a for r in self.t.runs for a in r.box_areas if a > 0]
        if not all_areas:
            return self._no_data("Bounding-Box Size Distribution")

        small  = sum(1 for a in all_areas if a < 32 ** 2)
        medium = sum(1 for a in all_areas if 32 ** 2 <= a < 96 ** 2)
        large  = sum(1 for a in all_areas if a >= 96 ** 2)

        fig, axes = _base_fig(1, 1, figsize=(5, 4))
        ax = axes[0, 0]
        sizes  = [small, medium, large]
        labels = ["Small\n(<32²px)", "Medium\n(32²–96²px)", "Large\n(>96²px)"]
        colors = ["#4A90D9", "#5CBF7A", "#E87040"]
        non_zero = [(s, l, c) for s, l, c in zip(sizes, labels, colors) if s > 0]
        if non_zero:
            s_, l_, c_ = zip(*non_zero)
            wedges, texts, autos = ax.pie(
                s_, labels=l_, colors=c_, autopct="%1.0f%%", startangle=140,
                pctdistance=0.75,
                wedgeprops={"linewidth": 1, "edgecolor": "white"},
            )
            for t in texts:
                t.set_fontsize(_FS)
            for a in autos:
                a.set_fontsize(_FS - 1); a.set_color("white")
        ax.set_title("Bounding-Box Size Distribution", fontsize=10, fontweight="bold")
        return _fig_to_pil(fig)

    # ═════════════════════════════════════════════════════════════════════════
    # SECTION 4 – DISTRIBUTIONS
    # ═════════════════════════════════════════════════════════════════════════

    def confidence_distribution(self) -> Image.Image:
        all_confs = [c for r in self.t.runs for c in r.confidences]
        if not all_confs:
            return self._no_data("YOLO Confidence Distribution")

        fig, axes = _base_fig(1, 1, figsize=(6, 3.5))
        ax = axes[0, 0]
        ax.hist(all_confs, bins=25, range=(0, 1), color="#4A90D9",
                edgecolor="white", linewidth=0.5, zorder=2)
        ax.axvline(np.mean(all_confs), color="#E87040", linewidth=1.5, linestyle="--",
                   label=f"Mean {np.mean(all_confs):.2f}", zorder=3)
        ax.axvline(0.5, color="#5CBF7A", linewidth=1.2, linestyle=":",
                   label="Threshold 0.50", zorder=3)
        ax.set_xlabel("YOLO Confidence Score", fontsize=_FS)
        ax.set_ylabel("Frequency", fontsize=_FS)
        ax.set_title("YOLO Confidence Distribution", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1)
        _grid_on(ax)
        return _fig_to_pil(fig)

    def clip_similarity_distribution(self) -> Image.Image:
        all_clip = [s for r in self.t.runs for s in r.clip_similarities]
        if not all_clip:
            return self._no_data("CLIP Similarity Distribution",
                                 "Run fewshot / zeroshot / hybrid first")

        fig, axes = _base_fig(1, 1, figsize=(6, 3.5))
        ax = axes[0, 0]
        ax.hist(all_clip, bins=25, range=(0, 1), color="#9B59B6",
                edgecolor="white", linewidth=0.5, zorder=2)
        ax.axvline(np.mean(all_clip), color="#E87040", linewidth=1.5, linestyle="--",
                   label=f"Mean {np.mean(all_clip):.2f}", zorder=3)
        ax.axvline(0.30, color="#4A90D9", linewidth=1.2, linestyle=":",
                   label="Threshold 0.30", zorder=3)
        ax.set_xlabel("CLIP Cosine Similarity", fontsize=_FS)
        ax.set_ylabel("Frequency", fontsize=_FS)
        ax.set_title("CLIP Similarity Distribution", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1)
        _grid_on(ax)
        return _fig_to_pil(fig)

    def confidence_vs_clip_scatter(self) -> Image.Image:
        confs, clips, modes = [], [], []
        for r in self.t.runs:
            for conf, clip in zip(r.confidences, r.clip_similarities):
                confs.append(conf); clips.append(clip); modes.append(r.mode)
        if not confs:
            return self._no_data("Confidence vs CLIP Scatter",
                                 "Run fewshot / zeroshot / hybrid first")

        fig, axes = _base_fig(1, 1, figsize=(6, 4.5))
        ax = axes[0, 0]
        seen: Dict[str, bool] = {}
        for conf, clip, mode in zip(confs, clips, modes):
            color = _MODE_COLORS.get(mode, "#888")
            label = mode if mode not in seen else "_nolegend_"
            seen[mode] = True
            ax.scatter(conf, clip, c=color, alpha=0.65, s=40, label=label, zorder=2)
        ax.set_xlabel("YOLO Confidence", fontsize=_FS)
        ax.set_ylabel("CLIP Similarity", fontsize=_FS)
        ax.set_title("YOLO Confidence vs CLIP Similarity", fontsize=10, fontweight="bold")
        ax.legend(fontsize=_FS - 1, framealpha=0.7)
        _grid_on(ax, "both")
        return _fig_to_pil(fig)

    # ═════════════════════════════════════════════════════════════════════════
    # SECTION 5 – OVERVIEW
    # ═════════════════════════════════════════════════════════════════════════

    def mode_usage_pie(self) -> Image.Image:
        if not self.t.runs:
            return self._no_data("Mode Usage")
        mode_counts: Dict[str, int] = defaultdict(int)
        for r in self.t.runs:
            mode_counts[r.mode] += 1
        labels = list(mode_counts.keys())
        sizes  = [mode_counts[m] for m in labels]
        colors = [_MODE_COLORS.get(m, "#888") for m in labels]

        fig, axes = _base_fig(1, 1, figsize=(5, 4))
        ax = axes[0, 0]
        wedges, texts, autos = ax.pie(
            sizes, labels=labels, colors=colors, autopct="%1.0f%%",
            startangle=140, pctdistance=0.75,
            wedgeprops={"linewidth": 1, "edgecolor": "white"},
        )
        for t in texts:
            t.set_fontsize(_FS)
        for a in autos:
            a.set_fontsize(_FS - 1); a.set_color("white")
        ax.set_title("Detection Mode Usage", fontsize=10, fontweight="bold")
        return _fig_to_pil(fig)

    def summary_table(self) -> Image.Image:
        s = self.t.summary()
        if not s:
            return self._no_data("Summary Statistics")

        rows = [
            ["Total runs",                str(s["total_runs"])],
            ["Total detections",          str(s["total_detections"])],
            ["Avg detections / run",      str(s["avg_detections_per_run"])],
            ["Accuracy proxy (≥0.5 conf)",f"{s['accuracy_proxy_pct']}%"],
            ["Avg latency (ms)",          str(s["avg_latency_ms"])],
            ["Min latency (ms)",          str(s["min_latency_ms"])],
            ["Max latency (ms)",          str(s["max_latency_ms"])],
            ["Avg YOLO confidence",       str(s["avg_yolo_confidence"]) if s["avg_yolo_confidence"] else "—"],
            ["Avg CLIP similarity",       str(s["avg_clip_similarity"]) if s["avg_clip_similarity"] else "—"],
        ]
        for mode, stats in s.get("mode_breakdown", {}).items():
            rows.append([f"  {mode} – avg latency",
                         f"{stats['avg_latency_ms']} ms  ({stats['runs']} runs)"])

        fig, axes = _base_fig(1, 1, figsize=(7, max(3, len(rows) * 0.42 + 0.8)))
        ax = axes[0, 0]
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=["Metric", "Value"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(_FS)
        table.scale(1, 1.4)
        for j in range(2):
            cell = table[0, j]
            cell.set_facecolor("#4A90D9")
            cell.set_text_props(color="white", fontweight="bold")
        for i in range(1, len(rows) + 1):
            for j in range(2):
                cell = table[i, j]
                cell.set_facecolor("#EEF4FB" if i % 2 == 0 else "white")
                cell.set_edgecolor(_GRID)
        ax.set_title("Benchmark Summary", fontsize=10, fontweight="bold", pad=8)
        return _fig_to_pil(fig)

    # ─────────────────────────────────────────────────────────────────────────
    # Convenience: ordered dict of all 18 figures
    # ─────────────────────────────────────────────────────────────────────────

    def all_figures(self) -> Dict[str, Image.Image]:
        return {
            # Accuracy
            "Accuracy Proxy per Run":         self.accuracy_proxy_per_run(),
            "CLIP Semantic Accuracy Band":    self.clip_accuracy_band(),
            "CLIP vs YOLO Agreement":         self.clip_yolo_agreement(),
            "Hybrid Score Distribution":      self.hybrid_score_distribution(),
            "Per-Class Mean Confidence":      self.per_class_mean_confidence(),
            "Threshold Sensitivity":          self.confidence_threshold_sensitivity(),
            # Latency
            "Latency per Run":                self.latency_per_run(),
            "Avg Latency by Mode":            self.avg_latency_by_mode(),
            "Latency Trend":                  self.latency_trend(),
            # Detection stats
            "Detections per Run":             self.detections_per_run(),
            "Top Classes":                    self.class_frequency(),
            "Class Diversity per Run":        self.class_diversity_per_run(),
            "BBox Size Distribution":         self.bbox_size_distribution(),
            # Distributions
            "YOLO Confidence Distribution":   self.confidence_distribution(),
            "CLIP Similarity Distribution":   self.clip_similarity_distribution(),
            "Confidence vs CLIP Scatter":     self.confidence_vs_clip_scatter(),
            # Overview
            "Mode Usage":                     self.mode_usage_pie(),
            "Summary Table":                  self.summary_table(),
        }
