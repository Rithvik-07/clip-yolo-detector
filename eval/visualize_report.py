"""
eval/visualize_report.py
-------------------------
Renders a ground-truth accuracy dashboard (matplotlib), styled consistently
with utils/benchmark.py, from an eval.metrics.EvalReport.

This is intentionally decoupled from torch/ultralytics — it only needs the
EvalReport dataclass, numpy and matplotlib — so it can be exercised with a
synthetic report for testing (see eval/test_visualize_report.py).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.metrics import EvalReport

_BG = "#F8F9FA"
_GRID = "#E0E0E0"
_FS = 9
_BLUE = "#4A90D9"
_GREEN = "#5CBF7A"
_ORANGE = "#E87040"
_PURPLE = "#9B59B6"


def _style_ax(ax):
    ax.set_facecolor(_BG)
    ax.tick_params(labelsize=_FS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=_GRID, zorder=1)
    ax.set_axisbelow(True)


def build_accuracy_dashboard(report: EvalReport, mode: str) -> plt.Figure:
    classes = [name for name, r in report.per_class.items() if r.num_gt > 0]
    classes.sort(key=lambda c: -report.per_class[c].num_gt)

    fig = plt.figure(figsize=(13, 8), facecolor=_BG)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3], hspace=0.45, wspace=0.3)

    # ── Panel 1: summary table ──────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axis("off")
    rows = [
        ["Mode", mode],
        ["IoU threshold", f"{report.iou_threshold:.2f}"],
        [f"mAP@{report.iou_threshold:.2f}", f"{report.map50:.3f}"],
        ["Precision (micro)", f"{report.micro_precision:.3f}"],
        ["Recall (micro)", f"{report.micro_recall:.3f}"],
        ["F1 (micro)", f"{report.micro_f1:.3f}"],
    ]
    table = ax0.table(cellText=rows, colLabels=["Metric", "Value"],
                       cellLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(_FS + 1)
    table.scale(1, 1.6)
    for j in range(2):
        cell = table[0, j]
        cell.set_facecolor(_BLUE)
        cell.set_text_props(color="white", fontweight="bold")
    for i in range(1, len(rows) + 1):
        for j in range(2):
            cell = table[i, j]
            cell.set_facecolor("#EEF4FB" if i % 2 == 0 else "white")
            cell.set_edgecolor(_GRID)
    ax0.set_title("Ground-Truth Accuracy Summary", fontsize=11, fontweight="bold", pad=10)

    # ── Panel 2: TP / FP / FN stacked bar (overall) ─────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    total_tp = sum(report.per_class[c].tp for c in classes)
    total_fp = sum(report.per_class[c].fp for c in classes)
    total_fn = sum(report.per_class[c].fn for c in classes)
    labels = ["TP", "FP", "FN"]
    values = [total_tp, total_fp, total_fn]
    colors = [_GREEN, _ORANGE, "#C0392B"]
    bars = ax1.bar(labels, values, color=colors, edgecolor="white", zorder=2)
    for b, v in zip(bars, values):
        ax1.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom",
                  fontsize=_FS)
    _style_ax(ax1)
    ax1.set_title("Detection Outcomes (all classes)", fontsize=11, fontweight="bold")

    # ── Panel 3: per-class AP50 ──────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    if classes:
        aps = [report.per_class[c].ap for c in classes]
        y_pos = np.arange(len(classes))
        ax2.barh(y_pos, aps, color=_PURPLE, edgecolor="white", zorder=2)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(classes, fontsize=_FS - 1)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 1.0)
        ax2.set_xlabel("AP@" + f"{report.iou_threshold:.2f}", fontsize=_FS)
    _style_ax(ax2)
    ax2.xaxis.grid(True, color=_GRID, zorder=1)
    ax2.set_title("Per-Class Average Precision", fontsize=11, fontweight="bold")

    # ── Panel 4: per-class precision vs recall scatter ──────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    if classes:
        precs = [report.per_class[c].precision for c in classes]
        recs = [report.per_class[c].recall for c in classes]
        sizes = [max(20, report.per_class[c].num_gt * 3) for c in classes]
        ax3.scatter(recs, precs, s=sizes, c=_BLUE, alpha=0.7, edgecolor="white", zorder=2)
        for c, x, y in zip(classes, recs, precs):
            ax3.annotate(c, (x, y), fontsize=_FS - 2, alpha=0.8,
                         xytext=(3, 3), textcoords="offset points")
        ax3.set_xlim(-0.05, 1.05)
        ax3.set_ylim(-0.05, 1.05)
        ax3.set_xlabel("Recall", fontsize=_FS)
        ax3.set_ylabel("Precision", fontsize=_FS)
    _style_ax(ax3)
    ax3.xaxis.grid(True, color=_GRID, zorder=1)
    ax3.set_title("Per-Class Precision vs Recall\n(bubble size = # ground-truth boxes)",
                  fontsize=11, fontweight="bold")

    fig.suptitle("Real Accuracy Report (ground-truth based)", fontsize=13, fontweight="bold")
    return fig


def save_accuracy_dashboard(report: EvalReport, mode: str, save_path: str | Path) -> None:
    fig = build_accuracy_dashboard(report, mode)
    fig.savefig(save_path, dpi=130, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
