"""
eval/metrics.py
----------------
Ground-truth-based accuracy metrics for the CLIP-YOLO pipeline.

Unlike utils/benchmark.py's "accuracy proxy" (which just measures what
fraction of detections exceed a confidence threshold — a measure of the
model's *self-reported confidence*, not correctness), everything in this
module compares predictions against labeled ground truth boxes and
therefore measures actual detection *correctness*.

Metrics implemented
--------------------
- IoU (Intersection-over-Union) between two boxes
- Greedy TP/FP/FN matching per class, per image (standard detection eval
  protocol — same idea used by COCO / PASCAL VOC)
- Precision, Recall, F1 at the model's actual operating point (its real
  confidence threshold at inference time)
- Average Precision (AP) per class via the full precision-recall curve,
  using the PASCAL VOC "all-points" interpolated-envelope method
- mean Average Precision (mAP) across classes

No dependency on torch / ultralytics — this module only needs numpy, so
its correctness can be verified with synthetic data even in environments
where the detection models themselves can't run (see eval/test_metrics.py).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BoxPrediction:
    image_id: str
    class_name: str
    confidence: float
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class BoxGroundTruth:
    image_id: str
    class_name: str
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class ClassResult:
    class_name: str
    num_gt: int
    num_pred: int
    tp: int          # true positives at the model's actual confidence threshold
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ap: float         # Average Precision (full PR curve), IoU >= iou_threshold


@dataclass
class EvalReport:
    iou_threshold: float
    per_class: Dict[str, ClassResult]
    map50: float            # mean AP across classes with at least 1 GT box
    micro_precision: float  # precision pooling all classes together
    micro_recall: float
    micro_f1: float

    def to_dict(self) -> dict:
        return {
            "iou_threshold": self.iou_threshold,
            "map50": round(self.map50, 4),
            "micro_precision": round(self.micro_precision, 4),
            "micro_recall": round(self.micro_recall, 4),
            "micro_f1": round(self.micro_f1, 4),
            "per_class": {
                name: {
                    "num_gt": r.num_gt,
                    "num_pred": r.num_pred,
                    "tp": r.tp,
                    "fp": r.fp,
                    "fn": r.fn,
                    "precision": round(r.precision, 4),
                    "recall": round(r.recall, 4),
                    "f1": round(r.f1, 4),
                    "ap50": round(r.ap, 4),
                }
                for name, r in self.per_class.items()
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# Core geometry
# ─────────────────────────────────────────────────────────────────────────────

def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-Union of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


# ─────────────────────────────────────────────────────────────────────────────
# Average Precision (PASCAL VOC "all-points" interpolation)
# ─────────────────────────────────────────────────────────────────────────────

def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Compute AP as the area under the precision/recall curve, using the
    monotonic precision envelope (precision at each recall point is the
    max precision for any recall >= that point). This is the standard
    PASCAL VOC 2010+ / "all-points" method and is equivalent in spirit
    to COCO's 101-point interpolation, just computed exactly rather than
    by sampling.
    """
    if len(recalls) == 0:
        return 0.0

    # Prepend/append sentinel points
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    # Monotonic envelope: precision can only decrease as recall increases
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # Integrate area under the step curve
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


# ─────────────────────────────────────────────────────────────────────────────
# Matching: greedy, per class, per image (COCO/VOC-style protocol)
# ─────────────────────────────────────────────────────────────────────────────

def _match_class(
    preds: List[BoxPrediction],
    gts: List[BoxGroundTruth],
    iou_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Returns (tp_flags, fp_flags, num_gt) for ONE class, across all images,
    where preds is already sorted by confidence descending.

    Protocol (standard for detection benchmarks):
      - A predicted box is a TP if its IoU with some *unmatched* GT box of
        the same class, in the same image, is >= iou_threshold.
      - Each GT box can be matched at most once (claimed by the highest-
        confidence prediction that hits it).
      - Predictions that don't hit any unmatched GT box are FP.
      - GT boxes never matched are FN (implicit: num_gt - num_matched).
    """
    # group GT boxes by image, track which have been claimed
    gt_by_image: Dict[str, List[BoxGroundTruth]] = defaultdict(list)
    for g in gts:
        gt_by_image[g.image_id].append(g)
    claimed: Dict[str, List[bool]] = {
        img_id: [False] * len(boxes) for img_id, boxes in gt_by_image.items()
    }

    tp = np.zeros(len(preds), dtype=np.float64)
    fp = np.zeros(len(preds), dtype=np.float64)

    for i, pred in enumerate(preds):
        candidates = gt_by_image.get(pred.image_id, [])
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(candidates):
            if claimed[pred.image_id][j]:
                continue
            cur_iou = iou(pred.box, gt.box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_j = j

        if best_j >= 0 and best_iou >= iou_threshold:
            claimed[pred.image_id][best_j] = True
            tp[i] = 1.0
        else:
            fp[i] = 1.0

    return tp, fp, len(gts)


def evaluate(
    predictions: List[BoxPrediction],
    ground_truths: List[BoxGroundTruth],
    iou_threshold: float = 0.5,
    class_names: List[str] | None = None,
) -> EvalReport:
    """
    Full dataset evaluation. Computes, per class:
      - AP (area under the full precision/recall curve)
      - precision/recall/F1 AT the operating point actually produced by
        the model (i.e. treating every returned detection as "positive" —
        this reflects the real confidence threshold the pipeline used)
    and aggregates into mAP@iou_threshold plus micro-averaged P/R/F1.
    """
    classes = class_names or sorted(
        {p.class_name for p in predictions} | {g.class_name for g in ground_truths}
    )

    per_class: Dict[str, ClassResult] = {}
    total_tp = total_fp = total_fn = 0

    for cls in classes:
        cls_preds = [p for p in predictions if p.class_name == cls]
        cls_gts = [g for g in ground_truths if g.class_name == cls]
        cls_preds.sort(key=lambda p: p.confidence, reverse=True)

        tp_flags, fp_flags, num_gt = _match_class(cls_preds, cls_gts, iou_threshold)

        tp_cum = np.cumsum(tp_flags)
        fp_cum = np.cumsum(fp_flags)
        recalls = tp_cum / num_gt if num_gt > 0 else np.zeros_like(tp_cum)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

        ap = average_precision(recalls, precisions) if num_gt > 0 else 0.0

        tp_count = int(tp_flags.sum())
        fp_count = int(fp_flags.sum())
        fn_count = num_gt - tp_count

        precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
        recall = tp_count / num_gt if num_gt > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        per_class[cls] = ClassResult(
            class_name=cls,
            num_gt=num_gt,
            num_pred=len(cls_preds),
            tp=tp_count,
            fp=fp_count,
            fn=fn_count,
            precision=precision,
            recall=recall,
            f1=f1,
            ap=ap,
        )

        total_tp += tp_count
        total_fp += fp_count
        total_fn += fn_count

    # mAP only over classes that actually appear in ground truth
    aps = [r.ap for r in per_class.values() if r.num_gt > 0]
    map50 = float(np.mean(aps)) if aps else 0.0

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )

    return EvalReport(
        iou_threshold=iou_threshold,
        per_class=per_class,
        map50=map50,
        micro_precision=micro_precision,
        micro_recall=micro_recall,
        micro_f1=micro_f1,
    )
