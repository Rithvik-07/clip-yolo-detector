"""
eval/test_metrics.py
---------------------
Synthetic correctness tests for eval/metrics.py.

These don't touch YOLO/CLIP at all — they construct small, hand-checkable
prediction/ground-truth sets so the matching + AP math can be verified
independently of having a GPU, internet access, or a real dataset.

Run with:  python -m eval.test_metrics
(or via pytest, if installed: pytest eval/test_metrics.py -v)
"""

from eval.metrics import BoxPrediction, BoxGroundTruth, iou, evaluate, average_precision
import numpy as np


def approx(a, b, tol=1e-6):
    return abs(a - b) < tol


def test_iou_basic():
    # identical boxes -> IoU 1.0
    assert approx(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
    # no overlap -> IoU 0.0
    assert approx(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
    # half overlap: box A 0-10x0-10 (area 100), box B 5-15x0-10 (area 100)
    # intersection: 5-10x0-10 = area 50. union = 100+100-50 = 150. iou = 50/150
    assert approx(iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
    print("test_iou_basic OK")


def test_perfect_detector():
    """If every prediction exactly matches a GT box with high confidence,
    precision = recall = AP = 1.0."""
    gts = [
        BoxGroundTruth("img1", "car", (0, 0, 10, 10)),
        BoxGroundTruth("img1", "car", (20, 20, 30, 30)),
        BoxGroundTruth("img2", "car", (0, 0, 10, 10)),
    ]
    preds = [
        BoxPrediction("img1", "car", 0.95, (0, 0, 10, 10)),
        BoxPrediction("img1", "car", 0.90, (20, 20, 30, 30)),
        BoxPrediction("img2", "car", 0.99, (0, 0, 10, 10)),
    ]
    report = evaluate(preds, gts, iou_threshold=0.5)
    r = report.per_class["car"]
    assert r.tp == 3 and r.fp == 0 and r.fn == 0
    assert approx(r.precision, 1.0) and approx(r.recall, 1.0) and approx(r.ap, 1.0)
    assert approx(report.map50, 1.0)
    print("test_perfect_detector OK")


def test_missed_detection_and_false_positive():
    """2 GT boxes, only 1 correctly predicted, plus 1 spurious FP prediction."""
    gts = [
        BoxGroundTruth("img1", "person", (0, 0, 10, 10)),
        BoxGroundTruth("img1", "person", (50, 50, 60, 60)),  # will be missed
    ]
    preds = [
        BoxPrediction("img1", "person", 0.9, (0, 0, 10, 10)),       # TP
        BoxPrediction("img1", "person", 0.8, (100, 100, 110, 110)),  # FP, no GT nearby
    ]
    report = evaluate(preds, gts, iou_threshold=0.5)
    r = report.per_class["person"]
    assert r.tp == 1, r.tp
    assert r.fp == 1, r.fp
    assert r.fn == 1, r.fn
    assert approx(r.precision, 0.5)
    assert approx(r.recall, 0.5)
    print("test_missed_detection_and_false_positive OK")


def test_low_iou_counts_as_false_positive():
    """A prediction that overlaps a GT box but below the IoU threshold
    must be scored as FP (not TP) — this is what separates 'roughly in
    the right place' from 'correct detection'."""
    gts = [BoxGroundTruth("img1", "dog", (0, 0, 10, 10))]
    # shifted box: overlap exists but IoU well below 0.5
    preds = [BoxPrediction("img1", "dog", 0.9, (7, 7, 17, 17))]
    report = evaluate(preds, gts, iou_threshold=0.5)
    r = report.per_class["dog"]
    assert r.tp == 0 and r.fp == 1 and r.fn == 1
    print("test_low_iou_counts_as_false_positive OK")


def test_duplicate_detection_only_one_tp():
    """Two predictions hit the same GT box — only the higher-confidence
    one should count as TP; the second is a FP (can't double-count a GT)."""
    gts = [BoxGroundTruth("img1", "cat", (0, 0, 10, 10))]
    preds = [
        BoxPrediction("img1", "cat", 0.95, (0, 0, 10, 10)),
        BoxPrediction("img1", "cat", 0.70, (1, 1, 11, 11)),  # also overlaps same GT
    ]
    report = evaluate(preds, gts, iou_threshold=0.5)
    r = report.per_class["cat"]
    assert r.tp == 1 and r.fp == 1 and r.fn == 0
    print("test_duplicate_detection_only_one_tp OK")


def test_average_precision_known_curve():
    """Hand-computed AP for a simple 3-point precision/recall curve."""
    # recall:    [0.33, 0.33, 0.67, 1.0]
    # precision: [1.0,  0.5,  0.67, 0.75]
    recalls = np.array([0.33, 0.33, 0.67, 1.0])
    precisions = np.array([1.0, 0.5, 0.67, 0.75])
    ap = average_precision(recalls, precisions)
    # Envelope (monotonic max from the right): [1.0, 0.75, 0.75, 0.75]
    # at recall jumps 0->0.33 (env=1.0), 0.33->0.67 (env=0.75), 0.67->1.0 (env=0.75)
    expected = 0.33 * 1.0 + 0.34 * 0.75 + 0.33 * 0.75
    assert approx(ap, expected, tol=1e-2), (ap, expected)
    print("test_average_precision_known_curve OK")


def test_class_with_no_ground_truth_excluded_from_map():
    """A class that only appears in predictions (never in GT) shouldn't
    drag mAP down to 0 for that class — it's excluded from the mean."""
    gts = [BoxGroundTruth("img1", "car", (0, 0, 10, 10))]
    preds = [
        BoxPrediction("img1", "car", 0.9, (0, 0, 10, 10)),
        BoxPrediction("img1", "bicycle", 0.9, (50, 50, 60, 60)),  # no bicycle in GT at all
    ]
    report = evaluate(preds, gts, iou_threshold=0.5)
    assert approx(report.map50, 1.0)  # only "car" (AP=1.0) counts toward mAP
    assert report.per_class["bicycle"].num_gt == 0
    print("test_class_with_no_ground_truth_excluded_from_map OK")


if __name__ == "__main__":
    test_iou_basic()
    test_perfect_detector()
    test_missed_detection_and_false_positive()
    test_low_iou_counts_as_false_positive()
    test_duplicate_detection_only_one_tp()
    test_average_precision_known_curve()
    test_class_with_no_ground_truth_excluded_from_map()
    print("\nAll synthetic metric tests passed.")
