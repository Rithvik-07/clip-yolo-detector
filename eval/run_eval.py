"""
eval/run_eval.py
-----------------
Runs the real DetectionPipeline over a COCO-format benchmark dataset and
computes ground-truth accuracy: precision, recall, F1, AP per class, and
mAP@0.5 — as opposed to the confidence-proxy "accuracy" in the live
benchmark dashboard (utils/benchmark.py), which only measures the model's
self-reported confidence, not whether detections are actually correct.

IMPORTANT — environment requirements
-------------------------------------
This script needs torch + ultralytics + CLIP installed (see
requirements.txt) and a real YOLO weight file. It will NOT run in an
environment without those (e.g. a sandboxed code tool with no GPU/internet).
Run it on your own machine, a Colab notebook, or a GPU box.

Usage
-----
    python -m eval.run_eval \\
        --images-dir datasets/coco/val2017 \\
        --ann-file   datasets/coco/annotations/instances_val2017.json \\
        --mode standard \\
        --limit 200 \\
        --output-dir outputs/eval_report

    # zero-shot / hybrid modes (need --prompts; falls back to COCO class
    # names if omitted):
    python -m eval.run_eval --images-dir ... --ann-file ... --mode hybrid \\
        --prompts "person,car,bicycle,dog" --limit 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from eval.coco_dataset import CocoDataset
from eval.metrics import BoxGroundTruth, BoxPrediction, evaluate


def _build_pipeline(yolo_model: str, clip_model: str):
    try:
        from utils.pipeline import DetectionPipeline
    except ImportError as e:
        print(
            "\n[ERROR] Could not import the detection pipeline. This usually means "
            "torch / ultralytics / CLIP aren't installed in this environment.\n"
            "Run:  pip install -r requirements.txt\n"
            "(and, if needed: python -m spacy download en_core_web_sm)\n"
        )
        raise

    print(f"Loading pipeline (YOLO={yolo_model}, CLIP={clip_model}) ...")
    return DetectionPipeline(yolo_model_path=yolo_model, clip_model_name=clip_model)


def run_inference(
    pipeline,
    dataset: CocoDataset,
    mode: str,
    prompts: Optional[List[str]],
) -> tuple[list[BoxPrediction], list[float]]:
    """Runs the pipeline over every image in the dataset, returns flat
    prediction list + per-image latencies (ms)."""
    from utils.pipeline import DetectionMode

    mode_enum = DetectionMode(mode)
    predictions: List[BoxPrediction] = []
    latencies: List[float] = []

    n = len(dataset)
    for i, (rec, _gts) in enumerate(dataset):
        result = pipeline.run(str(rec.file_path), mode=mode_enum, text_prompts=prompts)
        latencies.append(result["latency_ms"])
        for det in result["detections"]:
            predictions.append(
                BoxPrediction(
                    image_id=rec.image_id,
                    class_name=det["class_name"],
                    confidence=float(det["confidence"]),
                    box=tuple(det["box"]),
                )
            )
        if (i + 1) % 20 == 0 or (i + 1) == n:
            print(f"  inferred {i + 1}/{n} images...")

    return predictions, latencies


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images-dir", required=True, help="Directory of COCO images")
    ap.add_argument("--ann-file", required=True, help="Path to instances_*.json")
    ap.add_argument(
        "--mode", default="standard", choices=["standard", "fewshot", "zeroshot", "hybrid"]
    )
    ap.add_argument(
        "--prompts", default=None,
        help="Comma-separated text prompts for zeroshot/hybrid mode "
             "(defaults to the dataset's own COCO class names if omitted)",
    )
    ap.add_argument("--yolo-model", default="yolov8m.pt")
    ap.add_argument("--clip-model", default="ViT-B/16")
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="Only evaluate first N images")
    ap.add_argument(
        "--classes", default=None,
        help="Comma-separated subset of class names to restrict ground truth to "
             "(default: all 80 COCO classes)",
    )
    ap.add_argument("--output-dir", default="outputs/eval_report")
    args = ap.parse_args()

    category_filter = args.classes.split(",") if args.classes else None
    dataset = CocoDataset(
        args.images_dir, args.ann_file, limit=args.limit, category_filter=category_filter
    )
    if len(dataset) == 0:
        print("[ERROR] No images found — check --images-dir / --ann-file paths.")
        sys.exit(1)
    print(f"Loaded {len(dataset)} images, {len(dataset.all_ground_truth())} ground-truth boxes "
          f"across {len(dataset.class_names)} classes.")

    prompts = args.prompts.split(",") if args.prompts else None
    if prompts is None and args.mode in ("zeroshot", "hybrid"):
        prompts = dataset.class_names
        print(f"No --prompts given; using the dataset's {len(prompts)} class names as prompts.")

    pipeline = _build_pipeline(args.yolo_model, args.clip_model)

    t0 = time.time()
    predictions, latencies = run_inference(pipeline, dataset, args.mode, prompts)
    elapsed = time.time() - t0
    print(f"Inference done in {elapsed:.1f}s over {len(dataset)} images "
          f"({len(predictions)} total detections).")

    ground_truths = dataset.all_ground_truth()
    report = evaluate(
        predictions, ground_truths,
        iou_threshold=args.iou_threshold,
        class_names=dataset.class_names,
    )

    # ── Console summary ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"ACCURACY REPORT  (mode={args.mode}, IoU>={args.iou_threshold})")
    print("=" * 60)
    print(f"mAP@{args.iou_threshold:.2f}          : {report.map50:.4f}")
    print(f"Precision (micro)  : {report.micro_precision:.4f}")
    print(f"Recall (micro)     : {report.micro_recall:.4f}")
    print(f"F1 (micro)         : {report.micro_f1:.4f}")
    print(f"Avg latency (ms)   : {sum(latencies)/len(latencies):.1f}")
    print("\nPer-class (only classes with ground truth shown):")
    print(f"{'class':<15}{'GT':>6}{'TP':>6}{'FP':>6}{'FN':>6}{'Prec':>8}{'Rec':>8}{'AP50':>8}")
    for name, r in sorted(report.per_class.items(), key=lambda kv: -kv[1].num_gt):
        if r.num_gt == 0:
            continue
        print(f"{name:<15}{r.num_gt:>6}{r.tp:>6}{r.fp:>6}{r.fn:>6}"
              f"{r.precision:>8.3f}{r.recall:>8.3f}{r.ap:>8.3f}")

    # ── Save JSON report ───────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "accuracy_report.json"
    payload = report.to_dict()
    payload["mode"] = args.mode
    payload["num_images"] = len(dataset)
    payload["avg_latency_ms"] = round(sum(latencies) / len(latencies), 2)
    with open(report_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved JSON report -> {report_path}")

    # ── Visual dashboard ────────────────────────────────────────────────
    try:
        from eval.visualize_report import save_accuracy_dashboard
        fig_path = out_dir / "accuracy_dashboard.png"
        save_accuracy_dashboard(report, mode=args.mode, save_path=fig_path)
        print(f"Saved visual dashboard -> {fig_path}")
    except Exception as e:
        print(f"[WARN] Could not generate visual dashboard: {e}")


if __name__ == "__main__":
    main()
