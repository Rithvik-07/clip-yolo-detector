#!/usr/bin/env python3
"""
infer.py
--------
Command-line inference script.

Usage examples
--------------
# Standard detection on an image
python infer.py --image path/to/img.jpg --mode standard

# Zero-shot detection
python infer.py --image path/to/img.jpg --mode zeroshot --prompts "red car,person"

# Few-shot detection (requires a populated prototype bank)
python infer.py --image path/to/img.jpg --mode fewshot

# Process a video
python infer.py --video path/to/video.mp4 --mode zeroshot --prompts "person,dog"

# Register a few-shot class
python infer.py --register --class-name wrench --support wrench1.jpg wrench2.jpg

# Webcam (index 0)
python infer.py --webcam 0 --mode standard
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger
from utils.pipeline import DetectionPipeline, DetectionMode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CLIP-YOLOv12 Hybrid Object Detection – CLI"
    )

    # Input sources
    src = p.add_mutually_exclusive_group()
    src.add_argument("--image", type=str, help="Path to input image")
    src.add_argument("--video", type=str, help="Path to input video file")
    src.add_argument("--webcam", type=int, default=None, help="Webcam index (e.g. 0)")

    # Mode
    p.add_argument(
        "--mode",
        choices=["standard", "fewshot", "zeroshot", "hybrid"],
        default="standard",
    )
    p.add_argument(
        "--prompts",
        type=str,
        default=None,
        help="Comma-separated text prompts for zeroshot/hybrid",
    )

    # Output
    p.add_argument("--output", type=str, default=None, help="Path to save output")

    # Few-shot registration
    p.add_argument("--register", action="store_true", help="Register a few-shot class")
    p.add_argument("--class-name", type=str, default=None)
    p.add_argument("--support", nargs="+", default=None, help="Support image paths")

    # Model config
    p.add_argument("--yolo-model", default="yolov8m.pt")
    p.add_argument("--clip-model", default="ViT-B/16")
    p.add_argument("--device", default="auto")
    p.add_argument("--confidence", type=float, default=0.25)
    p.add_argument("--max-frames", type=int, default=None)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    pipeline = DetectionPipeline(
        yolo_model_path=args.yolo_model,
        clip_model_name=args.clip_model,
        yolo_confidence=args.confidence,
        device=args.device,
    )

    # ── Registration mode ──────────────────────────────────────────────
    if args.register:
        if not args.class_name or not args.support:
            logger.error("--register requires --class-name and --support images")
            sys.exit(1)
        count = pipeline.fewshot.add_class_from_images(
            args.class_name, args.support
        )
        logger.info(
            f"Registered '{args.class_name}' with {count} support examples. "
            f"All classes: {pipeline.fewshot.registered_classes}"
        )
        return

    # ── Prepare prompts ────────────────────────────────────────────────
    prompts = (
        [p.strip() for p in args.prompts.split(",") if p.strip()]
        if args.prompts
        else None
    )
    mode = DetectionMode(args.mode)

    # ── Image inference ────────────────────────────────────────────────
    if args.image:
        result = pipeline.run(
            image=args.image,
            mode=mode,
            text_prompts=prompts,
            save_output=args.output or f"outputs/result_{Path(args.image).stem}.jpg",
        )
        logger.info(
            f"Mode={result['mode']} | Latency={result['latency_ms']:.1f}ms | "
            f"Detections={len(result['detections'])}"
        )
        for d in result["detections"]:
            clip_info = (
                f" → {d['clip_label']} ({d['clip_similarity']:.2f})"
                if d.get("clip_label")
                else ""
            )
            logger.info(f"  {d['class_name']} ({d['confidence']:.2f}){clip_info}")

    # ── Video / webcam inference ───────────────────────────────────────
    elif args.video or args.webcam is not None:
        source = args.video if args.video else args.webcam
        output = args.output or "outputs/video_output.mp4"
        pipeline.run_video(
            source=source,
            mode=mode,
            text_prompts=prompts,
            output_path=output,
            max_frames=args.max_frames,
        )
        logger.info(f"Video saved → {output}")

    else:
        logger.error("Please provide --image, --video, or --webcam")
        sys.exit(1)


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)
    main()
