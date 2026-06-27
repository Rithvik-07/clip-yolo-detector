"""
utils/pipeline.py
-----------------
DetectionPipeline – the single entry point that combines all stages.

Modes
-----
  standard  → YOLO only
  fewshot   → YOLO + CLIP prototype matching
  zeroshot  → YOLO + CLIP text matching
  hybrid    → YOLO + both, merged by weighted score
"""

from __future__ import annotations
import os
import time
from enum import Enum
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from loguru import logger

from models.yolo import YOLODetector, Detection
from models.clip import CLIPEmbedder
from fewshot import FewShotDetector
from zeroshot import ZeroShotMatcher
from parser import CompositionParser
from .visualizer import draw_detections, save_image


class DetectionMode(str, Enum):
    STANDARD = "standard"
    FEWSHOT = "fewshot"
    ZEROSHOT = "zeroshot"
    HYBRID = "hybrid"


class DetectionPipeline:
    """
    Unified detection pipeline.

    Parameters
    ----------
    yolo_model_path       : YOLO weight path or name (e.g. "yolov8n.pt")
    clip_model_name       : CLIP variant (e.g. "ViT-B/32")
    prototype_store_path  : path to persist few-shot memory bank
    yolo_confidence       : YOLO detection threshold
    fewshot_threshold     : cosine similarity threshold for few-shot matching
    zeroshot_threshold    : cosine similarity threshold for zero-shot matching
    hybrid_yolo_weight    : weight for YOLO confidence in hybrid scoring
    hybrid_clip_weight    : weight for CLIP similarity in hybrid scoring
    device                : "auto" | "cuda" | "cpu" | "mps"
    """

    def __init__(
        self,
        yolo_model_path: str = "yolov8x.pt",
        clip_model_name: str = "ViT-B/16",
        prototype_store_path: str = "fewshot/prototype_bank.json",
        yolo_confidence: float = float(os.getenv("YOLO_CONFIDENCE", "0.15")),
        fewshot_threshold: float = 0.60,
        zeroshot_threshold: float = 0.25,
        hybrid_yolo_weight: float = 0.60,
        hybrid_clip_weight: float = 0.40,
        device: str = "auto",
    ) -> None:
        # Shared CLIP embedder (loaded once)
        self.clip = CLIPEmbedder(model_name=clip_model_name, device=device)

        # YOLO detector
        self.yolo = YOLODetector(
            model_path=yolo_model_path,
            confidence_threshold=yolo_confidence,
            device=device,
        )

        # Few-shot detector
        self.fewshot = FewShotDetector(
            clip_embedder=self.clip,
            store_path=prototype_store_path,
            similarity_threshold=fewshot_threshold,
        )

        # Zero-shot matcher
        self.zeroshot = ZeroShotMatcher(
            clip_embedder=self.clip,
            similarity_threshold=zeroshot_threshold,
        )

        # NLP parser
        self.parser = CompositionParser()

        self.hybrid_yolo_weight = hybrid_yolo_weight
        self.hybrid_clip_weight = hybrid_clip_weight

        logger.info("DetectionPipeline initialised.")

    # ------------------------------------------------------------------
    # Main inference entry point
    # ------------------------------------------------------------------
    def run(
        self,
        image: Union[np.ndarray, str, Path],
        mode: DetectionMode = DetectionMode.STANDARD,
        text_prompts: Optional[List[str]] = None,
        save_output: Optional[str] = None,
    ) -> dict:
        """
        Run the full detection pipeline on a single image.

        Parameters
        ----------
        image        : BGR numpy array or path to image file
        mode         : DetectionMode
        text_prompts : list of text queries (used in zeroshot / hybrid)
        save_output  : optional path to write annotated image

        Returns
        -------
        dict with keys:
          "detections" : list of Detection.to_dict()
          "mode"       : str
          "latency_ms" : float
          "annotated"  : np.ndarray (annotated BGR image)
        """
        t0 = time.perf_counter()

        # Load image if a path was given
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise FileNotFoundError(f"Cannot read: {image}")

        # ── Stage 1: YOLO ──────────────────────────────────────────────
        detections = self.yolo.detect(image, extract_crops=True)

        # ── Stage 2+: semantic stages ──────────────────────────────────
        if mode == DetectionMode.FEWSHOT:
            detections = self.fewshot.classify_detections(detections)

        elif mode == DetectionMode.ZEROSHOT:
            prompts = self._resolve_prompts(text_prompts)
            detections = self.zeroshot.match(detections, prompts)

        elif mode == DetectionMode.HYBRID:
            prompts = self._resolve_prompts(text_prompts)
            # Run both
            detections = self.fewshot.classify_detections(detections)
            detections = self.zeroshot.match(detections, prompts)
            # Merge scores
            detections = self._merge_hybrid_scores(detections)

        # ── Visualize ──────────────────────────────────────────────────
        show_clip = mode != DetectionMode.STANDARD
        annotated = draw_detections(image, detections, show_clip=show_clip)

        if save_output:
            save_image(annotated, save_output)
            logger.info(f"Saved annotated image → {save_output}")

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "detections": [d.to_dict() for d in detections],
            "mode": mode.value,
            "latency_ms": round(latency_ms, 2),
            "annotated": annotated,
        }

    # ------------------------------------------------------------------
    # Video / webcam inference
    # ------------------------------------------------------------------
    def run_video(
        self,
        source: Union[str, int],
        mode: DetectionMode = DetectionMode.STANDARD,
        text_prompts: Optional[List[str]] = None,
        output_path: Optional[str] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        """
        Process a video file or webcam stream frame-by-frame.

        Parameters
        ----------
        source      : file path or webcam index (0)
        output_path : optional .mp4 path to write results
        max_frames  : stop after this many frames (useful for testing)
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        writer: Optional[cv2.VideoWriter] = None
        if output_path:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                result = self.run(frame, mode=mode, text_prompts=text_prompts)
                annotated = result["annotated"]

                if writer:
                    writer.write(annotated)

                # Show live if display available
                try:
                    cv2.imshow("Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except Exception:
                    pass  # headless environment

                frame_idx += 1
                if max_frames and frame_idx >= max_frames:
                    break
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve_prompts(self, prompts: Optional[List[str]]) -> List[str]:
        """Fall back to YOLO class names when no prompts supplied."""
        if prompts:
            return prompts
        return self.yolo.class_list[:80]  # first 80 COCO classes

    def _merge_hybrid_scores(
        self, detections: List[Detection]
    ) -> List[Detection]:
        """
        Compute a weighted hybrid score and choose the best label source.
        The hybrid score = yolo_weight * conf + clip_weight * clip_sim.
        """
        w_y = self.hybrid_yolo_weight
        w_c = self.hybrid_clip_weight
        for det in detections:
            clip_sim = det.clip_similarity or 0.0
            hybrid_score = w_y * det.confidence + w_c * clip_sim
            det.confidence = round(hybrid_score, 4)

        detections = [d for d in detections if d.confidence >= 0.35]

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
