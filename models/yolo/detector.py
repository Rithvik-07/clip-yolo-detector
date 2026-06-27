"""
models/yolo/detector.py
-----------------------
Wraps Ultralytics YOLO (v8–v12 share the same API) to:
  • Run inference on images, video frames, or paths
  • Return structured detection results
  • Extract cropped object regions for downstream CLIP processing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from loguru import logger

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError(
        "Ultralytics is not installed.\nRun: pip install ultralytics"
    )


@dataclass
class Detection:
    """Single object detection result."""

    box: np.ndarray        # [x1, y1, x2, y2] in pixels (float32)
    confidence: float
    class_id: int
    class_name: str
    crop: Optional[np.ndarray] = field(default=None, repr=False)
    # Filled in by CLIP stages:
    clip_label: Optional[str] = None
    clip_similarity: Optional[float] = None

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.box
        return int(x1), int(y1), int(x2), int(y2)

    def to_dict(self) -> dict:
        return {
            "box": self.box.tolist(),
            "confidence": round(float(self.confidence), 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "clip_label": self.clip_label,
            "clip_similarity": (
                round(float(self.clip_similarity), 4)
                if self.clip_similarity is not None
                else None
            ),
        }


class YOLODetector:
    """
    Production YOLO detector.

    Parameters
    ----------
    model_path : str | Path
        Path to a .pt weight file **or** a model name understood by
        Ultralytics (e.g. "yolov8n.pt", "yolo12n.pt").
    confidence_threshold : float
        Minimum detection confidence to keep.
    iou_threshold : float
        NMS IoU threshold.
    device : str
        "auto" | "cpu" | "cuda" | "mps"
    crop_padding : int
        Extra pixels added on each side when cropping object regions.
    """

    def __init__(
        self,
        model_path: Union[str, Path] = "yolov8n.pt",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "auto",
        crop_padding: int = 10,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.crop_padding = crop_padding

        if device == "auto":
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        logger.info(f"Loading YOLO from '{model_path}' on {self.device} …")
        self.model = YOLO(str(model_path))
        self.class_names: dict[int, str] = self.model.names  # {id: name}
        logger.info(f"YOLO ready – {len(self.class_names)} classes")

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------
    def detect(
        self,
        image: Union[np.ndarray, str, Path],
        extract_crops: bool = True,
    ) -> list[Detection]:
        """
        Run detection on a single image.

        Parameters
        ----------
        image : np.ndarray (H,W,3 BGR) or a file path
        extract_crops : bool
            Whether to crop each detected region and attach to Detection.

        Returns
        -------
        list[Detection]  sorted by confidence descending
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise FileNotFoundError(f"Could not read image: {image}")

        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            iou=0.50,
            device=self.device,
            agnostic_nms=True,
            max_det=100,
            verbose=False,
        )

        detections: list[Detection] = []
        result = results[0]  # single image

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        h, w = image.shape[:2]

        for box, conf, cls_id in zip(boxes_xyxy, confs, cls_ids):
            crop: Optional[np.ndarray] = None
            if extract_crops:
                crop = self._extract_crop(image, box, h, w)

            detections.append(
                Detection(
                    box=box.astype(np.float32),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=self.class_names.get(int(cls_id), "unknown"),
                    crop=crop,
                )
            )

        # Sort by confidence descending
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_batch(
        self,
        images: list[np.ndarray],
        extract_crops: bool = True,
    ) -> list[list[Detection]]:
        """Run detection on a batch of images."""
        return [self.detect(img, extract_crops) for img in images]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _extract_crop(
        self,
        image: np.ndarray,
        box: np.ndarray,
        h: int,
        w: int,
    ) -> np.ndarray:
        x1, y1, x2, y2 = box
        pad = self.crop_padding
        x1 = max(0, int(x1) - pad)
        y1 = max(0, int(y1) - pad)
        x2 = min(w, int(x2) + pad)
        y2 = min(h, int(y2) + pad)
        return image[y1:y2, x1:x2].copy()

    @property
    def class_list(self) -> list[str]:
        return [self.class_names[i] for i in sorted(self.class_names)]
