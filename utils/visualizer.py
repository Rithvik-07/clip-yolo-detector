"""
utils/visualizer.py
-------------------
OpenCV-based visualization helpers.

Draws bounding boxes with:
  • YOLO class name + confidence
  • CLIP label + similarity score (when available)
  • Color-coded boxes per class
"""

from __future__ import annotations

import colorsys
import hashlib
import cv2
import numpy as np
from typing import List, Optional

from models.yolo import Detection


def _class_color(class_name: str) -> tuple[int, int, int]:
    """Deterministic BGR color for a class name."""
    h = int(hashlib.md5(class_name.encode()).hexdigest(), 16)
    hue = (h % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)  # BGR


def draw_detections(
    image: np.ndarray,
    detections: List[Detection],
    show_clip: bool = True,
    font_scale: float = 0.55,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw all detections onto *a copy* of the image.

    Parameters
    ----------
    image      : BGR numpy array
    detections : list of Detection
    show_clip  : whether to overlay CLIP label / similarity
    """
    canvas = image.copy()

    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        color = _class_color(det.class_name)

        # Bounding box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        # Primary label: YOLO class + confidence
        primary = f"{det.class_name} ({det.confidence:.2f})"

        # Secondary label: CLIP info
        secondary: Optional[str] = None
        if show_clip and det.clip_label is not None:
            sim_str = (
                f"{det.clip_similarity:.2f}"
                if det.clip_similarity is not None
                else "?"
            )
            secondary = f"CLIP: {det.clip_label} [{sim_str}]"

        # Draw label backgrounds + text
        _draw_label(canvas, primary, (x1, y1), color, font_scale, thickness)
        if secondary:
            label_h = _label_height(font_scale)
            _draw_label(
                canvas,
                secondary,
                (x1, y1 + label_h + 4),
                (30, 30, 30),
                font_scale * 0.9,
                1,
            )

    return canvas


def _label_height(font_scale: float) -> int:
    (_, h), baseline = cv2.getTextSize(
        "A", cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
    )
    return h + baseline + 4


def _draw_label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
) -> None:
    """Draw a filled rectangle behind text for readability."""
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    # Clamp to image boundary
    y = max(y, th + baseline + 4)
    # Background rectangle
    cv2.rectangle(
        canvas,
        (x, y - th - baseline - 2),
        (x + tw + 4, y + 2),
        color,
        cv2.FILLED,
    )
    # White text
    cv2.putText(
        canvas,
        text,
        (x + 2, y - baseline),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def save_image(image: np.ndarray, path: str) -> None:
    """Write a BGR image to disk."""
    cv2.imwrite(path, image)
