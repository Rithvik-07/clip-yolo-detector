"""
fewshot/detector.py
-------------------
Few-Shot Object Detector.

Workflow
--------
1. YOLO detects all objects and produces crops.
2. CLIPEmbedder encodes each crop.
3. PrototypeStore matches crops to registered class prototypes.
4. Each Detection is annotated with its few-shot label.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from loguru import logger
from PIL import Image

from models.clip import CLIPEmbedder
from models.yolo import Detection
from .prototype_store import PrototypeStore


class FewShotDetector:
    """
    Combines CLIP embeddings with a prototype memory bank for
    zero-retraining few-shot classification of YOLO detections.

    Parameters
    ----------
    clip_embedder : CLIPEmbedder
    store_path : str | Path | None
        Where to persist / load the prototype bank.
    similarity_threshold : float
        Minimum cosine similarity to accept a few-shot match.
    """

    def __init__(
        self,
        clip_embedder: CLIPEmbedder,
        store_path: Optional[Union[str, Path]] = "fewshot/prototype_bank.json",
        similarity_threshold: float = 0.60,
    ) -> None:
        self.embedder = clip_embedder
        self.store = PrototypeStore(store_path=store_path)
        self.similarity_threshold = similarity_threshold

    # ------------------------------------------------------------------
    # Registration API
    # ------------------------------------------------------------------
    def add_class_from_images(
        self,
        class_name: str,
        images: List[Union[np.ndarray, Image.Image, str, Path]],
        save: bool = True,
    ) -> int:
        """
        Register a new class using support images.

        Parameters
        ----------
        class_name : str
            Human-readable label, e.g. "wrench".
        images : list
            PIL Images, numpy BGR arrays, or file paths.
        save : bool
            Persist the updated store after adding.

        Returns
        -------
        int  – total number of support images registered for this class.
        """
        pil_images: list[Image.Image] = []
        for img in images:
            if isinstance(img, (str, Path)):
                img = Image.open(img).convert("RGB")
            elif isinstance(img, np.ndarray):
                img = Image.fromarray(img[..., ::-1])
            pil_images.append(img)

        embeddings = self.embedder.encode_images(pil_images)  # (N, D)
        self.store.add_support(class_name, embeddings)

        if save:
            self.store.save()

        return len(self.store.support_embeddings[class_name])

    def add_class_from_embedding(
        self,
        class_name: str,
        embedding: np.ndarray,
        save: bool = True,
    ) -> None:
        """Add a single pre-computed embedding for a class."""
        self.store.add_support(class_name, [embedding])
        if save:
            self.store.save()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def classify_detections(
        self,
        detections: List[Detection],
        top_k: int = 1,
    ) -> List[Detection]:
        """
        Embed each detection's crop and match against prototypes.
        Results are written back onto the Detection objects in-place.

        Parameters
        ----------
        detections : list of Detection objects (must have .crop set)
        top_k      : how many prototype classes to retrieve per crop

        Returns
        -------
        The same list with ``clip_label`` and ``clip_similarity`` filled.
        """
        if not detections or not self.store.prototypes:
            return detections

        # Gather crops (skip if missing)
        valid_indices = [
            i for i, d in enumerate(detections) if d.crop is not None
        ]
        if not valid_indices:
            return detections

        crops = [
            Image.fromarray(detections[i].crop[..., ::-1])
            for i in valid_indices
        ]

        embeddings = self.embedder.encode_images(crops)  # (N, D)

        for j, idx in enumerate(valid_indices):
            matches = self.store.query(
                embeddings[j],
                top_k=top_k,
                threshold=self.similarity_threshold,
            )
            if matches:
                best = matches[0]
                detections[idx].clip_label = best["class"]
                detections[idx].clip_similarity = best["similarity"]

        return detections

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    @property
    def registered_classes(self) -> list[str]:
        return self.store.class_names

    def remove_class(self, class_name: str) -> bool:
        removed = self.store.remove_class(class_name)
        if removed:
            self.store.save()
        return removed
