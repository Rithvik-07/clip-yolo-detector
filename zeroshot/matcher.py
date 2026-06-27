"""
zeroshot/matcher.py
-------------------
Zero-Shot Object Matcher.

For every YOLO detection crop, computes cosine similarity against
user-supplied text prompts.  No training or support images needed.

Workflow
--------
1. Encode text prompts once (cached until prompts change).
2. For every batch of crops → encode with CLIP image encoder.
3. Compute similarity matrix (crops × prompts).
4. Assign the best-matching text label to each Detection.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np
from loguru import logger
from PIL import Image

from models.clip import CLIPEmbedder
from models.yolo import Detection


class ZeroShotMatcher:
    """
    CLIP-based zero-shot classifier.

    Parameters
    ----------
    clip_embedder : CLIPEmbedder
    similarity_threshold : float
        Minimum cosine similarity to assign a label.
    """

    def __init__(
        self,
        clip_embedder: CLIPEmbedder,
        similarity_threshold: float = 0.25,
    ) -> None:
        self.embedder = clip_embedder
        self.similarity_threshold = similarity_threshold

        # Cache: prompt string → embedding
        self._prompt_cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Prompt management
    # ------------------------------------------------------------------
    def set_prompts(self, prompts: List[str]) -> None:
        """
        Pre-encode a list of text prompts and cache them.
        Call this whenever the prompt list changes.
        """
        # Only encode prompts that are not already cached
        new_prompts = [p for p in prompts if p not in self._prompt_cache]
        if new_prompts:
            embeddings = self.embedder.encode_texts(new_prompts)  # (N, D)
            for prompt, emb in zip(new_prompts, embeddings):
                self._prompt_cache[prompt] = emb
        logger.debug(f"[ZeroShot] {len(prompts)} prompts ready (cache size: {len(self._prompt_cache)})")

    def clear_cache(self) -> None:
        self._prompt_cache.clear()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def match(
        self,
        detections: List[Detection],
        prompts: List[str],
        top_k: int = 1,
    ) -> List[Detection]:
        """
        Assign zero-shot labels to each Detection based on text prompts.

        Parameters
        ----------
        detections : list[Detection]  (must have .crop set)
        prompts    : list of text descriptions
        top_k      : number of top matches to return (stored in .clip_label
                     as a comma-separated string when >1)

        Returns
        -------
        The same list with ``clip_label`` and ``clip_similarity`` filled.
        """
        if not detections or not prompts:
            return detections

        # Ensure prompts are encoded
        self.set_prompts(prompts)

        # Build prompt embedding matrix (P, D)
        prompt_matrix = np.stack(
            [self._prompt_cache[p] for p in prompts], axis=0
        )

        # Gather valid crops
        valid_indices = [i for i, d in enumerate(detections) if d.crop is not None]
        if not valid_indices:
            return detections

        pil_crops = [
            Image.fromarray(detections[i].crop[..., ::-1])
            for i in valid_indices
        ]

        # Encode crops: (N, D)
        crop_embeddings = self.embedder.encode_images(pil_crops)

        # Similarity matrix: (N, P)
        sim_matrix = crop_embeddings @ prompt_matrix.T

        for j, idx in enumerate(valid_indices):
            sims = sim_matrix[j]  # (P,)
            top_indices = np.argsort(sims)[::-1][:top_k]
            top_sims = sims[top_indices]
            top_prompts = [prompts[k] for k in top_indices]

            if top_sims[0] >= self.similarity_threshold:
                detections[idx].clip_label = ", ".join(top_prompts[:top_k])
                detections[idx].clip_similarity = float(top_sims[0])

        return detections

    def rank_regions(
        self,
        detections: List[Detection],
        query: str,
    ) -> List[Dict]:
        """
        Rank all detections by similarity to a single query string.

        Returns
        -------
        list of dict sorted by similarity descending:
            [{"detection_index": int, "label": str, "similarity": float}, ...]
        """
        self.set_prompts([query])
        query_emb = self._prompt_cache[query]  # (D,)

        valid = [(i, d) for i, d in enumerate(detections) if d.crop is not None]
        if not valid:
            return []

        pil_crops = [Image.fromarray(d.crop[..., ::-1]) for _, d in valid]
        crop_embeddings = self.embedder.encode_images(pil_crops)

        sims = crop_embeddings @ query_emb  # (N,)
        ranked = [
            {
                "detection_index": idx,
                "class_name": d.class_name,
                "similarity": float(sims[j]),
            }
            for j, (idx, d) in enumerate(valid)
        ]
        ranked.sort(key=lambda x: x["similarity"], reverse=True)
        return ranked
