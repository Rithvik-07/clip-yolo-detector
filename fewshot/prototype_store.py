"""
fewshot/prototype_store.py
--------------------------
Manages a persistent prototype memory bank for few-shot detection.

Each class is represented by the mean (centroid) of all its support
image embeddings – a classic Prototypical Network approach.

The store can be:
  • Used in-memory (dict of arrays)
  • Saved / loaded from a JSON-lines file (embeddings stored as lists)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger


class PrototypeStore:
    """
    In-memory + persistent prototype bank.

    Attributes
    ----------
    prototypes : dict[str, np.ndarray]
        class_name → prototype embedding (D,)
    support_embeddings : dict[str, list[np.ndarray]]
        class_name → list of individual support embeddings
    """

    def __init__(self, store_path: Optional[str | Path] = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        # prototype per class (mean of support embeddings)
        self.prototypes: Dict[str, np.ndarray] = {}
        # raw support embeddings kept so we can update protos incrementally
        self.support_embeddings: Dict[str, List[np.ndarray]] = {}

        if self.store_path and self.store_path.exists():
            self.load(self.store_path)

    # ------------------------------------------------------------------
    # Add support examples
    # ------------------------------------------------------------------
    def add_support(
        self,
        class_name: str,
        embeddings: List[np.ndarray] | np.ndarray,
    ) -> None:
        """
        Register one or more support embeddings for a class.
        The prototype is recomputed as the mean of *all* support examples
        seen so far.

        Parameters
        ----------
        class_name : str
        embeddings : (N, D) or (D,) numpy array, or list of (D,) arrays
        """
        if isinstance(embeddings, np.ndarray):
            if embeddings.ndim == 1:
                embeddings = [embeddings]
            else:
                embeddings = list(embeddings)

        if class_name not in self.support_embeddings:
            self.support_embeddings[class_name] = []

        for emb in embeddings:
            emb = np.asarray(emb, dtype=np.float32)
            # Re-normalise just in case
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb /= norm
            self.support_embeddings[class_name].append(emb)

        self._update_prototype(class_name)
        logger.info(
            f"[PrototypeStore] '{class_name}' – "
            f"{len(self.support_embeddings[class_name])} support examples, "
            f"prototype updated."
        )

    def _update_prototype(self, class_name: str) -> None:
        """Recompute the prototype as the L2-normalised mean."""
        embs = np.stack(self.support_embeddings[class_name], axis=0)
        proto = embs.mean(axis=0)
        norm = np.linalg.norm(proto)
        if norm > 0:
            proto /= norm
        self.prototypes[class_name] = proto.astype(np.float32)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.0,
    ) -> list[dict]:
        """
        Find the closest class prototype(s) to a query embedding.

        Parameters
        ----------
        query_embedding : (D,) float32, L2-normalised
        top_k          : how many classes to return
        threshold      : minimum cosine similarity to include

        Returns
        -------
        list of dict, sorted by similarity descending:
            [{"class": str, "similarity": float}, ...]
        """
        if not self.prototypes:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).flatten()
        norm = np.linalg.norm(q)
        if norm > 0:
            q /= norm

        results: list[dict] = []
        for class_name, proto in self.prototypes.items():
            sim = float(np.dot(q, proto))
            if sim >= threshold:
                results.append({"class": class_name, "similarity": sim})

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def batch_query(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.0,
    ) -> list[list[dict]]:
        """
        Batch version of :meth:`query`.

        Parameters
        ----------
        query_embeddings : (N, D) float32
        """
        return [
            self.query(emb, top_k=top_k, threshold=threshold)
            for emb in query_embeddings
        ]

    # ------------------------------------------------------------------
    # Class management
    # ------------------------------------------------------------------
    def remove_class(self, class_name: str) -> bool:
        removed = class_name in self.prototypes
        self.prototypes.pop(class_name, None)
        self.support_embeddings.pop(class_name, None)
        return removed

    @property
    def class_names(self) -> list[str]:
        return sorted(self.prototypes.keys())

    def __len__(self) -> int:
        return len(self.prototypes)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Optional[str | Path] = None) -> None:
        save_path = Path(path or self.store_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        data: dict = {}
        for cls, embs in self.support_embeddings.items():
            data[cls] = [e.tolist() for e in embs]

        with open(save_path, "w") as f:
            json.dump(data, f)
        logger.info(f"[PrototypeStore] Saved {len(data)} classes → {save_path}")

    def load(self, path: Optional[str | Path] = None) -> None:
        load_path = Path(path or self.store_path)
        if not load_path.exists():
            logger.warning(f"[PrototypeStore] File not found: {load_path}")
            return

        with open(load_path) as f:
            data = json.load(f)

        for cls, embs_list in data.items():
            self.support_embeddings[cls] = [
                np.array(e, dtype=np.float32) for e in embs_list
            ]
            self._update_prototype(cls)

        logger.info(
            f"[PrototypeStore] Loaded {len(self.prototypes)} classes from {load_path}"
        )
