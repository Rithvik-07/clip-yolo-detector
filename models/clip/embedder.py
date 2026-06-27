"""
models/clip/embedder.py
-----------------------
Wraps OpenAI CLIP to produce:
  • Image embeddings from PIL images or numpy arrays
  • Text embeddings from strings

All embeddings are L2-normalised so that cosine similarity == dot product.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from loguru import logger

try:
    import clip  # openai/CLIP
except ImportError:
    raise ImportError(
        "OpenAI CLIP is not installed.\n"
        "Run: pip install git+https://github.com/openai/CLIP.git"
    )


class CLIPEmbedder:
    """
    Lightweight CLIP wrapper.

    Parameters
    ----------
    model_name : str
        Any CLIP model string accepted by ``clip.load()``.
        Common options: "ViT-B/32", "ViT-B/16", "ViT-L/14".
    device : str | torch.device
        "cuda" | "cpu" | "mps"
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = "auto",
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)
        logger.info(f"Loading CLIP model '{model_name}' on {self.device} …")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        self.embedding_dim: int = self.model.visual.output_dim
        logger.info(f"CLIP ready – embedding dim={self.embedding_dim}")

    # ------------------------------------------------------------------
    # Image encoding
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode a list of PIL images (or numpy BGR arrays) into embeddings.

        Returns
        -------
        np.ndarray  shape (N, embedding_dim), float32, L2-normalised
        """
        pil_images: list[Image.Image] = []
        for img in images:
            if isinstance(img, np.ndarray):
                # OpenCV stores BGR; convert to RGB
                img = Image.fromarray(img[..., ::-1])
            pil_images.append(img)

        embeddings: list[np.ndarray] = []
        for start in range(0, len(pil_images), batch_size):
            batch = pil_images[start : start + batch_size]
            tensors = torch.stack(
                [self.preprocess(im) for im in batch]
            ).to(self.device)
            feats = self.model.encode_image(tensors)
            feats = F.normalize(feats, p=2, dim=-1)
            embeddings.append(feats.cpu().float().numpy())

        return np.concatenate(embeddings, axis=0)

    @torch.no_grad()
    def encode_image(
        self, image: Union[Image.Image, np.ndarray]
    ) -> np.ndarray:
        """Single-image convenience wrapper. Returns shape (embedding_dim,)."""
        return self.encode_images([image])[0]

    # ------------------------------------------------------------------
    # Text encoding
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 128,
    ) -> np.ndarray:
        """
        Encode a list of text prompts into embeddings.

        Returns
        -------
        np.ndarray  shape (N, embedding_dim), float32, L2-normalised
        """
        embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = clip.tokenize(batch, truncate=True).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = F.normalize(feats, p=2, dim=-1)
            embeddings.append(feats.cpu().float().numpy())
        return np.concatenate(embeddings, axis=0)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        """Single-text convenience wrapper. Returns shape (embedding_dim,)."""
        return self.encode_texts([text])[0]

    # ------------------------------------------------------------------
    # Similarity utilities
    # ------------------------------------------------------------------
    @staticmethod
    def cosine_similarity(
        a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """
        Compute pairwise cosine similarities.

        Parameters
        ----------
        a : shape (N, D) or (D,)
        b : shape (M, D) or (D,)

        Returns
        -------
        np.ndarray  shape (N, M)  – since both inputs are L2-normalised,
                    this equals the dot product.
        """
        a = np.atleast_2d(a).astype(np.float32)
        b = np.atleast_2d(b).astype(np.float32)
        return a @ b.T
