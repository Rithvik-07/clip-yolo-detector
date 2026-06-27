"""
eval/coco_dataset.py
---------------------
Lightweight COCO-format dataset loader (no pycocotools dependency).

Expects the standard COCO directory layout:

    your_dataset/
      annotations/
        instances_val2017.json   (or any COCO-format instances file)
      images/
        000000000139.jpg
        000000000285.jpg
        ...

The annotation JSON must follow the standard COCO schema:
    {
      "images": [{"id": 139, "file_name": "000000000139.jpg", ...}, ...],
      "annotations": [{"image_id": 139, "category_id": 1,
                        "bbox": [x, y, w, h]}, ...],
      "categories": [{"id": 1, "name": "person"}, ...]
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from eval.metrics import BoxGroundTruth


@dataclass
class ImageRecord:
    image_id: str
    file_path: Path
    width: Optional[int]
    height: Optional[int]


class CocoDataset:
    """
    Parameters
    ----------
    images_dir : directory containing the actual image files
    ann_file   : path to the COCO-format instances_*.json file
    limit      : if set, only keep the first N images (by id order in the
                 JSON) — useful for quick smoke-tests before running a
                 full evaluation, since COCO val2017 is 5000 images.
    category_filter : if set, only keep ground-truth boxes for these
                 category names (case-insensitive). Leave None to use all
                 80 COCO categories.
    """

    def __init__(
        self,
        images_dir: str | Path,
        ann_file: str | Path,
        limit: Optional[int] = None,
        category_filter: Optional[List[str]] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        with open(ann_file, "r") as f:
            data = json.load(f)

        self.categories: Dict[int, str] = {
            c["id"]: c["name"] for c in data["categories"]
        }
        cat_filter_lower = (
            {c.lower() for c in category_filter} if category_filter else None
        )

        images = data["images"]
        if limit:
            images = images[:limit]
        kept_ids = {img["id"] for img in images}

        self.images: List[ImageRecord] = [
            ImageRecord(
                image_id=str(img["id"]),
                file_path=self.images_dir / img["file_name"],
                width=img.get("width"),
                height=img.get("height"),
            )
            for img in images
        ]

        # Build ground truth boxes per image, restricted to images we kept
        self.gt_by_image: Dict[str, List[BoxGroundTruth]] = {
            rec.image_id: [] for rec in self.images
        }
        skipped_missing_files = 0
        for ann in data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in kept_ids:
                continue
            cat_name = self.categories.get(ann["category_id"], "unknown")
            if cat_filter_lower and cat_name.lower() not in cat_filter_lower:
                continue
            x, y, w, h = ann["bbox"]
            box = (x, y, x + w, y + h)  # COCO bbox is [x,y,w,h] -> convert to xyxy
            self.gt_by_image[str(img_id)].append(
                BoxGroundTruth(image_id=str(img_id), class_name=cat_name, box=box)
            )

        # Drop images whose file doesn't actually exist on disk (lets you
        # evaluate on a partial download without crashing)
        existing = []
        for rec in self.images:
            if rec.file_path.exists():
                existing.append(rec)
            else:
                skipped_missing_files += 1
        self.images = existing
        if skipped_missing_files:
            print(
                f"[CocoDataset] Warning: {skipped_missing_files} images referenced "
                f"in the annotation file were not found under {self.images_dir} "
                f"and were skipped."
            )

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self):
        for rec in self.images:
            yield rec, self.gt_by_image.get(rec.image_id, [])

    def all_ground_truth(self) -> List[BoxGroundTruth]:
        out: List[BoxGroundTruth] = []
        for rec in self.images:
            out.extend(self.gt_by_image.get(rec.image_id, []))
        return out

    @property
    def class_names(self) -> List[str]:
        return sorted(set(self.categories.values()))
