"""
eval/download_coco_subset.py
------------------------------
Downloads a small subset of COCO val2017 (images + ground-truth labels) so
you can run eval/run_eval.py without pulling the full 5000-image / ~1GB
val2017 set.

Run this on YOUR OWN machine (it needs internet access, which this sandbox
doesn't have).

Two methods, in order of preference:

1. FiftyOne (recommended) — handles partial/streamed downloads of COCO
   for you and exports a clean COCO-format annotation file.
       pip install fiftyone
       python eval/download_coco_subset.py --n 200

2. Manual fallback — downloads the full official annotations zip (needed
   regardless, it's not split by image count) plus only the specific
   image files referenced by the first N images in the annotation file.
   Slower to set up but has no extra dependency beyond `requests`.
       python eval/download_coco_subset.py --n 200 --method manual

Output layout (either method):
    datasets/coco_subset/
      images/                       *.jpg
      annotations/instances_val2017_subset.json
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

COCO_ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_BASE_URL = "http://images.cocodataset.org/val2017/"


def download_via_fiftyone(n: int, out_dir: Path) -> None:
    import fiftyone as fo
    import fiftyone.zoo as foz

    print(f"Downloading {n} COCO val2017 samples via FiftyOne ...")
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        max_samples=n,
        shuffle=True,
        seed=42,
    )
    export_dir = out_dir
    export_dir.mkdir(parents=True, exist_ok=True)
    dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.COCODetectionDataset,
        label_field="ground_truth",
    )
    # FiftyOne's COCO exporter writes data/ + labels.json; normalize to our
    # expected images/ + annotations/instances_val2017_subset.json layout
    (export_dir / "annotations").mkdir(exist_ok=True)
    if (export_dir / "labels.json").exists():
        (export_dir / "labels.json").rename(
            export_dir / "annotations" / "instances_val2017_subset.json"
        )
    if (export_dir / "data").exists() and not (export_dir / "images").exists():
        (export_dir / "data").rename(export_dir / "images")
    print(f"Done. Images -> {export_dir/'images'}, "
          f"annotations -> {export_dir/'annotations'/'instances_val2017_subset.json'}")


def download_via_manual(n: int, out_dir: Path) -> None:
    import requests

    out_dir.mkdir(parents=True, exist_ok=True)
    ann_zip_path = out_dir / "annotations_trainval2017.zip"

    if not ann_zip_path.exists():
        print(f"Downloading annotations zip from {COCO_ANN_ZIP_URL} (~240MB) ...")
        with requests.get(COCO_ANN_ZIP_URL, stream=True) as r:
            r.raise_for_status()
            with open(ann_zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

    print("Extracting instances_val2017.json ...")
    with zipfile.ZipFile(ann_zip_path) as zf:
        zf.extract("annotations/instances_val2017.json", out_dir)
    full_ann_path = out_dir / "annotations" / "instances_val2017.json"

    with open(full_ann_path) as f:
        data = json.load(f)

    subset_images = data["images"][:n]
    keep_ids = {img["id"] for img in subset_images}
    subset_anns = [a for a in data["annotations"] if a["image_id"] in keep_ids]

    subset = {
        "images": subset_images,
        "annotations": subset_anns,
        "categories": data["categories"],
    }
    subset_ann_path = out_dir / "annotations" / "instances_val2017_subset.json"
    with open(subset_ann_path, "w") as f:
        json.dump(subset, f)

    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    print(f"Downloading {len(subset_images)} images ...")
    for i, img in enumerate(subset_images):
        dest = img_dir / img["file_name"]
        if dest.exists():
            continue
        url = COCO_IMG_BASE_URL + img["file_name"]
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(subset_images)} images downloaded")

    print(f"Done. Images -> {img_dir}, annotations -> {subset_ann_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=200, help="Number of images to download")
    p.add_argument("--method", choices=["fiftyone", "manual"], default="fiftyone")
    p.add_argument("--out-dir", default="datasets/coco_subset")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.method == "fiftyone":
        try:
            download_via_fiftyone(args.n, out_dir)
        except ImportError:
            print("fiftyone not installed. Run: pip install fiftyone\n"
                  "Or re-run with --method manual to use plain HTTP downloads instead.")
    else:
        download_via_manual(args.n, out_dir)


if __name__ == "__main__":
    main()
