import json

INPUT_JSON = "datasets/coco_subset/annotations/instances_val2017_subset.json"
OUTPUT_JSON = "datasets/coco_subset/annotations/instances_val2017_subset_10classes.json"

KEEP_CLASSES = [
    "person",
    "sheep",
    "car",
    "umbrella",
    "giraffe",
    "zebra",
    "dog",
    "cat",
    "elephant",
    "sports ball"
]

with open(INPUT_JSON, "r") as f:
    coco = json.load(f)

categories = [c for c in coco["categories"] if c["name"] in KEEP_CLASSES]
keep_ids = {c["id"] for c in categories}

annotations = [a for a in coco["annotations"] if a["category_id"] in keep_ids]

image_ids = {a["image_id"] for a in annotations}
images = [img for img in coco["images"] if img["id"] in image_ids]

filtered = {
    "info": coco.get("info", {}),
    "licenses": coco.get("licenses", []),
    "images": images,
    "annotations": annotations,
    "categories": categories,
}

with open(OUTPUT_JSON, "w") as f:
    json.dump(filtered, f)

print("Done!")
print("Images:", len(images))
print("Annotations:", len(annotations))
print("Classes:", len(categories))