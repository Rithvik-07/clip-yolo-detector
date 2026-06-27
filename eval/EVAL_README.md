# Real Accuracy Evaluation (`eval/`)

Your existing dashboard (`utils/benchmark.py`) reports an **"accuracy proxy"** —
the % of detections with YOLO confidence ≥ 0.5. That's a measure of the
model's *self-reported confidence*, not whether its detections are actually
**correct**. A model can be very confident and very wrong.

This `eval/` module computes **real accuracy** by comparing predictions
against labeled ground-truth boxes:

| Metric | What it means |
|---|---|
| **Precision** | Of all boxes the model drew, what % were actually correct? |
| **Recall** | Of all real objects in the images, what % did the model find? |
| **F1** | Harmonic mean of precision & recall — one number balancing both |
| **AP@0.5 / mAP@0.5** | Standard detection benchmark metric (same family as used to report COCO/PASCAL VOC leaderboard scores) — area under the precision-recall curve per class, averaged across classes |

A detection only counts as correct ("true positive") if its box overlaps a
real ground-truth box of the same class by **IoU ≥ 0.5** (configurable) —
just being roughly in the right place isn't enough.

## ⚠️ Environment note

This was developed and unit-tested in a sandbox **with no GPU, no internet,
and none of your ML dependencies installed**. The matching/scoring logic
(`eval/metrics.py`) is fully verified with synthetic test data
(`eval/test_metrics.py` — all 7 tests pass), and the dataset loader is
verified too (`eval/coco_dataset.py`). But actually running your real
YOLO+CLIP pipeline requires **you** to run this on a machine where
`pip install -r requirements.txt` succeeds (local GPU/CPU box, Colab, etc.).

## Step 1 — Get a labeled benchmark dataset

You don't have one yet, so grab a COCO val2017 subset (recommended: 200–500
images is plenty for a meaningful accuracy estimate and won't take forever
on CPU):

```bash
pip install fiftyone
python eval/download_coco_subset.py --n 200
# -> datasets/coco_subset/images/
# -> datasets/coco_subset/annotations/instances_val2017_subset.json
```

(If `fiftyone` gives you trouble, `--method manual` does plain HTTP
downloads via `requests` instead — see the script's docstring.)

## Step 2 — Install your project's real dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Step 3 — Run the evaluation

```bash
# Standard mode (YOLO only) — fastest, good baseline
python -m eval.run_eval \
    --images-dir datasets/coco_subset/images \
    --ann-file   datasets/coco_subset/annotations/instances_val2017_subset.json \
    --mode standard \
    --output-dir outputs/eval_standard

# Hybrid mode (YOLO + CLIP) — what your dashboard screenshot was showing
python -m eval.run_eval \
    --images-dir datasets/coco_subset/images \
    --ann-file   datasets/coco_subset/annotations/instances_val2017_subset.json \
    --mode hybrid \
    --output-dir outputs/eval_hybrid
```

This prints a per-class precision/recall/AP table to the console and saves:
- `outputs/eval_*/accuracy_report.json` — full numeric results
- `outputs/eval_*/accuracy_dashboard.png` — visual report (mAP, per-class AP,
  TP/FP/FN breakdown, precision-vs-recall scatter)

## Step 4 — Compare modes

Run `standard` vs `hybrid` (vs `zeroshot`/`fewshot` if relevant to your use
case) on the *same* image subset and compare `mAP@0.5` and latency between
the JSON reports. That tells you whether adding CLIP into the pipeline is
actually buying you accuracy, or just adding the ~13s/image latency you saw
in your original dashboard for little/no gain.

## Running it with Docker

The project's existing `Dockerfile`/`docker-compose.yml` already install
torch + ultralytics + CLIP for you, so Docker is actually the easiest way
to run the eval — you skip the "set up a Python env with the right deps"
step entirely.

**1. Get the dataset onto the host first** (this happens outside the
container — it's a one-time download, no need for torch/ultralytics just
to fetch images):

```bash
pip install fiftyone
python eval/download_coco_subset.py --n 200
# -> ./datasets/coco_subset/images/
# -> ./datasets/coco_subset/annotations/instances_val2017_subset.json
```

`./datasets` is volume-mounted into the container, so anything downloaded
here on the host is automatically visible inside it.

**2. Build the image:**

```bash
docker compose build
```

**3. Run the evaluation** (a new one-off `eval` service was added to
`docker-compose.yml` — it doesn't stay running like `api`/`ui` do):

```bash
docker compose run --rm eval
```

That runs `hybrid` mode on `./datasets/coco_subset` by default (see the
`command:` block under the `eval` service in `docker-compose.yml`). To
override the mode, dataset path, or any other flag, pass your own command:

```bash
docker compose run --rm eval python -m eval.run_eval \
    --images-dir /app/datasets/coco_subset/images \
    --ann-file   /app/datasets/coco_subset/annotations/instances_val2017_subset.json \
    --mode standard \
    --output-dir /app/outputs/eval_standard
```

(Paths are `/app/...` inside the container — that's where `docker-compose.yml`
mounts your `./datasets` and `./outputs` folders.)

**4. Check results on the host** — since `./outputs` is volume-mounted, the
report lands right back on your machine, no `docker cp` needed:

```bash
cat outputs/eval_hybrid/accuracy_report.json
open outputs/eval_hybrid/accuracy_dashboard.png   # or just open the file
```

**Running on CPU vs GPU:** the Dockerfile installs CPU-only torch by
default, so this works out of the box but will be slow over 200+ images.
If you have an NVIDIA GPU + the `nvidia-container-toolkit` installed,
uncomment the `deploy:` GPU block under the `eval` service in
`docker-compose.yml`, and change the Dockerfile's torch install line to
the CUDA wheel index instead of the CPU one.

**Note:** the existing `api` and `ui` services (`docker compose up --build`)
still work exactly as before — `eval` is purely additive.

## Files in this module

- `metrics.py` — IoU, greedy TP/FP/FN matching, AP/mAP (no ML deps, pure numpy)
- `test_metrics.py` — synthetic correctness tests for the above (run: `python -m eval.test_metrics`)
- `coco_dataset.py` — COCO-format annotation/image loader
- `run_eval.py` — CLI that ties your pipeline + dataset + metrics together
- `visualize_report.py` — renders the accuracy dashboard PNG
- `download_coco_subset.py` — grabs a COCO val2017 subset for testing
