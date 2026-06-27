# CLIP-YOLOv12 Hybrid Few-Shot & Zero-Shot Object Detection

A production-ready multimodal detection system combining **YOLOv12** (via Ultralytics) with **OpenAI CLIP** for standard, few-shot, zero-shot, and hybrid detection modes.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Standard Detection** | YOLO-only object detection |
| **Few-Shot Detection** | Register new classes with 3–10 images, no retraining |
| **Zero-Shot Detection** | Find objects using plain-text descriptions |
| **Hybrid Detection** | Combine YOLO + CLIP scores for best accuracy |
| **Natural Language Queries** | Parse complex queries like *"person holding bottle"* |
| **Video / Webcam** | Real-time processing with annotated output |
| **REST API** | FastAPI backend with OpenAPI docs |
| **Web UI** | Gradio interface for interactive use |

---

## 🗂 Project Structure

```
clip_yolo_detector/
├── models/
│   ├── yolo/
│   │   └── detector.py          # YOLODetector wrapper
│   └── clip/
│       └── embedder.py          # CLIPEmbedder (image + text)
├── fewshot/
│   ├── prototype_store.py       # Persistent prototype memory bank
│   └── detector.py              # FewShotDetector
├── zeroshot/
│   └── matcher.py               # ZeroShotMatcher
├── parser/
│   └── composition_parser.py    # NLP query parser
├── api/
│   └── main.py                  # FastAPI application
├── ui/
│   └── gradio_app.py            # Gradio web interface
├── utils/
│   ├── visualizer.py            # OpenCV drawing helpers
│   └── pipeline.py              # DetectionPipeline orchestrator
├── datasets/                    # Place training/support data here
├── outputs/                     # Annotated results saved here
├── infer.py                     # CLI inference script
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone <repo-url>
cd clip_yolo_detector

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm

# Create output directories
mkdir -p outputs fewshot datasets
```

### 2. Run the FastAPI backend

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
# → OpenAPI docs at http://localhost:8000/docs
```

### 3. Run the Gradio UI

```bash
python ui/gradio_app.py
# → Web UI at http://localhost:7860
```

### 4. Docker (recommended for production)

```bash
docker compose up --build
# FastAPI → localhost:8000
# Gradio  → localhost:7860
```

---

## 🖥 CLI Usage

### Standard detection

```bash
python infer.py --image path/to/image.jpg --mode standard
```

### Zero-shot detection

```bash
python infer.py --image img.jpg --mode zeroshot --prompts "red car,person with backpack"
```

### Few-shot: register a class

```bash
python infer.py --register --class-name wrench \
    --support datasets/wrench1.jpg datasets/wrench2.jpg datasets/wrench3.jpg
```

### Few-shot: run detection using registered prototypes

```bash
python infer.py --image img.jpg --mode fewshot
```

### Hybrid mode

```bash
python infer.py --image img.jpg --mode hybrid \
    --prompts "person wearing helmet,forklift"
```

### Video inference

```bash
python infer.py --video input.mp4 --mode zeroshot \
    --prompts "person,car" --output outputs/result.mp4
```

### Webcam

```bash
python infer.py --webcam 0 --mode hybrid --prompts "person"
```

---

## 🌐 REST API Reference

Base URL: `http://localhost:8000`

### POST `/detect`

Detect objects in an uploaded image.

**Form fields:**

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | image | ✅ | JPEG / PNG / BMP |
| `mode` | string | — | `standard` \| `fewshot` \| `zeroshot` \| `hybrid` |
| `text_prompts` | string | — | Comma-separated prompts |
| `save_output` | string | — | Server-side output path |

**Response:**
```json
{
  "mode": "zeroshot",
  "latency_ms": 42.7,
  "num_detections": 3,
  "detections": [
    {
      "box": [112.4, 88.1, 340.9, 512.0],
      "confidence": 0.91,
      "class_id": 0,
      "class_name": "person",
      "clip_label": "person holding bottle",
      "clip_similarity": 0.87
    }
  ],
  "annotated_image_b64": "<base64 JPEG>"
}
```

### POST `/fewshot/add-class`

Register a new class from support images.

```bash
curl -X POST http://localhost:8000/fewshot/add-class \
  -F "class_name=wrench" \
  -F "files=@wrench1.jpg" \
  -F "files=@wrench2.jpg"
```

### POST `/fewshot/add-example`

Add one more support image to an existing class.

### POST `/zeroshot/query`

Run zero-shot detection with text prompts.

```bash
curl -X POST http://localhost:8000/zeroshot/query \
  -F "file=@scene.jpg" \
  -F "prompts=red car,person with helmet"
```

### POST `/video/detect`

Process an uploaded video file.

### GET `/classes`

List all registered few-shot classes.

### DELETE `/classes/{class_name}`

Remove a registered class.

---

## ⚙️ Configuration

Environment variables (can be set in `docker-compose.yml` or `.env`):

| Variable | Default | Description |
|---|---|---|
| `YOLO_MODEL` | `yolov8n.pt` | YOLO weight file or name |
| `CLIP_MODEL` | `ViT-B/32` | CLIP variant |
| `PROTOTYPE_STORE` | `fewshot/prototype_bank.json` | Path to persist few-shot memory |

### YOLO model options

| Model | Size | Speed | Accuracy |
|---|---|---|---|
| `yolov8n.pt` | 6 MB | ⚡⚡⚡ | ★★☆ |
| `yolov8s.pt` | 22 MB | ⚡⚡ | ★★★ |
| `yolov8m.pt` | 52 MB | ⚡ | ★★★★ |
| `yolov8x.pt` | 78 MB | ⚡⚡⚡ | ★★★★☆ |
| `yolo12n.pt` | — | ⚡⚡⚡ | ★★★ |

### CLIP model options

| Model | Embedding dim | Quality |
|---|---|---|
| `ViT-B/32` | 512 | Fast, good |
| `ViT-B/16` | 512 | Slower, better |
| `ViT-L/14` | 768 | Best quality |

---

## 🔍 Detection Modes Explained

### Standard
YOLO detects objects and assigns its built-in COCO class labels.

### Few-Shot
YOLO detects objects → crops are embedded by CLIP → cosine similarity is computed against stored class *prototypes* (mean of support embeddings).  No retraining required — add a new class in seconds.

### Zero-Shot
YOLO detects regions → CLIP text encoder converts your prompts → cosine similarity selects the best matching region.  Works for arbitrary descriptions never seen during training.

### Hybrid
Both few-shot and zero-shot are run; a weighted score `0.4 × YOLO_conf + 0.6 × CLIP_sim` ranks detections.

---

## 📊 Architecture

```
Image / Video / Webcam
        │
        ▼
   ┌─────────┐
   │  YOLO   │  ── bounding boxes + crops
   └─────────┘
        │
   ┌────┴───────────────────────────────┐
   │           CLIP Embedder            │
   │  image crops → image embeddings    │
   │  text prompts → text embeddings    │
   └────┬──────────────────────┬────────┘
        │                      │
  ┌─────▼──────┐       ┌──────▼──────┐
  │ FewShot    │       │ ZeroShot    │
  │ Prototype  │       │ Text Match  │
  │ Matching   │       │             │
  └─────┬──────┘       └──────┬──────┘
        │                     │
        └──────────┬──────────┘
                   │
            ┌──────▼──────┐
            │   Hybrid    │
            │   Scoring   │
            └──────┬──────┘
                   │
            ┌──────▼──────┐
            │ Visualizer  │
            └─────────────┘
```

---

## 🛠 Development

### Run tests
```bash
pytest tests/ -v
```

### Lint
```bash
ruff check .
```

---

## 📝 License

MIT License. See `LICENSE` for details.
