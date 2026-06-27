"""
api/main.py
-----------
FastAPI backend exposing the detection pipeline as REST endpoints.

Endpoints
---------
POST /detect                 – detect objects in an uploaded image
POST /fewshot/add-class      – register a new few-shot class (with images)
POST /fewshot/add-example    – add a single example image to existing class
POST /zeroshot/query         – query an image with text prompts
POST /video/detect           – process a video file
GET  /classes                – list registered few-shot classes
DELETE /classes/{name}       – remove a registered class
GET  /health                 – health check
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from PIL import Image
from pydantic import BaseModel

# Import pipeline (lazy-loaded on first request to avoid slow startup)
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from utils.pipeline import DetectionPipeline, DetectionMode
        _pipeline = DetectionPipeline(
            yolo_model_path=os.getenv("YOLO_MODEL", "yolov8m.pt"),
            clip_model_name=os.getenv("CLIP_MODEL", "ViT-B/16"),
            prototype_store_path=os.getenv(
                "PROTOTYPE_STORE", "fewshot/prototype_bank.json"
            ),
        )
    return _pipeline


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="CLIP-YOLOv12 Hybrid Detection API",
    description=(
        "Few-Shot and Zero-Shot Object Detection using YOLOv12 + OpenAI CLIP"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_upload(upload: UploadFile) -> np.ndarray:
    """Convert an uploaded file to a BGR numpy array."""
    data = upload.file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return img


def _annotated_to_b64(img: np.ndarray) -> str:
    """Encode annotated BGR image as base64 JPEG."""
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/classes")
def list_classes():
    """Return all registered few-shot classes."""
    pipeline = get_pipeline()
    return {"classes": pipeline.fewshot.registered_classes}


@app.delete("/classes/{class_name}")
def delete_class(class_name: str):
    pipeline = get_pipeline()
    removed = pipeline.fewshot.remove_class(class_name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Class '{class_name}' not found")
    return {"removed": class_name}


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    mode: str = Form("standard"),
    text_prompts: Optional[str] = Form(None),
    save_output: Optional[str] = Form(None),
):
    """
    Detect objects in an uploaded image.

    Parameters
    ----------
    file          : image file (JPEG / PNG / BMP)
    mode          : "standard" | "fewshot" | "zeroshot" | "hybrid"
    text_prompts  : comma-separated text prompts (for zeroshot / hybrid)
    save_output   : optional server-side path to save annotated image
    """
    from utils.pipeline import DetectionMode

    pipeline = get_pipeline()
    img = _read_upload(file)

    try:
        det_mode = DetectionMode(mode)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{mode}'. Choose: standard, fewshot, zeroshot, hybrid",
        )

    prompts = (
        [p.strip() for p in text_prompts.split(",") if p.strip()]
        if text_prompts
        else None
    )

    result = pipeline.run(
        image=img,
        mode=det_mode,
        text_prompts=prompts,
        save_output=save_output,
    )

    return {
        "mode": result["mode"],
        "latency_ms": result["latency_ms"],
        "num_detections": len(result["detections"]),
        "detections": result["detections"],
        "annotated_image_b64": _annotated_to_b64(result["annotated"]),
    }


@app.post("/fewshot/add-class")
async def add_fewshot_class(
    class_name: str = Form(...),
    files: List[UploadFile] = File(...),
):
    """
    Register a new few-shot class using one or more support images.

    Parameters
    ----------
    class_name : human-readable label, e.g. "wrench"
    files      : one or more support images
    """
    pipeline = get_pipeline()

    images: list[np.ndarray] = []
    for upload in files:
        images.append(_read_upload(upload))

    if not images:
        raise HTTPException(status_code=400, detail="No valid images provided")

    count = pipeline.fewshot.add_class_from_images(class_name, images)
    return {
        "class": class_name,
        "total_support_examples": count,
        "all_classes": pipeline.fewshot.registered_classes,
    }


@app.post("/fewshot/add-example")
async def add_fewshot_example(
    class_name: str = Form(...),
    file: UploadFile = File(...),
):
    """
    Add a single support image to an existing (or new) few-shot class.

    Parameters
    ----------
    class_name : target class label
    file       : support image
    """
    pipeline = get_pipeline()
    img = _read_upload(file)
    count = pipeline.fewshot.add_class_from_images(class_name, [img])
    return {
        "class": class_name,
        "total_support_examples": count,
    }


@app.post("/zeroshot/query")
async def zeroshot_query(
    file: UploadFile = File(...),
    prompts: str = Form(...),
):
    """
    Zero-shot detection: find regions matching the given text prompts.

    Parameters
    ----------
    file    : image file
    prompts : comma-separated list of text descriptions
    """
    pipeline = get_pipeline()
    img = _read_upload(file)

    from utils.pipeline import DetectionMode

    prompt_list = [p.strip() for p in prompts.split(",") if p.strip()]
    if not prompt_list:
        raise HTTPException(status_code=400, detail="At least one prompt required")

    result = pipeline.run(
        image=img,
        mode=DetectionMode.ZEROSHOT,
        text_prompts=prompt_list,
    )

    return {
        "prompts": prompt_list,
        "latency_ms": result["latency_ms"],
        "detections": result["detections"],
        "annotated_image_b64": _annotated_to_b64(result["annotated"]),
    }


@app.post("/video/detect")
async def video_detect(
    file: UploadFile = File(...),
    mode: str = Form("standard"),
    text_prompts: Optional[str] = Form(None),
    max_frames: Optional[int] = Form(None),
):
    """
    Process an uploaded video file and return path to annotated output.

    Parameters
    ----------
    file         : video file (.mp4, .avi, .mov …)
    mode         : detection mode
    text_prompts : comma-separated prompts
    max_frames   : process only the first N frames (for quick testing)
    """
    from utils.pipeline import DetectionMode

    pipeline = get_pipeline()

    try:
        det_mode = DetectionMode(mode)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")

    prompts = (
        [p.strip() for p in text_prompts.split(",") if p.strip()]
        if text_prompts
        else None
    )

    # Save upload to a temp file
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        tmp_in.write(await file.read())
        input_path = tmp_in.name

    output_path = input_path.replace(suffix, f"_annotated{suffix}")

    try:
        pipeline.run_video(
            source=input_path,
            mode=det_mode,
            text_prompts=prompts,
            output_path=output_path,
            max_frames=max_frames,
        )
    finally:
        os.unlink(input_path)

    return {
        "output_video": output_path,
        "mode": det_mode.value,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
