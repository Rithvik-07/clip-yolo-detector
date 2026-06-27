"""
ui/gradio_app.py
----------------
Gradio web interface with EN/JP language toggle.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from loguru import logger
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.pipeline import DetectionPipeline, DetectionMode
from utils.benchmark import BenchmarkTracker, FigureGenerator

# Global tracker – accumulates data across all runs in this session
_tracker = BenchmarkTracker()

_pipeline: DetectionPipeline | None = None


def get_pipeline() -> DetectionPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Initialising pipeline …")
        _pipeline = DetectionPipeline(
            yolo_model_path=os.getenv("YOLO_MODEL", "yolov8m.pt"),
            clip_model_name=os.getenv("CLIP_MODEL", "ViT-B/16"),
            prototype_store_path=os.getenv(
                "PROTOTYPE_STORE", "fewshot/prototype_bank.json"
            ),
        )
    return _pipeline


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def detect_image(pil_image, mode, text_prompts):
    if pil_image is None:
        return None, "⚠️ Please upload an image. / 画像をアップロードしてください。"
    pipeline = get_pipeline()
    img = _pil_to_bgr(pil_image)
    prompts = (
        [p.strip() for p in text_prompts.split(",") if p.strip()]
        if text_prompts else None
    )
    try:
        result = pipeline.run(image=img, mode=DetectionMode(mode), text_prompts=prompts)
    except Exception as exc:
        logger.exception(exc)
        return pil_image, f"❌ Error: {exc}"
    # ── record for findings ──────────────────────────────────────────
    _tracker.record(result)
    annotated_pil = _bgr_to_pil(result["annotated"])
    dets = result["detections"]
    lines = [
        f"**Mode:** `{result['mode']}` | "
        f"**Latency:** `{result['latency_ms']:.1f} ms` | "
        f"**Objects:** `{len(dets)}`\n"
    ]
    for i, d in enumerate(dets, 1):
        clip_info = ""
        if d.get("clip_label"):
            clip_info = f" → CLIP: **{d['clip_label']}** ({d['clip_similarity']:.2f})"
        lines.append(f"{i}. **{d['class_name']}** conf={d['confidence']:.2f}{clip_info}")
    return annotated_pil, "\n".join(lines)


def add_fewshot_class(class_name, support_images):
    if not class_name.strip():
        return "⚠️ Please enter a class name. / クラス名を入力してください。"
    if not support_images:
        return "⚠️ Please upload support images. / サポート画像をアップロードしてください。"
    pipeline = get_pipeline()
    bgr_images = [_pil_to_bgr(img) for img in support_images]
    count = pipeline.fewshot.add_class_from_images(class_name.strip(), bgr_images)
    classes = pipeline.fewshot.registered_classes
    return f"✅ Registered '{class_name}' with {count} images.\nClasses: `{', '.join(classes)}`"


# ──────────────────────────────────────────────────────────────────────────────
# Findings tab callbacks
# ──────────────────────────────────────────────────────────────────────────────

def _make_placeholder_img(message: str) -> Image.Image:
    """Return a simple grey placeholder PIL image with a text message."""
    import PIL.ImageDraw, PIL.ImageFont
    img = Image.new("RGB", (500, 120), color="#F1F3F5")
    draw = PIL.ImageDraw.Draw(img)
    draw.text((20, 45), message, fill="#888888")
    return img


_NO_DATA_MSG = "Run some detections first, then click Refresh."


def list_classes():
    pipeline = get_pipeline()
    classes = pipeline.fewshot.registered_classes
    if not classes:
        return "No classes registered yet. / まだクラスが登録されていません。"
    return "Registered: " + ", ".join(f"`{c}`" for c in classes)


_NUM_FIGS = 18   # must match len(FigureGenerator.all_figures())


def findings_refresh():
    """Generate all 18 figures + summary markdown from session data."""
    fgen = FigureGenerator(_tracker)
    figs = fgen.all_figures()          # ordered dict, 18 entries

    outputs = [img for img in figs.values()]   # all are PIL Images (never None)

    s = _tracker.summary()
    if not s:
        summary_md = "_No data yet. Run some detections then click **🔄 Refresh**._"
    else:
        lines = [
            "### 📊 Session Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total runs | **{s['total_runs']}** |",
            f"| Total detections | **{s['total_detections']}** |",
            f"| Avg detections / run | {s['avg_detections_per_run']} |",
            f"| Accuracy proxy (conf ≥ 0.5) | **{s['accuracy_proxy_pct']}%** |",
            f"| Avg latency | {s['avg_latency_ms']} ms |",
            f"| Min / Max latency | {s['min_latency_ms']} / {s['max_latency_ms']} ms |",
        ]
        if s["avg_yolo_confidence"]:
            lines.append(f"| Avg YOLO confidence | {s['avg_yolo_confidence']} |")
        if s["avg_clip_similarity"]:
            lines.append(f"| Avg CLIP similarity | {s['avg_clip_similarity']} |")
        lines += [
            "", "**Mode breakdown:**",
            "| Mode | Runs | Avg Latency | Total Detections |",
            "|------|------|-------------|------------------|",
        ]
        for mode, ms in s["mode_breakdown"].items():
            lines.append(
                f"| `{mode}` | {ms['runs']} | {ms['avg_latency_ms']} ms | {ms['total_detections']} |"
            )
        lines += ["", "**Top detected classes:**"]
        for cls, cnt in s["top_classes"]:
            lines.append(f"- `{cls}`: {cnt} detection(s)")
        summary_md = "\n".join(lines)

    return outputs + [summary_md]


def findings_reset():
    _tracker.reset()
    placeholder = _make_placeholder_img(_NO_DATA_MSG)
    placeholders = [placeholder] * _NUM_FIGS
    return placeholders + ["_Session data cleared. Run some detections then click **🔄 Refresh**._"]


def list_classes():
    pipeline = get_pipeline()
    classes = pipeline.fewshot.registered_classes
    if not classes:
        return "No classes registered yet. / まだクラスが登録されていません。"
    return "Registered: " + ", ".join(f"`{c}`" for c in classes)


def detect_video(video_path, mode, text_prompts, max_frames):
    if not video_path:
        return None, "⚠️ Please upload a video. / 動画をアップロードしてください。"
    pipeline = get_pipeline()
    prompts = (
        [p.strip() for p in text_prompts.split(",") if p.strip()]
        if text_prompts else None
    )
    suffix = Path(video_path).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_out{suffix}", dir="outputs") as tmp:
        output_path = tmp.name
    try:
        pipeline.run_video(
            source=video_path,
            mode=DetectionMode(mode),
            text_prompts=prompts,
            output_path=output_path,
            max_frames=max_frames or None,
        )
    except Exception as exc:
        logger.exception(exc)
        return None, f"❌ Error: {exc}"
    return output_path, f"✅ Done → `{output_path}`"


def zeroshot_rank(pil_image, query):
    if pil_image is None:
        return None, "⚠️ Please upload an image. / 画像をアップロードしてください。"
    if not query.strip():
        return pil_image, "⚠️ Please enter a query. / クエリを入力してください。"
    pipeline = get_pipeline()
    img = _pil_to_bgr(pil_image)
    detections = pipeline.yolo.detect(img, extract_crops=True)
    ranked = pipeline.zeroshot.rank_regions(detections, query)
    from utils.visualizer import draw_detections
    for r in ranked[:3]:
        d = detections[r["detection_index"]]
        d.clip_label = query
        d.clip_similarity = r["similarity"]
    top_dets = [detections[r["detection_index"]] for r in ranked[:3]] if ranked else detections[:1]
    annotated = draw_detections(img, top_dets)
    annotated_pil = _bgr_to_pil(annotated)

    # ── record for findings (build a synthetic result dict) ──────────
    _tracker.record({
        "mode": "zeroshot",
        "latency_ms": 0.0,
        "detections": [
            {
                "class_name": r["class_name"],
                "confidence": r["similarity"],
                "clip_label": query,
                "clip_similarity": r["similarity"],
            }
            for r in ranked
        ],
    })

    lines = [f"**Query:** `{query}`\n", "**Top matches:**"]
    for i, r in enumerate(ranked[:5], 1):
        lines.append(
            f"{i}. {r['class_name']} — similarity: **{r['similarity']:.3f}**"
        )
    return annotated_pil, "\n".join(lines)


_MODE_CHOICES = ["standard", "fewshot", "zeroshot", "hybrid"]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="CLIP-YOLOv12 Hybrid Detection") as demo:

        # ── Global styles + language toggle + glass drawer ─────────────
        gr.HTML("""
        <style>
            /* ── Hide Gradio footer ───────────────────────────── */
            footer, .footer, .built-with,
            #footer, .api-docs,
            a[href*='gradio.app'],
            .settings-button { display: none !important; }

            /* ── Language Toggle (top-right fixed) ───────────── */
            .lang-toggle-wrap {
                position: fixed;
                top: 18px;
                right: 24px;
                z-index: 10000;
                display: flex;
                align-items: center;
                gap: 10px;
                background: rgba(255,255,255,0.12);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 50px;
                padding: 6px 14px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.15);
            }
            .lang-label {
                font-size: 13px;
                font-weight: 700;
                color: #1e293b;
                letter-spacing: 0.5px;
                cursor: pointer;
                user-select: none;
                transition: color 0.2s;
                min-width: 24px;
                text-align: center;
            }
            /* Slide toggle track */
            .lang-track {
                position: relative;
                width: 48px;
                height: 26px;
                background: #2563eb;
                border-radius: 50px;
                cursor: pointer;
                transition: background 0.3s;
                border: 1px solid rgba(255,255,255,0.3);
                box-shadow: inset 0 2px 4px rgba(0,0,0,0.2);
            }
            /* Slide thumb */
            .lang-track::after {
                content: '';
                position: absolute;
                top: 3px;
                left: 3px;
                width: 18px;
                height: 18px;
                background: white;
                border-radius: 50%;
                transition: transform 0.3s cubic-bezier(.4,0,.2,1);
                box-shadow: 0 2px 6px rgba(0,0,0,0.25);
            }

            /* Hidden checkbox controls state */
            #lang-toggle { display: none; }

            /* When checked = Japanese */
            #lang-toggle:checked ~ .lang-toggle-wrap .lang-track {
                background: #dc2626;
            }
            #lang-toggle:checked ~ .lang-toggle-wrap .lang-track::after {
                transform: translateX(22px);
            }

            /* Show/hide language content */
            .lang-en { display: block; }
            .lang-jp { display: none; }
            #lang-toggle:checked ~ * .lang-en,
            #lang-toggle:checked ~ .lang-en { display: none !important; }
            #lang-toggle:checked ~ * .lang-jp,
            #lang-toggle:checked ~ .lang-jp { display: block !important; }

            /* ── Glass Drawer ─────────────────────────────────── */
            #drawer-toggle { display: none; }

            .drawer-label {
                position: fixed;
                bottom: 32px;
                right: 32px;
                z-index: 9997;
                background: rgba(255,255,255,0.15);
                color: white;
                border-radius: 50px;
                padding: 14px 26px;
                font-size: 15px;
                font-weight: 600;
                cursor: pointer;
                box-shadow: 0 8px 32px rgba(0,0,0,0.25),
                            inset 0 1px 0 rgba(255,255,255,0.3);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                border: 1px solid rgba(255,255,255,0.25);
                display: inline-flex;
                align-items: center;
                gap: 8px;
                transition: all 0.25s ease;
                user-select: none;
                text-shadow: 0 1px 3px rgba(0,0,0,0.3);
                letter-spacing: 0.3px;
            }
            .drawer-label:hover {
                background: rgba(255,255,255,0.25);
                transform: translateY(-2px) scale(1.03);
            }

            .drawer-overlay {
                display: none;
                position: fixed;
                top: 0; left: 0;
                width: 100vw; height: 100vh;
                background: rgba(0,0,0,0.45);
                backdrop-filter: blur(3px);
                -webkit-backdrop-filter: blur(3px);
                z-index: 9998;
            }

            .drawer-panel {
                position: fixed;
                top: 0;
                right: -520px;
                width: 460px;
                height: 100vh;
                background: rgba(15,20,40,0.82);
                backdrop-filter: blur(24px) saturate(180%);
                -webkit-backdrop-filter: blur(24px) saturate(180%);
                box-shadow: -8px 0 40px rgba(0,0,0,0.4),
                            inset 1px 0 0 rgba(255,255,255,0.1);
                z-index: 9999;
                transition: right 0.38s cubic-bezier(.4,0,.2,1);
                overflow-y: auto;
                padding: 36px 30px 48px 30px;
                box-sizing: border-box;
                border-left: 1px solid rgba(255,255,255,0.12);
            }
            .drawer-panel::-webkit-scrollbar { width: 4px; }
            .drawer-panel::-webkit-scrollbar-thumb {
                background: rgba(255,255,255,0.2);
                border-radius: 4px;
            }

            #drawer-toggle:checked ~ .drawer-overlay { display: block; }
            #drawer-toggle:checked ~ .drawer-panel { right: 0; }

            .drawer-close-label {
                position: absolute;
                top: 16px; right: 20px;
                width: 32px; height: 32px;
                line-height: 32px;
                text-align: center;
                font-size: 18px;
                cursor: pointer;
                color: rgba(255,255,255,0.5);
                background: rgba(255,255,255,0.08);
                border: 1px solid rgba(255,255,255,0.12);
                border-radius: 50%;
                display: block;
                transition: color 0.2s, background 0.2s, transform 0.2s;
            }
            .drawer-close-label:hover {
                color: white;
                background: rgba(255,255,255,0.18);
                transform: rotate(90deg);
            }

            .drawer-panel h2 {
                font-size: 20px; font-weight: 700;
                margin: 0 0 18px 0; color: #fff;
                border-bottom: 1px solid rgba(255,255,255,0.15);
                padding-bottom: 12px;
            }
            .drawer-panel h3 {
                font-size: 13px; font-weight: 600;
                margin: 20px 0 8px 0;
                color: rgba(150,200,255,0.95);
                text-transform: uppercase;
                letter-spacing: 0.8px;
            }
            .drawer-panel p, .drawer-panel li {
                font-size: 13.5px;
                color: rgba(220,230,245,0.88);
                line-height: 1.75; margin: 4px 0;
            }
            .drawer-panel ol, .drawer-panel ul {
                padding-left: 18px; margin: 6px 0 10px 0;
            }
            .drawer-panel code {
                background: rgba(255,255,255,0.1);
                border: 1px solid rgba(255,255,255,0.15);
                border-radius: 4px; padding: 1px 7px;
                font-size: 12px; color: rgba(150,220,255,0.95);
                font-family: monospace;
            }
            .drawer-panel hr {
                border: none;
                border-top: 1px solid rgba(255,255,255,0.1);
                margin: 16px 0;
            }
            .drawer-section {
                background: rgba(255,255,255,0.04);
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 10px;
                padding: 14px 16px; margin: 8px 0;
            }
            .tip-box {
                background: rgba(99,179,255,0.08);
                border-left: 3px solid rgba(99,179,255,0.6);
                border-radius: 0 8px 8px 0;
                padding: 14px 16px; margin-top: 18px;
            }
            .tip-box p {
                margin: 5px 0; font-size: 13px;
                color: rgba(180,220,255,0.9);
            }
        </style>

        <!-- Language toggle checkbox -->
        <input type="checkbox" id="lang-toggle">

        <!-- Fixed language toggle widget -->
        <label for="lang-toggle" style="position:fixed;top:18px;right:24px;z-index:10000;
            display:flex;align-items:center;gap:10px;
            background:rgba(255,255,255,0.12);
            backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
            border:1px solid rgba(255,255,255,0.2);border-radius:50px;
            padding:6px 14px;
            box-shadow:0 4px 20px rgba(0,0,0,0.15);
            cursor:pointer;user-select:none;text-decoration:none;">
            <span style="font-size:13px;font-weight:700;color:#1e293b;letter-spacing:0.5px;">EN</span>
            <span style="position:relative;width:48px;height:26px;
                background:#2563eb;border-radius:50px;
                border:1px solid rgba(255,255,255,0.3);
                box-shadow:inset 0 2px 4px rgba(0,0,0,0.2);
                display:inline-block;transition:background 0.3s;">
                <span id="lang-thumb" style="position:absolute;top:3px;left:3px;
                    width:18px;height:18px;background:white;border-radius:50%;
                    box-shadow:0 2px 6px rgba(0,0,0,0.25);
                    transition:transform 0.3s cubic-bezier(.4,0,.2,1);
                    display:block;"></span>
            </span>
            <span style="font-size:13px;font-weight:700;color:#1e293b;letter-spacing:0.5px;">JP</span>
        </label>

        <!-- JS to animate toggle (safe minimal JS) -->
        <script>
        (function() {
            function syncToggle() {
                var cb = document.getElementById('lang-toggle');
                var thumb = document.getElementById('lang-thumb');
                var track = thumb ? thumb.parentElement : null;
                if (!cb || !thumb || !track) return;
                if (cb.checked) {
                    thumb.style.transform = 'translateX(22px)';
                    track.style.background = '#dc2626';
                } else {
                    thumb.style.transform = 'translateX(0px)';
                    track.style.background = '#2563eb';
                }
            }
            document.addEventListener('change', function(e) {
                if (e.target && e.target.id === 'lang-toggle') syncToggle();
            });
            document.addEventListener('DOMContentLoaded', syncToggle);
            setTimeout(syncToggle, 500);
        })();
        </script>

        <!-- Drawer toggle checkbox -->
        <input type="checkbox" id="drawer-toggle">
        <label class="drawer-overlay" for="drawer-toggle"></label>

        <!-- Glass drawer -->
        <div class="drawer-panel">
            <label class="drawer-close-label" for="drawer-toggle">✕</label>

            <!-- ENGLISH content -->
            <div class="lang-en">
                <h2>📖 How To Use</h2>

                <h3>🖼 Image Detection</h3>
                <div class="drawer-section">
                    <ol>
                        <li>Upload any photo (JPG or PNG)</li>
                        <li>Choose a <strong>Detection Mode</strong>:
                            <ul>
                                <li><code>Standard</code> — YOLO only, fastest</li>
                                <li><code>Few-Shot</code> — your custom objects</li>
                                <li><code>Zero-Shot</code> — find by text description</li>
                                <li><code>Hybrid</code> — all methods combined</li>
                            </ul>
                        </li>
                        <li>For Zero-Shot/Hybrid add prompts e.g. <code>red car, helmet</code></li>
                        <li>Click <strong>🚀 Detect</strong></li>
                        <li>Annotated result appears on the right</li>
                    </ol>
                </div>

                <h3>🎓 Few-Shot Setup</h3>
                <div class="drawer-section">
                    <ol>
                        <li>Type a class name e.g. <code>wrench</code></li>
                        <li>Upload 3–10 example photos</li>
                        <li>Click <strong>➕ Register Class</strong></li>
                        <li>Confirm with <strong>📋 List Classes</strong></li>
                        <li>Use <code>Few-Shot</code> mode in Image Detection</li>
                    </ol>
                </div>

                <h3>🎥 Video Detection</h3>
                <div class="drawer-section">
                    <ol>
                        <li>Upload a video (MP4, AVI, MOV)</li>
                        <li>Choose mode and add prompts if needed</li>
                        <li>Set <strong>Max Frames</strong> to <code>30</code> for quick test</li>
                        <li>Click <strong>▶ Process Video</strong></li>
                        <li>Download the annotated output</li>
                    </ol>
                </div>

                <h3>🔎 Zero-Shot Query</h3>
                <div class="drawer-section">
                    <ol>
                        <li>Upload an image</li>
                        <li>Type your query e.g. <code>person holding bottle</code></li>
                        <li>Click <strong>🔍 Find</strong></li>
                        <li>Top regions ranked by similarity score</li>
                    </ol>
                </div>

                <div class="tip-box">
                    <p>💡 <strong>Tips</strong></p>
                    <p>• Start with <code>Standard</code> to verify detection works</p>
                    <p>• Use <code>Zero-Shot</code> for quick searches without setup</p>
                    <p>• Use <code>Few-Shot</code> for rare or custom objects</p>
                    <p>• Short prompts work best — <code>red car</code> not long sentences</p>
                    <p>• Set Max Frames low when testing video</p>
                </div>
            </div>

            <!-- JAPANESE content -->
            <div class="lang-jp" style="display:none;">
                <h2>📖 使い方ガイド</h2>

                <h3>🖼 画像検出</h3>
                <div class="drawer-section">
                    <ol>
                        <li>写真をアップロード（JPG または PNG）</li>
                        <li><strong>検出モード</strong>を選択：
                            <ul>
                                <li><code>Standard</code> — YOLOのみ、最速</li>
                                <li><code>Few-Shot</code> — 登録したカスタム物体</li>
                                <li><code>Zero-Shot</code> — テキストで物体を検索</li>
                                <li><code>Hybrid</code> — 全手法を組み合わせ</li>
                            </ul>
                        </li>
                        <li>Zero-Shot/Hybridの場合はプロンプトを入力 例：<code>赤い車, ヘルメット</code></li>
                        <li><strong>🚀 検出</strong>をクリック</li>
                        <li>右側に注釈付き画像が表示されます</li>
                    </ol>
                </div>

                <h3>🎓 Few-Shot 設定</h3>
                <div class="drawer-section">
                    <ol>
                        <li>クラス名を入力 例：<code>レンチ</code></li>
                        <li>サンプル画像を3〜10枚アップロード</li>
                        <li><strong>➕ クラスを登録</strong>をクリック</li>
                        <li><strong>📋 クラス一覧</strong>で確認</li>
                        <li>画像検出で<code>Few-Shot</code>モードを使用</li>
                    </ol>
                </div>

                <h3>🎥 動画検出</h3>
                <div class="drawer-section">
                    <ol>
                        <li>動画をアップロード（MP4, AVI, MOV）</li>
                        <li>モードを選択し、必要に応じてプロンプトを入力</li>
                        <li>テスト用に<strong>最大フレーム数</strong>を<code>30</code>に設定</li>
                        <li><strong>▶ 動画を処理</strong>をクリック</li>
                        <li>注釈付き動画をダウンロード</li>
                    </ol>
                </div>

                <h3>🔎 Zero-Shot クエリ</h3>
                <div class="drawer-section">
                    <ol>
                        <li>画像をアップロード</li>
                        <li>検索したい内容を入力 例：<code>ボトルを持つ人</code></li>
                        <li><strong>🔍 検索</strong>をクリック</li>
                        <li>類似度スコアで上位領域を表示</li>
                    </ol>
                </div>

                <div class="tip-box">
                    <p>💡 <strong>ヒント</strong></p>
                    <p>• まず<code>Standard</code>モードで動作確認をしましょう</p>
                    <p>• 設定不要で素早く検索するには<code>Zero-Shot</code></p>
                    <p>• 珍しいカスタム物体には<code>Few-Shot</code>を使用</p>
                    <p>• 短いプロンプトが効果的 — 長い文章より<code>赤い車</code></p>
                    <p>• 動画テスト時は最大フレーム数を小さく設定</p>
                </div>
            </div>
        </div>

        <!-- Floating glass drawer button -->
        <label class="drawer-label" for="drawer-toggle">
            <span class="lang-en">📖 How To Use</span>
            <span class="lang-jp" style="display:none;">📖 使い方</span>
        </label>
        """)

        # ── Page header ────────────────────────────────────────────────
        gr.HTML("""
        <div class="lang-en">
            <h1 style="font-size:26px;font-weight:800;margin:8px 0 4px 0;">
                CLIP-YOLOv12 Hybrid Object Detection
            </h1>
        </div>
        <div class="lang-jp" style="display:none;">
            <h1 style="font-size:26px;font-weight:800;margin:8px 0 4px 0;">
                CLIP-YOLOv12 ハイブリッド物体検出
            </h1>
        </div>
        """)

        # ── Tab 1: Image Detection ─────────────────────────────────────
        with gr.Tab("Image Detection / 画像検出"):
            gr.HTML("""
            <div class="lang-en"><h3 style="margin:8px 0;">Upload an image and detect objects</h3></div>
            <div class="lang-jp" style="display:none;"><h3 style="margin:8px 0;">画像をアップロードして物体を検出</h3></div>
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="Upload Image / 画像アップロード")
                    mode_sel = gr.Dropdown(
                        choices=_MODE_CHOICES,
                        value="standard",
                        label="Detection Mode / 検出モード",
                    )
                    text_input = gr.Textbox(
                        label="Text Prompts / テキストプロンプト (comma-separated / カンマ区切り)",
                        placeholder="e.g. red car, person with helmet / 例：赤い車, ヘルメットを着けた人",
                    )
                    detect_btn = gr.Button("Detect / 検出", variant="primary")
                with gr.Column(scale=1):
                    img_output = gr.Image(type="pil", label="Result / 結果")
                    result_text = gr.Markdown()
            detect_btn.click(
                fn=detect_image,
                inputs=[img_input, mode_sel, text_input],
                outputs=[img_output, result_text],
            )

        # ── Tab 2: Few-Shot Setup ──────────────────────────────────────
        with gr.Tab("Few-Shot Setup / Few-Shot設定"):
            gr.HTML("""
            <div class="lang-en"><h3 style="margin:8px 0;">Register a new custom class with example images</h3></div>
            <div class="lang-jp" style="display:none;"><h3 style="margin:8px 0;">サンプル画像を使って新しいカスタムクラスを登録</h3></div>
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    class_name_input = gr.Textbox(
                        label="Class Name / クラス名",
                        placeholder="e.g. wrench / 例：レンチ",
                    )
                    support_imgs = gr.Gallery(
                        label="Support Images / サポート画像 (3–10 images / 枚)",
                        type="pil",
                    )
                    add_class_btn = gr.Button("➕ Register Class / クラスを登録", variant="primary")
                with gr.Column(scale=1):
                    fs_status = gr.Markdown()
                    list_btn = gr.Button("List Registered Classes / 登録済みクラス一覧")
                    classes_md = gr.Markdown()
            add_class_btn.click(fn=add_fewshot_class, inputs=[class_name_input, support_imgs], outputs=[fs_status])
            list_btn.click(fn=list_classes, outputs=[classes_md])

        # ── Tab 3: Video Detection ─────────────────────────────────────
        with gr.Tab("Video Detection / 動画検出"):
            gr.HTML("""
            <div class="lang-en"><h3 style="margin:8px 0;">Process a video file frame by frame</h3></div>
            <div class="lang-jp" style="display:none;"><h3 style="margin:8px 0;">動画ファイルをフレームごとに処理</h3></div>
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    vid_input = gr.Video(label="Upload Video / 動画アップロード")
                    vid_mode = gr.Dropdown(
                        choices=_MODE_CHOICES, value="standard",
                        label="Detection Mode / 検出モード",
                    )
                    vid_text = gr.Textbox(
                        label="Text Prompts / テキストプロンプト",
                        placeholder="e.g. person, car / 例：人, 車",
                    )
                    max_frames_input = gr.Number(
                        value=30,
                        label="Max Frames / 最大フレーム数 (0 = all / すべて)",
                        precision=0,
                    )
                    vid_btn = gr.Button("▶ Process Video / 動画を処理", variant="primary")
                with gr.Column(scale=1):
                    vid_output = gr.Video(label="Annotated Video / 注釈付き動画")
                    vid_status = gr.Markdown()
            vid_btn.click(
                fn=detect_video,
                inputs=[vid_input, vid_mode, vid_text, max_frames_input],
                outputs=[vid_output, vid_status],
            )

        # ── Tab 4: Zero-Shot Query ─────────────────────────────────────
        with gr.Tab("Zero-Shot Query / Zero-Shotクエリ"):
            gr.HTML("""
            <div class="lang-en"><h3 style="margin:8px 0;">Find objects using plain English text</h3></div>
            <div class="lang-jp" style="display:none;"><h3 style="margin:8px 0;">テキストで物体を検索</h3></div>
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    qs_img = gr.Image(type="pil", label="Upload Image / 画像アップロード")
                    qs_query = gr.Textbox(
                        label="Text Query / テキストクエリ",
                        placeholder="e.g. person holding bottle / 例：ボトルを持つ人",
                    )
                    qs_btn = gr.Button("Find / 検索", variant="primary")
                with gr.Column(scale=1):
                    qs_out_img = gr.Image(type="pil", label="Top Matches / 上位マッチ")
                    qs_md = gr.Markdown()
            qs_btn.click(
                fn=zeroshot_rank,
                inputs=[qs_img, qs_query],
                outputs=[qs_out_img, qs_md],
            )

        # ── Tab 5: Findings / Benchmark ───────────────────────────────
        with gr.Tab("📊 Findings / 結果"):
            gr.HTML("""
            <div class="lang-en">
                <h3 style="margin:8px 0;">Live Benchmark Findings</h3>
                <p style="color:#64748b;font-size:13px;margin:0 0 8px 0;">
                    Every detection you run is automatically tracked.
                    Click <strong>Refresh</strong> to generate charts and statistics from your session.
                </p>
            </div>
            <div class="lang-jp" style="display:none;">
                <h3 style="margin:8px 0;">ライブベンチマーク結果</h3>
                <p style="color:#64748b;font-size:13px;margin:0 0 8px 0;">
                    実行した検出はすべて自動的に記録されます。
                    <strong>更新</strong>をクリックしてグラフと統計を生成してください。
                </p>
            </div>
            """)

            with gr.Row():
                refresh_btn = gr.Button("🔄 Refresh / 更新", variant="primary")
                reset_btn   = gr.Button("🗑️ Clear Session / セッションをクリア", variant="secondary")

            findings_summary_md = gr.Markdown("_Run some detections then click **🔄 Refresh**._")

            # ── Section 1: Accuracy / Quality ──────────────────────────
            gr.HTML("<h4 style='margin:16px 0 6px 0;color:#4A90D9;'>🎯 Accuracy & Quality</h4>")
            with gr.Row():
                fig_acc_proxy   = gr.Image(label="Accuracy Proxy per Run",       type="pil")
                fig_clip_acc    = gr.Image(label="CLIP Semantic Accuracy Band",   type="pil")
                fig_agreement   = gr.Image(label="CLIP vs YOLO Agreement",        type="pil")
            with gr.Row():
                fig_hybrid_dist = gr.Image(label="Hybrid Score Distribution",     type="pil")
                fig_cls_conf    = gr.Image(label="Per-Class Mean Confidence",     type="pil")
                fig_thresh_sens = gr.Image(label="Threshold Sensitivity",         type="pil")

            # ── Section 2: Latency / Performance ───────────────────────
            gr.HTML("<h4 style='margin:16px 0 6px 0;color:#E87040;'>⚡ Latency & Performance</h4>")
            with gr.Row():
                fig_lat_run     = gr.Image(label="Latency per Run",               type="pil")
                fig_avg_lat     = gr.Image(label="Avg Latency by Mode",           type="pil")
                fig_lat_trend   = gr.Image(label="Latency Trend",                 type="pil")

            # ── Section 3: Detection Statistics ────────────────────────
            gr.HTML("<h4 style='margin:16px 0 6px 0;color:#5CBF7A;'>📦 Detection Statistics</h4>")
            with gr.Row():
                fig_dets_run    = gr.Image(label="Detections per Run",            type="pil")
                fig_classes     = gr.Image(label="Top Classes",                   type="pil")
                fig_diversity   = gr.Image(label="Class Diversity per Run",       type="pil")
            with gr.Row():
                fig_bbox        = gr.Image(label="BBox Size Distribution",        type="pil")
                gr.HTML("")   # spacer
                gr.HTML("")   # spacer

            # ── Section 4: Distributions ───────────────────────────────
            gr.HTML("<h4 style='margin:16px 0 6px 0;color:#9B59B6;'>📊 Score Distributions</h4>")
            with gr.Row():
                fig_conf_dist   = gr.Image(label="YOLO Confidence Distribution",  type="pil")
                fig_clip_dist   = gr.Image(label="CLIP Similarity Distribution",  type="pil")
                fig_scatter     = gr.Image(label="Confidence vs CLIP Scatter",    type="pil")

            # ── Section 5: Overview ─────────────────────────────────────
            gr.HTML("<h4 style='margin:16px 0 6px 0;color:#888;'>🗺️ Overview</h4>")
            with gr.Row():
                fig_pie         = gr.Image(label="Mode Usage",                    type="pil")
                fig_summary_tbl = gr.Image(label="Summary Table",                 type="pil")
                gr.HTML("")   # spacer

            # outputs list must match all_figures() order exactly (18 figs + 1 md)
            _findings_outputs = [
                # accuracy (6)
                fig_acc_proxy, fig_clip_acc, fig_agreement,
                fig_hybrid_dist, fig_cls_conf, fig_thresh_sens,
                # latency (3)
                fig_lat_run, fig_avg_lat, fig_lat_trend,
                # detection stats (4)
                fig_dets_run, fig_classes, fig_diversity, fig_bbox,
                # distributions (3)
                fig_conf_dist, fig_clip_dist, fig_scatter,
                # overview (2)
                fig_pie, fig_summary_tbl,
                # summary markdown
                findings_summary_md,
            ]

            refresh_btn.click(fn=findings_refresh, inputs=[], outputs=_findings_outputs)
            reset_btn.click(fn=findings_reset,     inputs=[], outputs=_findings_outputs)

        # ── Footer ─────────────────────────────────────────────────────
        gr.HTML("""
        <div style="margin-top:24px;padding-top:16px;border-top:1px solid #e5e7eb;
                    text-align:center;">
            <span class="lang-en" style="font-size:12px;color:#94a3b8;">
                Powered by YOLOv12 (Ultralytics) + OpenAI CLIP
            </span>
            <span class="lang-jp" style="display:none;font-size:12px;color:#94a3b8;">
                YOLOv12（Ultralytics）＋ OpenAI CLIP を使用
            </span>
        </div>
        """)

    return demo


def launch(share: bool = False, port: int = 7860) -> None:
    Path("outputs").mkdir(exist_ok=True)
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=share,
        theme="glass",
    )


if __name__ == "__main__":
    launch()