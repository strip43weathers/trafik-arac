import asyncio
import base64
import binascii
import gc
import importlib
import io
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp

PROJECT_ROOT = Path(__file__).resolve().parent
INFERENCE_DIR = PROJECT_ROOT / "Multimodal-Intelligent-Traffic-Surveillance-Dataset-Models"
TEST_IMAGES_DIR = INFERENCE_DIR / "test_images"
DEMO_HTML_PATH = PROJECT_ROOT / "demo.html"

if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

_inference_mod = importlib.import_module("inference")
DEFAULT_RELATIVE_MODEL_PATH: Path = _inference_mod.DEFAULT_RELATIVE_MODEL_PATH
Qwen2_5VL = _inference_mod.Qwen2_5VL

logger = logging.getLogger("staj4.api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

EventTypeLiteral = Literal[
    "normal_traffic",
    "stopped_vehicle",
    "accident",
    "fire_smoke",
    "debris",
    "congestion",
    "other",
]


class AnalyzeResponse(BaseModel):
    event_id: Optional[str] = None
    confirmed: bool
    event_type: EventTypeLiteral
    confidence: str
    explanation: str
    elapsed_ms: float
    analyzed_at: str


class Base64AnalyzeRequest(BaseModel):
    event_id: Optional[str] = None
    image_base64: str = Field(..., min_length=1, description="Base64 kodlu görsel verisi")
    alert_description: Optional[str] = None
    max_width: int = Field(default=1280, ge=64, le=4096)
    max_height: int = Field(default=720, ge=64, le=4096)
    max_new_tokens: int = Field(default=128, ge=16, le=1024)


def _get_cors_settings() -> tuple[list[str], bool]:
    """
    CORS_ORIGINS ortam değişkenini (virgülle ayrılmış, varsayılan '*') okur.
    Wildcard ('*') varsa allow_credentials=False, açık origin listesi varsa True döner.
    """
    raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
    origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    if not origins or "*" in origins:
        return ["*"], False
    return origins, True


def _get_max_image_limit() -> tuple[float, int]:
    """MAX_IMAGE_SIZE_MB ortam değişkeninden (varsayılan 15 MB) bayt sınırını hesaplar."""
    raw_mb = os.getenv("MAX_IMAGE_SIZE_MB", "15").strip()
    try:
        max_mb = float(raw_mb)
        if max_mb <= 0:
            max_mb = 15.0
    except ValueError:
        max_mb = 15.0
    return max_mb, int(max_mb * 1024 * 1024)


def _enforce_image_size_limit(
    size_bytes: int,
    endpoint_name: str,
    event_id: Optional[str],
) -> None:
    max_mb, max_bytes = _get_max_image_limit()
    if size_bytes > max_bytes:
        size_kb = size_bytes / 1024.0
        logger.warning(
            "Görsel boyut sınırı aşıldı (413) | endpoint=%s | event_id=%s | size=%.1f KB | limit=%.2f MB",
            endpoint_name,
            event_id or "-",
            size_kb,
            max_mb,
        )
        raise HTTPException(
            status_code=413,
            detail=f"Görsel boyutu izin verilen maksimum sınırı ({max_mb:g} MB) aşıyor.",
        )


def _decode_image_bytes(
    raw_bytes: bytes,
    endpoint_name: str,
    event_id: Optional[str],
) -> Image.Image:
    """Ham bayt dizisini diske yazmadan RGB PIL.Image nesnesine dönüştürür; bozuksa 400 fırlatır."""
    if not raw_bytes:
        logger.warning(
            "Boş görsel verisi (400) | endpoint=%s | event_id=%s",
            endpoint_name,
            event_id or "-",
        )
        raise HTTPException(status_code=400, detail="Görsel verisi boş.")

    _enforce_image_size_limit(len(raw_bytes), endpoint_name=endpoint_name, event_id=event_id)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        logger.warning(
            "Geçersiz/bozuk görsel (400) | endpoint=%s | event_id=%s | size=%.1f KB | error=%s",
            endpoint_name,
            event_id or "-",
            len(raw_bytes) / 1024.0,
            exc,
        )
        raise HTTPException(
            status_code=400,
            detail=f"Geçersiz veya bozuk görsel verisi: {exc}",
        ) from exc


def _decode_base64_image(
    image_base64: str,
    endpoint_name: str,
    event_id: Optional[str],
) -> tuple[Image.Image, int]:
    """Data-URI veya düz Base64 metnini çözüp (PIL.Image, byte_uzunluğu) döndürür."""
    payload = image_base64.strip()
    if not payload:
        logger.warning(
            "Boş Base64 alanı (400) | endpoint=%s | event_id=%s",
            endpoint_name,
            event_id or "-",
        )
        raise HTTPException(status_code=400, detail="image_base64 alanı boş olamaz.")

    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1].strip()

    _, max_bytes = _get_max_image_limit()
    compact_len = len(payload) - payload.count("\n") - payload.count("\r") - payload.count(" ")
    approx_decoded_bytes = (compact_len * 3) // 4
    if approx_decoded_bytes > max_bytes + 64:
        _enforce_image_size_limit(
            approx_decoded_bytes,
            endpoint_name=endpoint_name,
            event_id=event_id,
        )

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        try:
            raw_bytes = base64.b64decode(payload, validate=False)
        except (binascii.Error, ValueError) as exc:
            logger.warning(
                "Geçersiz Base64 kodlaması (400) | endpoint=%s | event_id=%s | error=%s",
                endpoint_name,
                event_id or "-",
                exc,
            )
            raise HTTPException(
                status_code=400,
                detail=f"Geçersiz Base64 görsel kodlaması: {exc}",
            ) from exc

    pil_image = _decode_image_bytes(
        raw_bytes,
        endpoint_name=endpoint_name,
        event_id=event_id,
    )
    return pil_image, len(raw_bytes)


def _validate_inference_params(max_width: int, max_height: int, max_new_tokens: int) -> None:
    if not (64 <= max_width <= 4096) or not (64 <= max_height <= 4096):
        raise HTTPException(
            status_code=400,
            detail="max_width ve max_height değerleri 64 ile 4096 arasında olmalıdır.",
        )
    if not (16 <= max_new_tokens <= 1024):
        raise HTTPException(
            status_code=400,
            detail="max_new_tokens değeri 16 ile 1024 arasında olmalıdır.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.gpu_lock = asyncio.Lock()
    app.state.vlm = None

    model_path = os.getenv("VLM_MODEL_PATH", str(PROJECT_ROOT / DEFAULT_RELATIVE_MODEL_PATH))
    device_map = os.getenv("VLM_DEVICE", "cuda:0")
    cors_origins, cors_creds = _get_cors_settings()
    max_mb, _ = _get_max_image_limit()

    logger.info(
        "VLM modeli yükleniyor | model_path=%s | device=%s | max_image_mb=%g | cors_origins=%s | allow_credentials=%s",
        model_path,
        device_map,
        max_mb,
        cors_origins,
        cors_creds,
    )
    load_t0 = time.perf_counter()

    def _load_model() -> Any:
        return Qwen2_5VL(
            model_name=model_path,
            device_map=device_map,
            use_4bit=True,
        )

    vlm_instance = await run_in_threadpool(_load_model)
    app.state.vlm = vlm_instance
    load_sec = time.perf_counter() - load_t0

    vram_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    logger.info(
        "VLM modeli hazır | load_time=%.2f sn | vram_allocated=%.2f MB",
        load_sec,
        vram_mb,
    )

    try:
        yield
    finally:
        app.state.vlm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Servis kapatıldı, VLM modeli ve CUDA önbelleği temizlendi.")


app = FastAPI(
    title="Qwen2.5-VL Traffic Event Verification API",
    description="Trafik izleme paneli için 4-bit Qwen2.5-VL-3B-Instruct-Traffic olay doğrulama ve analiz mikroservisi.",
    version="1.0.0",
    lifespan=lifespan,
)

_CORS_ORIGINS, _CORS_ALLOW_CREDENTIALS = _get_cors_settings()


def _build_cors_middleware(asgi_app: ASGIApp) -> ASGIApp:
    return CORSMiddleware(
        asgi_app,
        allow_origins=_CORS_ORIGINS,
        allow_credentials=_CORS_ALLOW_CREDENTIALS,
        allow_methods=["*"],
        allow_headers=["*"],
    )


app.add_middleware(_build_cors_middleware)

if TEST_IMAGES_DIR.exists():
    app.mount(
        "/test-images",
        StaticFiles(directory=str(TEST_IMAGES_DIR)),
        name="test_images",
    )


async def _execute_analysis(
    request: Request,
    endpoint_name: str,
    pil_image: Image.Image,
    image_size_bytes: int,
    event_id: Optional[str],
    alert_description: Optional[str],
    max_width: int,
    max_height: int,
    max_new_tokens: int,
) -> AnalyzeResponse:
    size_kb = image_size_bytes / 1024.0
    vlm: Optional[Qwen2_5VL] = getattr(request.app.state, "vlm", None)
    if vlm is None:
        logger.error(
            "Model hazır değil (503) | endpoint=%s | event_id=%s | size=%.1f KB",
            endpoint_name,
            event_id or "-",
            size_kb,
        )
        raise HTTPException(status_code=503, detail="VLM modeli henüz hazır değil.")

    def _run_verify() -> dict[str, Any]:
        return vlm.verify_event(
            pil_image,
            alert_description,
            max_width=max_width,
            max_height=max_height,
            max_new_tokens=max_new_tokens,
            clear_cuda_cache=True,
        )

    gpu_lock: asyncio.Lock = request.app.state.gpu_lock
    try:
        async with gpu_lock:
            result: dict[str, Any] = await run_in_threadpool(_run_verify)
    except Exception as exc:
        logger.exception(
            "Çıkarım hatası (500) | endpoint=%s | event_id=%s | size=%.1f KB | error=%s",
            endpoint_name,
            event_id or "-",
            size_kb,
            exc,
        )
        raise

    analyzed_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    response = AnalyzeResponse(
        event_id=event_id,
        confirmed=bool(result["confirmed"]),
        event_type=result["event_type"],
        confidence=str(result["confidence"]),
        explanation=str(result["explanation"]),
        elapsed_ms=float(result["elapsed_ms"]),
        analyzed_at=analyzed_at,
    )
    logger.info(
        "Analiz tamamlandı | endpoint=%s | event_id=%s | size=%.1f KB | confirmed=%s | event_type=%s | confidence=%s | elapsed_ms=%.2f",
        endpoint_name,
        event_id or "-",
        size_kb,
        response.confirmed,
        response.event_type,
        response.confidence,
        response.elapsed_ms,
    )
    return response


@app.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    vlm: Optional[Qwen2_5VL] = getattr(request.app.state, "vlm", None)
    gpu_lock: Optional[asyncio.Lock] = getattr(request.app.state, "gpu_lock", None)
    cuda_ok = torch.cuda.is_available()
    max_mb, _ = _get_max_image_limit()

    device_name = "CPU"
    vram_allocated_mb = 0.0
    vram_reserved_mb = 0.0
    vram_total_mb = 0.0

    if cuda_ok:
        device_idx = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_idx)
        vram_allocated_mb = round(torch.cuda.memory_allocated(device_idx) / (1024 * 1024), 2)
        vram_reserved_mb = round(torch.cuda.memory_reserved(device_idx) / (1024 * 1024), 2)
        vram_total_mb = round(
            torch.cuda.get_device_properties(device_idx).total_memory / (1024 * 1024), 2
        )

    return {
        "status": "ok" if vlm is not None else "initializing",
        "model_loaded": vlm is not None,
        "model_path": vlm.model_name if vlm is not None else None,
        "device": vlm.device_map if vlm is not None else ("cuda:0" if cuda_ok else "cpu"),
        "device_name": device_name,
        "cuda_available": cuda_ok,
        "vram_allocated_mb": vram_allocated_mb,
        "vram_reserved_mb": vram_reserved_mb,
        "vram_total_mb": vram_total_mb,
        "max_image_size_mb": max_mb,
        "gpu_busy": gpu_lock.locked() if gpu_lock is not None else False,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_upload(
    request: Request,
    file: UploadFile = File(...),
    event_id: Optional[str] = Form(default=None),
    alert_description: Optional[str] = Form(default=None),
    max_width: int = Form(default=1280),
    max_height: int = Form(default=720),
    max_new_tokens: int = Form(default=128),
) -> AnalyzeResponse:
    endpoint_name = "POST /analyze"
    _validate_inference_params(max_width, max_height, max_new_tokens)

    _, max_bytes = _get_max_image_limit()
    raw_bytes = await file.read(max_bytes + 1)
    _enforce_image_size_limit(len(raw_bytes), endpoint_name=endpoint_name, event_id=event_id)
    pil_image = _decode_image_bytes(
        raw_bytes,
        endpoint_name=endpoint_name,
        event_id=event_id,
    )

    return await _execute_analysis(
        request=request,
        endpoint_name=endpoint_name,
        pil_image=pil_image,
        image_size_bytes=len(raw_bytes),
        event_id=event_id,
        alert_description=alert_description,
        max_width=max_width,
        max_height=max_height,
        max_new_tokens=max_new_tokens,
    )


@app.post("/analyze/base64", response_model=AnalyzeResponse)
async def analyze_base64(
    request: Request,
    payload: Base64AnalyzeRequest,
) -> AnalyzeResponse:
    endpoint_name = "POST /analyze/base64"
    pil_image, image_size_bytes = _decode_base64_image(
        payload.image_base64,
        endpoint_name=endpoint_name,
        event_id=payload.event_id,
    )

    return await _execute_analysis(
        request=request,
        endpoint_name=endpoint_name,
        pil_image=pil_image,
        image_size_bytes=image_size_bytes,
        event_id=payload.event_id,
        alert_description=payload.alert_description,
        max_width=payload.max_width,
        max_height=payload.max_height,
        max_new_tokens=payload.max_new_tokens,
    )


@app.get("/demo/images")
async def list_demo_images() -> list[dict[str, str]]:
    if not TEST_IMAGES_DIR.exists():
        return []

    allowed_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(
        p for p in TEST_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts
    )

    items: list[dict[str, str]] = []
    for idx, img_path in enumerate(files, start=1):
        items.append(
            {
                "event_id": f"EVT-{idx:03d}",
                "filename": img_path.name,
                "image_url": f"/test-images/{img_path.name}",
            }
        )
    return items


@app.get("/demo", response_class=FileResponse)
async def serve_demo_page() -> FileResponse:
    if not DEMO_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="demo.html dosyası bulunamadı.")
    return FileResponse(str(DEMO_HTML_PATH), media_type="text/html; charset=utf-8")
