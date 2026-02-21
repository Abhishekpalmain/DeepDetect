"""
DeepDetect FastAPI Backend  — v1.0
Entry point: uvicorn main:app --host 0.0.0.0 --port 8000
"""
import io
import time
import mimetypes
import traceback
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse

from detectors import text_detector, image_detector, audio_detector

# ── App ───────────────────────────────────────────────────────────
app = FastAPI(
    title="DeepDetect API",
    description="Multi-modal AI-generated content detection API",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Constants ─────────────────────────────────────────────────────
MAX_FILE_SIZE = 50 * 1024 * 1024   # 50 MB
ALLOWED_TYPES = {
    "image": ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"],
    "audio": ["audio/mpeg", "audio/wav", "audio/x-wav", "audio/ogg", "audio/flac", "audio/mp4"],
    "text":  ["text/plain", "application/json"],
}


def _detect_type(content_type: str, filename: str) -> Optional[str]:
    for kind, mimes in ALLOWED_TYPES.items():
        if any(content_type.startswith(m) for m in mimes):
            return kind
    # Fallback to extension
    ext = Path(filename).suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}: return "image"
    if ext in {".mp3", ".wav", ".ogg", ".flac", ".m4a"}:  return "audio"
    if ext in {".txt", ".md", ".json"}:                   return "text"
    return None


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/api/v1/health")
async def health():
    return {"status": "healthy", "version": "1.0.0", "timestamp": int(time.time())}


@app.post("/api/v1/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Analyze any uploaded file for AI-generated content.
    Returns a confidence score (0–1) and per-artifact breakdown.
    """
    content_type = file.content_type or "application/octet-stream"
    file_kind = _detect_type(content_type, file.filename or "")

    if file_kind is None:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{content_type}'. Supported: image, audio, text."
        )

    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")

    t0 = time.perf_counter()
    try:
        if file_kind == "text":
            result = text_detector.analyze(data.decode("utf-8", errors="replace"))
        elif file_kind == "image":
            result = image_detector.analyze(data)
        elif file_kind == "audio":
            result = audio_detector.analyze(data)
        else:
            raise HTTPException(status_code=400, detail="Unhandled file kind.")
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}")

    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "file_name": file.filename,
        "file_type": file_kind,
        "file_size_bytes": len(data),
        "elapsed_seconds": elapsed,
        **result,
    }


@app.post("/api/v1/analyze/text")
async def analyze_text_body(request: Request):
    """Analyze raw text sent as request body (Content-Type: text/plain)."""
    body = await request.body()
    text = body.decode("utf-8", errors="replace")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Request body is empty.")
    result = text_detector.analyze(text)
    return result


# ── Serve Frontend ─────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
