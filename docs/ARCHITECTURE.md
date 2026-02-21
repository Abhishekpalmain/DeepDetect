# System Architecture

## High-level overview

```
┌───────────────────────────────────────────────────────────┐
│                        User                                │
│    Browser (index.html + style.css — no build step)        │
└─────────────────────────┬─────────────────────────────────┘
                          │  HTTP multipart upload / REST
                          ▼
┌───────────────────────────────────────────────────────────┐
│                   FastAPI Backend                          │
│                                                           │
│  POST /api/v1/analyze                                     │
│        │                                                  │
│        ├── MIME-type detection                            │
│        │                                                  │
│        ├── image/* ──► image_detector.analyze(bytes)      │
│        ├── audio/* ──► audio_detector.analyze(bytes)      │
│        ├── text/*  ──► text_detector.analyze(str)         │
│        └── video/* ──► frame_sample → image_detector      │
│                                                           │
│  Response: { confidence, label, artifacts, features }     │
└───────────────────────────────────────────────────────────┘
```

---

## Component descriptions

### `frontend/`

A **single-page application** built in plain HTML + CSS + JavaScript. No framework, no build step, no `npm install`. Open `index.html` directly in any browser.

**Navigateable screens:**

| Screen | ID | Content |
|--------|-----|---------|
| Upload | `screen-upload` | File/URL/Text tabs, drop zone, history cards, feature grid |
| Analysis | `screen-analysis` | 4 animated module progress cards |
| Results | `screen-results` | SVG confidence gauge, per-module scores, export/share |
| Breakdown | `screen-breakdown` | Grad-CAM heatmap, artifact cards with severity |
| Education | `screen-education` | 6 tip cards + 3-question quiz |
| Dashboard | `screen-dashboard` | KPI stats, bar charts by type, activity log table |
| API | `screen-api` | Endpoint table, Python/cURL/JS code examples, pricing |

**State management:** Pure DOM. `go(name)` function switches active screen and updates nav pill highlighting. No React, no Svelte, no state store needed.

### `backend/main.py`

FastAPI application. Key decisions:

- **CORS enabled for all origins** — needed for the frontend to call the API from `file://`
- **MIME-type routing** — uses both `Content-Type` header and file extension fallback
- **50 MB upload limit** — enforced server-side before analysis
- **In-memory only** — no files are written to disk; all analysis is performed on raw bytes
- **Static files mount** — serves the frontend when deployed, so one container serves both

### `backend/detectors/`

Each detector is a standalone Python module with a single public function:

```python
text_detector.analyze(text: str) -> dict
image_detector.analyze(image_bytes: bytes) -> dict
audio_detector.analyze(audio_bytes: bytes) -> dict
```

All return the same schema:
```json
{
  "confidence": 0.82,
  "label": "AI GENERATED",
  "artifacts": [{"name": "...", "severity": "HIGH", "desc": "..."}],
  "features": {"signal_name": 0.74, ...}
}
```

---

## Data flow (detailed)

```
1. User drags an image onto the drop zone in index.html
2. JavaScript calls runDemo() (demo) OR formData POST to /api/v1/analyze
3. FastAPI receives multipart form data → reads file bytes into memory
4. _detect_type() inspects Content-Type header + file extension
5. Bytes routed to image_detector.analyze(bytes)
6. PIL opens the image, resizes to max 512px for speed
7. Four signal functions run in sequence:
   a. _fft_artifact_score(gray)         → s_fft
   b. _noise_floor_score(arr)           → s_noise
   c. _channel_correlation_score(arr)   → s_corr
   d. _local_variance_uniformity(gray)  → s_local
8. Weighted sum → confidence ∈ [0.02, 0.98]
9. Artifact cards generated for all signals > 0.55 threshold
10. JSON response returned
11. Frontend parses response, animates gauge, renders artifact cards
```

---

## Deployment options

### Option A — Local (development)
```
uvicorn main:app --reload
# frontend served at http://localhost:8000
```

### Option B — Docker (production-like)
```
docker-compose up --build
```

### Option C — Cloud (AWS / GCP / DigitalOcean)

The Docker image can be deployed to any container host:

```bash
# Build
docker build -t deepdetect-backend ./backend

# Push to registry
docker tag deepdetect-backend gcr.io/YOUR_PROJECT/deepdetect-backend
docker push gcr.io/YOUR_PROJECT/deepdetect-backend

# Deploy (Cloud Run example)
gcloud run deploy deepdetect \
  --image gcr.io/YOUR_PROJECT/deepdetect-backend \
  --platform managed --allow-unauthenticated
```

---

## Security considerations

- Files are never persisted to disk
- No user authentication in the prototype (add API key middleware for production)
- CORS is open (`*`) — restrict to your domain before production deployment
- Maximum file size enforced: 50 MB
- Python dependency versions are pinned in `requirements.txt`

See [SECURITY.md](../SECURITY.md) for the full security policy.

---

## Performance

| File type | Typical analysis time | Notes |
|-----------|----------------------|-------|
| Image (1MP) | 0.2–0.5 s | Scales with pixel count; capped at 512px |
| Audio (60s) | 1–3 s | Librosa pyin pitch tracker is the bottleneck |
| Text (1000 words) | < 0.05 s | Pure Python, extremely fast |
| Video (30s) | 3–10 s | Depends on number of sampled frames |

For production scale, audio analysis should be offloaded to a worker queue (Celery + Redis).
