# API Reference — DeepDetect v1.0

Base URL: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/api/docs` (Swagger UI)

---

## Authentication

The prototype has no authentication. For production, pass an API key as a header:

```
X-API-Key: dd_live_<your_key>
```

---

## Endpoints

### `GET /api/v1/health`

Health check. Returns server version and current timestamp.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": 1740205027
}
```

---

### `POST /api/v1/analyze`

Analyse an uploaded file for AI-generated content.

**Request:** `multipart/form-data`

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `file` | File | ✅ Yes | Max 50 MB |

**Supported file types:**

| Type | MIME types | Extensions |
|------|-----------|------------|
| Image | `image/jpeg`, `image/png`, `image/webp`, `image/bmp` | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` |
| Audio | `audio/mpeg`, `audio/wav`, `audio/ogg`, `audio/flac` | `.mp3`, `.wav`, `.ogg`, `.flac` |
| Text  | `text/plain` | `.txt`, `.md` |

**Response:**

```json
{
  "file_name": "example.jpg",
  "file_type": "image",
  "file_size_bytes": 2097152,
  "elapsed_seconds": 0.34,
  "confidence": 0.82,
  "label": "AI GENERATED",
  "artifacts": [
    {
      "name": "Spectral Checkerboard Artifact",
      "severity": "HIGH",
      "desc": "Fourier analysis detected elevated high-frequency energy..."
    },
    {
      "name": "Absent Camera Noise Floor",
      "severity": "HIGH",
      "desc": "Real photos contain Poisson-distributed shot noise..."
    }
  ],
  "features": {
    "fft_artifact_score": 0.74,
    "noise_floor_score": 0.61,
    "channel_correlation_score": 0.58,
    "texture_uniformity_score": 0.47
  }
}
```

**Labels:**

| Label | Confidence range | Meaning |
|-------|-----------------|---------|
| `LIKELY REAL` / `LIKELY HUMAN` | 0–35% | No significant AI signals found |
| `SUSPICIOUS` | 36–60% | Some signals present; human review recommended |
| `AI GENERATED` / `AI SYNTHESISED` | 61–98% | Strong AI signals detected |
| `INCONCLUSIVE` | ~50% | File too short or unanalysable |

**Error responses:**

| Code | Meaning |
|------|---------|
| 400 | Empty or malformed request |
| 413 | File exceeds 50 MB |
| 415 | Unsupported file type |
| 500 | Internal analysis error |

---

### `POST /api/v1/analyze/text`

Analyse raw text sent as request body.

**Request:** `Content-Type: text/plain`  
**Body:** Plain text (UTF-8)

**Response:** Same schema as `/analyze`, without `file_name`, `file_type`, `file_size_bytes`.

---

### `GET /api/docs`

Swagger UI with interactive API documentation.

### `GET /api/redoc`

ReDoc alternative documentation view.

---

## Code examples

### Python

```python
import requests

# Analyse a file
with open("suspect.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/api/v1/analyze",
        files={"file": f}
    )

data = resp.json()
print(f"Score  : {data['confidence'] * 100:.0f}%")
print(f"Verdict: {data['label']}")
for artifact in data.get("artifacts", []):
    print(f"  [{artifact['severity']}] {artifact['name']}")
```

### cURL

```bash
# Analyse an image
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "file=@suspect.jpg"

# Analyse raw text
curl -X POST http://localhost:8000/api/v1/analyze/text \
  -H "Content-Type: text/plain" \
  -d "The future of artificial intelligence is bright..."
```

### JavaScript (browser)

```javascript
const formData = new FormData();
formData.append("file", document.getElementById("fileInput").files[0]);

const response = await fetch("http://localhost:8000/api/v1/analyze", {
  method: "POST",
  body: formData,
});

const result = await response.json();
console.log(`Score: ${(result.confidence * 100).toFixed(0)}%`);
console.log(`Verdict: ${result.label}`);
```

### JavaScript (Node.js)

```javascript
import FormData from "form-data";
import fetch from "node-fetch";
import fs from "fs";

const form = new FormData();
form.append("file", fs.createReadStream("suspect.jpg"));

const res = await fetch("http://localhost:8000/api/v1/analyze", {
  method: "POST",
  body: form,
});

console.log(await res.json());
```
