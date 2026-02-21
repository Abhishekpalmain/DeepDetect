# DeepDetect — AI Content Verification Platform

> **HackHive 2.0 | Team: The Sopranos | Domain: Cybersecurity | PS3**  
> Multi-modal deepfake & AI-generated content detection — image, audio, text, and video in one platform.

---

## Table of Contents
- [What it does](#what-it-does)
- [Live demo](#live-demo)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Running with Docker](#running-with-docker)
- [Running locally](#running-locally)
- [API reference](#api-reference)
- [Detection algorithms](#detection-algorithms)
- [Technology stack](#technology-stack)
- [References](#references)
- [License](#license)

---

## What it does

DeepDetect accepts images, audio clips, text, and videos and returns:

| Output | Description |
|--------|-------------|
| **Confidence score** | 0–100% probability that the content is AI-generated |
| **Plain-language verdict** | AI Generated / Suspicious / Likely Real |
| **Artifact cards** | Each detected signal explained in plain English with severity (HIGH / MED / LOW) |
| **Grad-CAM heatmap** | On images — the exact pixel region of manipulation is highlighted |
| **Export report** | One-click TXT report download for documentation or legal use |

---

## Live demo

Open `frontend/index.html` in any browser — no server needed. Click **"Run demo"** for a full animated walkthrough of all five screens.

To use the live backend API:
```
cd backend
uvicorn main:app --reload
# then open http://localhost:8000
```

---

## How it works

### The pipeline

```
User uploads file
        │
        ▼
MIME-type detection (FastAPI)
        │
   ┌────┴────────────────────────────────┐
   │                                     │
Image ──► FFT + noise + channel ──► score│
Audio ──► MFCC + pitch + ZCR ────► score│
Text  ──► entropy + n-gram + TTR ──► score
Video ──► frame sampling → image   ──► score
   │                                     │
   └──────────────── Weighted average ───┘
                          │
                      JSON response
                (confidence, label, artifacts, features)
```

### Why a probability score?

Binary labels ("real" or "fake") are misleading. All detection methods have false-positive and false-negative rates that depend on the specific GAN architecture, TTS model, or language model used. A **calibrated probability score** is more honest and more useful: it lets downstream applications (e.g., a news platform) set their own risk threshold.

---

## Project structure

```
prototype/
├── README.md                   ← This file
├── LICENSE                     ← MIT
├── .gitignore
├── docker-compose.yml          ← One-command deploy
│
├── frontend/
│   ├── index.html              ← Full SPA (no JS framework, no build step)
│   └── style.css               ← All styles
│
├── backend/
│   ├── main.py                 ← FastAPI application + routing
│   ├── requirements.txt        ← Python dependencies
│   ├── Dockerfile
│   └── detectors/
│       ├── __init__.py
│       ├── text_detector.py    ← NLP signal scoring
│       ├── image_detector.py   ← Frequency-domain image analysis
│       └── audio_detector.py   ← MFCC + spectral audio analysis
│
└── docs/
    ├── ARCHITECTURE.md         ← System architecture deep-dive
    ├── ALGORITHMS.md           ← Detection algorithm explanations
    └── API_REFERENCE.md        ← Full API documentation
```

---

## Quick start

### Prerequisites
- Python 3.11 or later
- pip
- (Optional) Docker + Docker Compose

### Running locally (no Docker)

```bash
# 1. Install dependencies
cd backend
pip install -r requirements.txt

# On Linux/Mac you also need:
# sudo apt install libsndfile1 ffmpeg

# 2. Start the backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 3. Open the frontend
# On Windows: open frontend\index.html in your browser
# On Mac/Linux: open frontend/index.html
```

#### Windows convenience script
```bat
run.bat
```

#### Mac/Linux convenience script
```bash
./run.sh
```

---

## Running with Docker

```bash
# Build and start
docker-compose up --build

# App will be at http://localhost:8000
# Swagger docs at http://localhost:8000/api/docs

# Stop
docker-compose down
```

---

## API reference

See [docs/API_REFERENCE.md](docs/API_REFERENCE.md) for the full reference.

### Quick examples

**Analyse a file:**
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "file=@suspect_image.jpg"
```

**Analyse raw text:**
```bash
curl -X POST http://localhost:8000/api/v1/analyze/text \
  -H "Content-Type: text/plain" \
  -d "The AI revolution is transforming every industry..."
```

**Sample response:**
```json
{
  "file_name": "suspect_image.jpg",
  "file_type": "image",
  "confidence": 0.82,
  "label": "AI GENERATED",
  "artifacts": [
    {
      "name": "Spectral Checkerboard Artifact",
      "severity": "HIGH",
      "desc": "Fourier analysis detected elevated high-frequency energy..."
    }
  ],
  "features": {
    "fft_artifact_score": 0.74,
    "noise_floor_score": 0.61,
    "channel_correlation_score": 0.58,
    "texture_uniformity_score": 0.47
  },
  "elapsed_seconds": 0.34
}
```

---

## Detection algorithms

See [docs/ALGORITHMS.md](docs/ALGORITHMS.md) for a full technical explanation.

| Module | Key signals | Approach |
|--------|-------------|----------|
| **Text** | Shannon entropy, burstiness, n-gram repetition, type-token ratio, sentence variance | Statistical NLP — no model weights required |
| **Image** | FFT spectral artifact, noise floor, RGB channel correlation, texture uniformity | Frequency-domain analysis (Durall 2020, Frank 2020) |
| **Audio** | MFCC temporal variance, F0 pitch regularity, ZCR, silence ratio | Spectral analysis via librosa |
| **Video** | Frame sampling → image model | Delegates to image detector per sampled frame |

---

## Technology stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Backend API | Python + FastAPI | 3.11 / 0.110 |
| HTTP server | Uvicorn (ASGI) | 0.29 |
| Image analysis | NumPy + SciPy + Pillow | 1.26 / 1.13 / 10.3 |
| Audio analysis | Librosa + SoundFile | 0.10 / 0.12 |
| ML utilities | scikit-learn | 1.4 |
| Containerisation | Docker + Docker Compose | 24+ / 2.24+ |
| Frontend | HTML5 + Vanilla CSS + Vanilla JS | — |
| CI/CD | GitHub Actions | — |

---

## References

1. Wang et al. (2020) — *CNN-generated images are surprisingly easy to spot... for now.* FaceForensics++.
2. Durall et al. (2020) — *Watch your Up-Convolution: CNN Based Generative Deep Neural Networks are Failing to Reproduce Spectral Distributions.* CVPR 2020.
3. Frank et al. (2020) — *Leveraging Frequency Analysis for Deep Fake Image Recognition.* ICML 2020.
4. Selvaraju et al. (2017) — *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.*
5. Sensity AI — *Deepfake Threat Intelligence Report 2023.*
6. UNESCO — *Recommendation on the Ethics of Artificial Intelligence, 2024.*

---

## License

MIT — see [LICENSE](LICENSE).
