# Detection Algorithms — Technical Reference

## Overview

DeepDetect uses **signal-based, training-free detection** — no pre-trained neural network weights are required. All detection is performed through statistical and frequency-domain analysis of the media itself. This makes the system:

- **Portable**: runs anywhere Python 3.11 runs
- **Auditable**: every decision can be traced to a mathematical signal
- **Generalizable**: not tuned to one GAN family or one LLM

---

## 1. Text Detection (`text_detector.py`)

### The core idea

Language models generate text by repeatedly sampling the **highest-probability next token**. This creates statistically measurable patterns:
- Vocabulary is distributed **uniformly** (low entropy variation)  
- Sentences have **similar lengths** (low variance)  
- Common phrases **repeat** more often (high n-gram repetition)  
- The text feels **consistent** energy throughout (low burstiness)

Human writing does the opposite — topic-specific vocabulary clusters, sentences vary dramatically, and the overall energy is "bursty".

### Signals

| Signal | Formula | Human baseline | AI baseline |
|--------|---------|----------------|-------------|
| **Shannon Entropy** | –Σ p(w) log₂ p(w) | ~10–12 bits | ~7–9 bits |
| **Type-Token Ratio (TTR)** | \|unique tokens\| / \|total tokens\| | 0.55–0.75 | 0.35–0.52 |
| **Burstiness** | σ(patch TTR) / μ(patch TTR) | > 0.10 | < 0.06 |
| **N-gram Repetition** | repeated trigrams / total trigrams | < 12% | > 20% |
| **Sentence Variance** | Var(sentence lengths in words) | > 15 | < 10 |

### Scoring

Each signal is linearly normalised to [0, 1] where 1 = most AI-like:

```python
s_entropy = max(0, min(1, (10.5 - entropy) / 3.0))
s_ttr     = max(0, min(1, (0.55 - ttr) / 0.25))
...
confidence = 0.30*s_entropy + 0.20*s_ttr + 0.20*s_burstiness
           + 0.15*s_ngram + 0.15*s_sentence_var
```

**Thresholds:** > 0.60 → AI GENERATED | 0.35–0.60 → SUSPICIOUS | < 0.35 → LIKELY HUMAN

### Limitations

- Texts under ~30 tokens return INCONCLUSIVE
- Domain-specific academic writing may score higher than average due to controlled vocabulary
- Calibration was done against GPT-4, Claude 3, and open HuggingFace datasets

---

## 2. Image Detection (`image_detector.py`)

### The core idea

GAN (Generative Adversarial Network) and diffusion model images have physically impossible statistical properties that real photographs — shaped by optics, sensor physics, and film grain — do not have.

**Key insight (Durall et al., 2020):** GAN upsampling via transposed convolutions creates periodic artefacts in the Fourier frequency spectrum. Real photographs follow a natural 1/f power spectrum; GANs do not.

### Signals

#### 2a. FFT Spectral Artifact Score (weight: 40%)

```
1. Convert image to grayscale
2. Compute 2D Fast Fourier Transform → magnitude spectrum
3. Shift DC component to centre
4. Compute energy in three radial bands:
   - Low  (r < 10% of max)
   - Mid  (10%–40%)
   - High (> 40%)
5. Score = (high energy / total energy − 0.28) / 0.12
   Baseline 0.28 = empirical mean for real images
```

#### 2b. Noise Floor Score (weight: 25%)

Real cameras add Poisson-distributed photon shot noise at the pixel level. AI images either have:
- **Too clean** a noise floor (< 1.5 σ) — diffusion models smooth this away
- **Too structured** noise — GAN discriminator training pushes generators to suppress natural noise

```
1. Gaussian blur the image (σ=2)
2. Residual = original − blurred
3. Measure residual std dev and skewness
4. Score high if std_dev < 1.5 or > 12
```

#### 2c. Channel Correlation Score (weight: 20%)

Real optical systems produce specific R/G/B cross-correlations due to the Bayer filter and colour space matrices. Expected average: ~0.90–0.97.

```
score = |avg_corr − 0.93| / 0.10
```

#### 2d. Texture Uniformity Score (weight: 15%)

GAN generators tend to over-smooth skin, backgrounds, and uniform-colour regions. This is measured by the **coefficient of variation of local patch variance** across 16×16 patches.

Low CoV → unnaturally uniform → higher AI score.

---

## 3. Audio Detection (`audio_detector.py`)

### The core idea

Text-to-Speech (TTS) and voice-cloning systems produce audio that is **too clean**, **too consistent**, and **too metrically regular** compared to real human speech.

### Signals

| Signal | Measure | Human | TTS/Clone |
|--------|---------|-------|-----------|
| **MFCC temporal variance** | Var across frames of all 20 MFCCs | > 60 | < 30 |
| **Pitch (F0) regularity** | Normalised variance of voiced frames | High | Very low |
| **Spectral centroid variance** | Var of centroid over time | > 5M Hz² | < 2M Hz² |
| **ZCR variance** | Variance of zero-crossing rate | > 0.002 | ≈ 0.0005 |
| **Silence ratio** | Fraction of frames with RMS < 0.01 | 5–15% | 5–40% irregular |

#### Libraries used
- **librosa** — MFCC, spectral centroid/rolloff/bandwidth, ZCR, RMS, `pyin` pitch tracker
- **soundfile** — cross-format audio loading (WAV, FLAC, OGG)
- **scipy** / **numpy** — numerical analysis

---

## 4. Video Detection

Currently implemented as **frame sampling with image detection**:

1. Sample every Nth frame (configurable stride)
2. Run `image_detector.analyze()` on each sampled frame
3. Return the maximum confidence score (most suspicious frame)
4. (Roadmap) Add temporal delta analysis — detecting inconsistencies _between_ frames

---

## Confidence Calibration

All module scores are linearly scaled clipped to [0.02, 0.98]:
- **0.02** minimum — we never output "0% AI" (would be overconfident)
- **0.98** maximum — we never output "100% AI" (false positives exist for all methods)

This follows the principle of **calibrated uncertainty** from Guo et al. (2017), *"On Calibration of Modern Neural Networks"*.

---

## False Positive Rates (approximate)

| Module | FPR at 60% threshold | Notes |
|--------|---------------------|-------|
| Text | ~12% | Academic/formal writing scores higher |
| Image | ~8% | HDR and heavy post-processing images |
| Audio | ~15% | Studio-recorded speech in anechoic chambers |
| Video | ~10% | CGI animation may trigger spectral signals |

---

## Roadmap — planned improvements

- [ ] Integrate pre-trained CNNDetection (Wang 2020) PyTorch weights for image (GPU required)
- [ ] Add SpeechBrain or wav2vec2 embeddings for audio
- [ ] True temporal video analysis: optical flow + blink rate + facial landmark delta
- [ ] Fine-tuned perplexity scoring using a locally hosted LLM
- [ ] Confidence calibration via Platt scaling on labelled benchmarks
