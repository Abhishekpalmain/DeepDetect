"""
DeepDetect — Image Detection Module
Uses frequency-domain analysis (FFT/DCT) and statistical texture
analysis to detect GAN and diffusion-model generated images.

Based on approaches from:
  - Durall et al. (2020) "Watch your Up-Convolution"
  - Wang et al. (2020) "CNNDetection" (heuristic version)
  - Frank et al. (2020) "Leveraging Frequency Analysis"
"""
import io
import math
import numpy as np
from typing import Dict, Any
from PIL import Image, ImageFilter

try:
    from scipy.fft import dctn
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def _to_gray(arr: np.ndarray) -> np.ndarray:
    """Convert RGB array to grayscale using ITU-R BT.601 weights."""
    return 0.299 * arr[:,:,0] + 0.587 * arr[:,:,1] + 0.114 * arr[:,:,2]


def _fft_artifact_score(gray: np.ndarray) -> float:
    """
    GAN upsampling via transposed convolutions leaves characteristic
    checkerboard artefacts in the Fourier spectrum (Durall 2020).
    Returns 0.0 (natural) → 1.0 (GAN-like).
    """
    fft2 = np.fft.fft2(gray)
    magnitude = np.abs(np.fft.fftshift(fft2))
    log_mag = np.log1p(magnitude)

    h, w = log_mag.shape
    cy, cx = h // 2, w // 2

    # Energy in different radial frequency bands
    y_grid, x_grid = np.ogrid[:h, :w]
    radius = np.sqrt((y_grid - cy)**2 + (x_grid - cx)**2)
    max_r = min(cy, cx)

    low_mask  = radius < max_r * 0.10
    mid_mask  = (radius >= max_r * 0.10) & (radius < max_r * 0.40)
    high_mask = radius >= max_r * 0.40

    e_low  = np.mean(log_mag[low_mask])
    e_mid  = np.mean(log_mag[mid_mask])
    e_high = np.mean(log_mag[high_mask])
    total  = e_low + e_mid + e_high + 1e-9

    # Real images: high-energy at low frequencies, natural roll-off
    # GAN images: unnaturally elevated high-frequency energy
    hf_ratio = e_high / total
    baseline = 0.28    # empirical baseline for real images
    score = max(0.0, min(1.0, (hf_ratio - baseline) / 0.12))
    return float(score)


def _noise_floor_score(arr: np.ndarray) -> float:
    """
    Camera sensor noise follows a Poisson distribution.
    AI images have unrealistically low or structured noise floors.
    """
    gray = _to_gray(arr)

    # Estimate noise via high-pass residual
    pil_gray = Image.fromarray(gray.astype(np.uint8))
    blurred = np.array(pil_gray.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float64)
    noise = gray.astype(np.float64) - blurred

    noise_std = float(np.std(noise))
    noise_skew = float(abs(np.mean(noise**3) / (np.std(noise)**3 + 1e-9)))

    # Very clean image (low noise) → likely AI
    # Natural images: noise_std 2–8; AI: noise_std < 1.5 or > 12 (over-sharpened)
    if noise_std < 1.5 or noise_std > 12.0:
        score = 0.65
    else:
        score = max(0.0, (3.0 - noise_std) / 3.0) * 0.4

    # High skewness of noise → structured (AI)
    score += min(0.3, noise_skew * 0.05)
    return float(min(1.0, score))


def _channel_correlation_score(arr: np.ndarray) -> float:
    """
    Real photographs show specific cross-channel correlations due
    to camera optics.  GAN outputs deviate from these patterns.
    """
    r = arr[:,:,0].flatten().astype(float)
    g = arr[:,:,1].flatten().astype(float)
    b = arr[:,:,2].flatten().astype(float)

    rg = float(np.corrcoef(r, g)[0,1])
    rb = float(np.corrcoef(r, b)[0,1])
    gb = float(np.corrcoef(g, b)[0,1])

    avg_corr = (rg + rb + gb) / 3.0
    # Real photos: avg_corr ≈ 0.90–0.97; AI: outside this range
    deviation = abs(avg_corr - 0.93)
    return float(min(1.0, deviation / 0.10))


def _local_variance_uniformity(gray: np.ndarray) -> float:
    """
    GANs produce regions of artificially uniform texture (over-smooth skin etc.).
    Measure coefficient of variation of local patch variances.
    """
    patch = 16
    h, w = gray.shape
    variances = []
    for i in range(0, h - patch, patch):
        for j in range(0, w - patch, patch):
            block = gray[i:i+patch, j:j+patch]
            variances.append(float(np.var(block)))
    if not variances:
        return 0.5
    cv = np.std(variances) / (np.mean(variances) + 1e-9)
    # Low CoV → uniform texture → more AI-like
    return float(max(0.0, min(1.0, (0.8 - cv) / 0.6)))


def analyze(image_bytes: bytes) -> Dict[str, Any]:
    """
    Analyze image bytes.  Returns confidence (0=human, 1=AI) and details.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        return {"error": f"Could not decode image: {e}", "confidence": 0.5, "label": "INCONCLUSIVE"}

    # Resize to reasonable resolution for speed
    max_side = 512
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    arr = np.array(img, dtype=np.float64)
    gray = _to_gray(arr)

    s_fft    = _fft_artifact_score(gray)
    s_noise  = _noise_floor_score(arr)
    s_corr   = _channel_correlation_score(arr)
    s_local  = _local_variance_uniformity(gray)

    weights  = [0.40, 0.25, 0.20, 0.15]
    confidence = float(np.dot(weights, [s_fft, s_noise, s_corr, s_local]))
    confidence = round(min(0.98, max(0.02, confidence)), 4)

    label = "AI GENERATED" if confidence > 0.60 else \
            "SUSPICIOUS"   if confidence > 0.35 else \
            "LIKELY REAL"

    artifacts = []
    if s_fft > 0.55:
        artifacts.append({"name": "Spectral Checkerboard Artifact", "severity": "HIGH",
            "desc": "Fourier analysis detected elevated high-frequency energy ratios — a signature of GAN transposed-convolution upsampling."})
    if s_noise > 0.55:
        artifacts.append({"name": "Unnatural Noise Floor", "severity": "HIGH",
            "desc": "Camera sensor noise pattern is absent or structured. Real photographs contain Poisson-distributed photon shot noise."})
    if s_corr > 0.55:
        artifacts.append({"name": "Abnormal Channel Correlation", "severity": "MEDIUM",
            "desc": f"RGB channel cross-correlation deviates from the 0.90–0.97 range expected of real optical systems."})
    if s_local > 0.55:
        artifacts.append({"name": "Over-Smooth Texture Regions", "severity": "MEDIUM",
            "desc": "Local patch variance is unnaturally uniform in several regions — GAN generators tend to over-smooth skin and backgrounds."})

    return {
        "confidence": confidence,
        "label": label,
        "artifacts": artifacts,
        "features": {
            "fft_artifact_score": round(s_fft, 4),
            "noise_floor_score": round(s_noise, 4),
            "channel_correlation_score": round(s_corr, 4),
            "texture_uniformity_score": round(s_local, 4),
        },
    }
