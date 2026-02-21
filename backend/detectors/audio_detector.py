"""
DeepDetect — Audio Detection Module
Uses MFCC, spectral, and pitch features to detect AI voice synthesis.
Requires: librosa, soundfile, numpy
"""
import io
import numpy as np
from typing import Dict, Any

try:
    import librosa
    import soundfile as sf
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


def _load_audio(audio_bytes: bytes):
    try:
        audio, sr = sf.read(io.BytesIO(audio_bytes))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio.astype(np.float32), sr
    except Exception:
        import wave, struct
        try:
            buf = io.BytesIO(audio_bytes)
            with wave.open(buf) as wf:
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return audio, sr
        except Exception as e:
            raise ValueError(f"Unsupported audio format: {e}")


def analyze(audio_bytes: bytes) -> Dict[str, Any]:
    if not AUDIO_AVAILABLE:
        return {"error": "librosa not installed", "confidence": 0.5, "label": "INCONCLUSIVE"}

    try:
        audio, sr = _load_audio(audio_bytes)
    except Exception as e:
        return {"error": str(e), "confidence": 0.5, "label": "INCONCLUSIVE"}

    duration = len(audio) / sr
    if duration < 0.5:
        return {"confidence": 0.5, "label": "INCONCLUSIVE", "reason": "Audio too short",
                "features": {}, "artifacts": []}

    results = {}

    # 1. MFCC features — voice clones have unusually consistent MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfccs)
    mfcc_temporal_var = float(np.mean(np.var(mfccs, axis=1)))
    mfcc_delta_energy = float(np.mean(np.abs(mfcc_delta)))
    results["mfcc_temporal_variance"] = mfcc_temporal_var
    # Low MFCC variance → synthesised, unnaturally consistent speech
    s_mfcc = max(0.0, min(1.0, (60.0 - mfcc_temporal_var) / 50.0))

    # 2. Spectral features
    sc = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    sr_feat = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)[0]
    sb = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]

    sc_var = float(np.var(sc))
    results["spectral_centroid_variance"] = sc_var
    # Voice clones have lower spectral centroid variance
    s_spec = max(0.0, min(1.0, (5e6 - sc_var) / 4e6))

    # 3. Pitch analysis (F0) — synthesised voices are too pitch-consistent
    try:
        f0, voiced, _ = librosa.pyin(audio, fmin=75, fmax=600, sr=sr)
        f0_voiced = f0[voiced & ~np.isnan(f0)] if voiced is not None else np.array([])
        if len(f0_voiced) > 20:
            pitch_var = float(np.var(f0_voiced))
            norm_pitch_var = pitch_var / (np.mean(f0_voiced)**2 + 1e-9)
            s_pitch = max(0.0, min(1.0, (0.015 - norm_pitch_var) / 0.013))
        else:
            s_pitch = 0.4
    except Exception:
        s_pitch = 0.4
    results["pitch_variance_score"] = s_pitch

    # 4. Zero-crossing rate variance — TTS has different ZCR patterns
    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    zcr_var = float(np.var(zcr))
    results["zcr_variance"] = zcr_var
    s_zcr = max(0.0, min(1.0, (0.002 - zcr_var) / 0.002))

    # 5. Silence ratio — TTS often has unnaturally clean silence segments
    rms = librosa.feature.rms(y=audio)[0]
    silence_ratio = float(np.mean(rms < 0.01))
    results["silence_ratio"] = silence_ratio
    s_silence = max(0.0, min(1.0, (silence_ratio - 0.15) / 0.25))

    weights = [0.30, 0.20, 0.25, 0.15, 0.10]
    confidence = float(np.dot(weights, [s_mfcc, s_spec, s_pitch, s_zcr, s_silence]))
    confidence = round(min(0.98, max(0.02, confidence)), 4)

    label = "AI SYNTHESISED" if confidence > 0.60 else \
            "SUSPICIOUS"     if confidence > 0.35 else \
            "LIKELY REAL"

    artifacts = []
    if s_mfcc > 0.55:
        artifacts.append({"name": "Uniform MFCC Trajectory", "severity": "HIGH",
            "desc": f"MFCC temporal variance {mfcc_temporal_var:.1f} is unusually low. TTS voices maintain an unnatural consistency across frames."})
    if s_pitch > 0.55:
        artifacts.append({"name": "Abnormally Regular Pitch", "severity": "HIGH",
            "desc": "Fundamental frequency (F0) variance is below natural human speech range. Voice cloners produce overly monotonic intonation."})
    if s_spec > 0.50:
        artifacts.append({"name": "Reduced Spectral Centroid Variance", "severity": "MEDIUM",
            "desc": "Spectral centroid variation is lower than expected for natural speech, suggesting synthetic generation."})
    if s_silence > 0.50:
        artifacts.append({"name": "Unnatural Silence Patterns", "severity": "MEDIUM",
            "desc": "TTS systems insert silence gaps at metrically regular intervals, unlike natural speech breathing patterns."})

    return {
        "confidence": confidence,
        "label": label,
        "artifacts": artifacts,
        "features": results,
    }
