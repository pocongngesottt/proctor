"""Shared Face Recognition pipeline: RetinaFace detection + ArcFace embedding."""
from __future__ import annotations

from typing import Any
import numpy as np
from deepface import DeepFace

MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "retinaface"


def extract_embedding(frame_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract one face embedding from a BGR frame.

    Raises ValueError or a DeepFace exception if no usable face is detected.
    The caller should record that condition separately from identity mismatch.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Frame kosong atau tidak valid.")

    results = DeepFace.represent(
        img_path=frame_bgr,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=True,
        align=True,
        normalization="ArcFace",
        l2_normalize=True,
        max_faces=1,
    )

    if not results:
        raise ValueError("Wajah tidak terdeteksi.")

    embedding = np.asarray(results[0]["embedding"], dtype=np.float32)
    if embedding.ndim != 1 or not np.all(np.isfinite(embedding)):
        raise ValueError("Embedding wajah tidak valid.")

    metadata = {
        "facial_area": results[0].get("facial_area", {}),
        "face_confidence": results[0].get("face_confidence"),
    }
    return embedding, metadata


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity in [-1, 1], guarding against zero vectors."""
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Dimensi embedding berbeda: {a.shape} vs {b.shape}")

    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-12:
        raise ValueError("Embedding memiliki norma nol.")

    score = float(np.dot(a, b) / denominator)
    return max(-1.0, min(1.0, score))
