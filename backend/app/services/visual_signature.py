from PIL import Image
import numpy as np


def visual_signature(image: Image.Image, size: int = 16) -> np.ndarray:
    """Small visual fingerprint to complement CLIP semantic similarity."""

    thumb = image.resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
    rgb = np.asarray(thumb, dtype=np.float32) / 255.0
    mean = rgb.mean(axis=(0, 1), keepdims=True)
    centered = rgb - mean
    gray = centered.mean(axis=2, keepdims=True)
    features = np.concatenate([centered.reshape(-1), gray.reshape(-1), mean.reshape(-1)])
    norm = float(np.linalg.norm(features))
    if norm == 0:
        return features.astype(np.float32)
    return (features / norm).astype(np.float32)
