from pathlib import Path
import joblib
import numpy as np


class SemanticProjector:
    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing UMAP model: {model_path}")
        self.umap_model = joblib.load(model_path)

    def project(self, embedding: np.ndarray) -> np.ndarray:
        vector = embedding.astype(np.float32).reshape(1, -1)
        return self.umap_model.transform(vector)[0].astype(float)
