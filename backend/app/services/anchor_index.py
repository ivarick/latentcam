from collections import defaultdict
from pathlib import Path
import json
import numpy as np


class AnchorIndex:
    def __init__(self, embeddings_path: Path, labels_path: Path) -> None:
        if not embeddings_path.exists():
            raise FileNotFoundError(f"Missing anchor embeddings: {embeddings_path}")
        if not labels_path.exists():
            raise FileNotFoundError(f"Missing anchor labels: {labels_path}")

        self.embeddings = np.load(embeddings_path).astype(np.float32)
        with labels_path.open("r", encoding="utf-8") as handle:
            self.labels = json.load(handle)

        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.maximum(norms, 1e-8)

    def search(self, embedding: np.ndarray, k: int = 10) -> dict[str, object]:
        vector = embedding.astype(np.float32).reshape(-1)
        vector = vector / max(float(np.linalg.norm(vector)), 1e-8)
        similarities = self.embeddings @ vector
        top_indices = np.argsort(similarities)[-k:][::-1]

        weighted: dict[str, float] = defaultdict(float)
        for index in top_indices:
            weighted[self.labels[int(index)]] += float(similarities[int(index)])

        top_labels = sorted(weighted.items(), key=lambda item: item[1], reverse=True)
        total = sum(max(score, 0) for _, score in top_labels) or 1.0
        normalized = [(label, score / total) for label, score in top_labels]

        return {
            "label": normalized[0][0],
            "score": float(similarities[int(top_indices[0])]),
            "top_labels": normalized[:3],
        }
