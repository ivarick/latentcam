from functools import lru_cache
import numpy as np

from app.services.clip_embedder import ClipEmbedder
from app.services.semantic_projector import SemanticProjector


class TextQueryService:
    def __init__(self, embedder: ClipEmbedder, projector: SemanticProjector) -> None:
        self.embedder = embedder
        self.projector = projector

    @lru_cache(maxsize=128)
    def encode_project(self, query: str) -> dict[str, object]:
        embedding = self.embedder.embed_text(query)
        x, y, z = self.projector.project(embedding)
        return {
            "type": "query_result",
            "query": query,
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "live_similarity": None,
        }

    def similarity(self, query: str, image_embedding: np.ndarray) -> float:
        text_embedding = self.embedder.embed_text(query)
        image = image_embedding / max(float(np.linalg.norm(image_embedding)), 1e-8)
        text = text_embedding / max(float(np.linalg.norm(text_embedding)), 1e-8)
        return float(np.dot(image, text))
