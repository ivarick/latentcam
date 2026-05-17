from pathlib import Path

import numpy as np

from app.config import settings
from app.services.anchor_index import AnchorIndex
from app.services.clip_embedder import ClipEmbedder
from app.services.label_colors import LABELS
from app.services.semantic_projector import SemanticProjector


SEMANTIC_PROMPTS = [
    "close foreground object with hard edges",
    "open empty background with low detail",
    "bright reflective surface",
    "dark low contrast scene",
    "warm colored material",
    "cool colored material",
    "human skin or body part",
    "flat printed text or paper",
    "electronic glass screen",
    "matte plastic object",
    "metallic object",
    "soft fabric texture",
    "wood or brown surface",
    "green organic texture",
    "round small object",
    "rectangular structured object",
    "thin repeated lines",
    "large vertical plane",
    "floor or table plane",
    "outdoor daylight scene",
    "indoor artificial light",
    "high clutter scene",
    "single centered object",
    "motion blur or unstable frame",
    "near camera object",
    "far background object",
    "transparent or glossy object",
    "high saturation color",
    "low saturation neutral color",
    "fine visual texture",
    "smooth uniform region",
    "diagonal composition",
    "strong shadow boundary",
    "bright white region",
    "deep black region",
    "blue luminous region",
]

AXIS_PROMPTS = [
    (
        [
            "electronic glass screen",
            "rectangular structured object",
            "metallic object",
            "thin repeated lines",
        ],
        [
            "green organic texture",
            "soft fabric texture",
            "human skin or body part",
            "wood or brown surface",
        ],
    ),
    (
        [
            "bright white region",
            "bright reflective surface",
            "outdoor daylight scene",
            "high saturation color",
        ],
        [
            "dark low contrast scene",
            "deep black region",
            "strong shadow boundary",
            "low saturation neutral color",
        ],
    ),
    (
        [
            "close foreground object with hard edges",
            "near camera object",
            "single centered object",
            "round small object",
        ],
        [
            "open empty background with low detail",
            "far background object",
            "large vertical plane",
            "floor or table plane",
        ],
    ),
]

LABEL_PROMPTS = {
    "face": ["a close photo of a human face", "a person facing the camera", "skin and facial features"],
    "hand": ["a close photo of a hand", "fingers holding an object", "a hand near the camera"],
    "phone": ["a smartphone close to the camera", "a person holding a phone", "a phone screen or mobile device"],
    "keyboard": ["a computer keyboard on a desk", "keys with repeated rows", "typing keyboard close view"],
    "monitor": ["a computer monitor or display", "a desktop screen", "a large electronic screen"],
    "desk": ["a desk or table surface", "objects on a work desk", "flat tabletop workspace"],
    "book_or_notebook": ["an open book or notebook", "paper pages on a desk", "a notebook close to camera"],
    "bottle_or_cup": ["a bottle or drinking cup", "a cup on a desk", "a cylindrical container"],
    "chair": ["a chair in a room", "seat or chair back", "office chair"],
    "empty_room": ["an empty indoor room", "plain room background", "walls and room space"],
    "dark_scene": ["a dark low light image", "mostly black camera view", "covered or underexposed camera"],
    "bright_scene": ["a bright well lit image", "bright white light area", "overexposed or daylight scene"],
}


class GpuDemoEngine:
    """OpenCLIP-backed live engine.

    Uses UMAP artifacts when available. If no anchor artifacts exist yet, it builds a
    stable CLIP text-anchor PCA space instead of a random projection.
    """

    def __init__(self) -> None:
        self.embedder = ClipEmbedder(
            settings.clip_model,
            settings.clip_pretrained,
            settings.device,
            crop_count=settings.clip_crop_count,
        )
        self.projector = self._load_projector()
        self.anchor_index = self._load_anchor_index()
        self.text_labels = list(LABELS)
        label_prompts = []
        self.label_prompt_slices: dict[str, slice] = {}
        for label in self.text_labels:
            start = len(label_prompts)
            label_prompts.extend(LABEL_PROMPTS.get(label, [f"a photo of {label.replace('_', ' ')}"]))
            self.label_prompt_slices[label] = slice(start, len(label_prompts))
        self.text_embeddings = self.embedder.embed_texts(label_prompts)
        self.semantic_embeddings = self.embedder.embed_texts(SEMANTIC_PROMPTS)
        self.axis_basis = self._build_axis_basis()
        self.axis_origin, self.axis_scale = self._build_axis_stats()
        self.semantic_points = np.stack([self._project_with_axes(embedding) for embedding in self.semantic_embeddings])
        self.query_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def frame(self, image, timestamp: float, active_query: str, speed: float) -> dict[str, object]:
        embedding = self.embedder.embed_image(image)
        return self.frame_from_embedding(embedding, timestamp, active_query, speed)

    def frame_from_embedding(
        self,
        embedding: np.ndarray,
        timestamp: float,
        active_query: str,
        speed: float,
        point_override: np.ndarray | None = None,
        memory_info: dict[str, object] | None = None,
    ) -> dict[str, object]:
        x, y, z = point_override if point_override is not None else self.project(embedding)
        query_similarity = None
        if active_query:
            query_embedding, _ = self.encode_query(active_query)
            query_similarity = float(np.dot(embedding, query_embedding))

        label_info = self.label(embedding)
        coherence = self.coherence(embedding)
        result = {
            "type": "latent_point",
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "label": label_info["label"],
            "score": label_info["score"],
            "top_labels": label_info["top_labels"],
            "nearest_cluster": label_info["label"],
            "coherence": coherence,
            "semantic_speed": speed,
            "timestamp": timestamp,
            "query_similarity": query_similarity,
        }
        if memory_info:
            result.update(memory_info)
        return result

    def query(self, query: str) -> dict[str, object]:
        if not query:
            return {"type": "query_result", "query": "", "x": 0, "y": 0, "z": 0, "live_similarity": None}

        _, point = self.encode_query(query)
        return {
            "type": "query_result",
            "query": query,
            "x": float(point[0]),
            "y": float(point[1]),
            "z": float(point[2]),
            "live_similarity": None,
        }

    def encode_query(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self.query_cache.get(query)
        if cached:
            return cached
        embedding = self.embedder.embed_text(query)
        point = self.project(embedding)
        self.query_cache[query] = (embedding, point)
        return embedding, point

    def project(self, embedding: np.ndarray) -> np.ndarray:
        if self.projector:
            return self.projector.project(embedding)

        return self._project_with_axes(embedding)

    def _build_axis_basis(self) -> np.ndarray:
        axes = []
        for positive_prompts, negative_prompts in AXIS_PROMPTS:
            positive = self.embedder.embed_texts(positive_prompts).mean(axis=0)
            negative = self.embedder.embed_texts(negative_prompts).mean(axis=0)
            axis = positive - negative
            axis /= max(float(np.linalg.norm(axis)), 1e-8)
            axes.append(axis.astype(np.float32))
        return np.stack(axes, axis=1)

    def _build_axis_stats(self) -> tuple[np.ndarray, np.ndarray]:
        raw = self.semantic_embeddings @ self.axis_basis
        origin = np.median(raw, axis=0).astype(np.float32)
        scale = np.percentile(np.abs(raw - origin), 82, axis=0)
        return origin, np.maximum(scale.astype(np.float32), 0.015)

    def _project_with_axes(self, embedding: np.ndarray) -> np.ndarray:
        raw = embedding @ self.axis_basis
        point = (raw - self.axis_origin) / self.axis_scale * 2.0
        point = np.tanh(point) * 5.8
        return np.round(point, 3).astype(float)

    def coherence(self, embedding: np.ndarray) -> float:
        similarities = self.semantic_embeddings @ embedding
        top = float(np.max(similarities))
        spread = float(np.std(similarities))
        return max(0.0, min(1.0, (top + 0.15) * 0.95 + spread * 1.8))

    def anchor_cloud(self) -> dict[str, object]:
        palette = ["#9deaff", "#fff4a8", "#ff9fae", "#b8ffca", "#c8b7ff", "#ffcf9c"]
        points = []
        for index, point in enumerate(self.semantic_points):
            points.append(
                {
                    "id": f"a{index}",
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "z": float(point[2]),
                    "color": palette[index % len(palette)],
                }
            )
        return {"type": "anchor_cloud", "points": points}

    def label(self, embedding: np.ndarray) -> dict[str, object]:
        if self.anchor_index:
            return self.anchor_index.search(embedding)

        similarities = self.text_embeddings @ embedding
        label_scores = []
        for label in self.text_labels:
            values = similarities[self.label_prompt_slices[label]]
            score = float(values.max() * 0.72 + values.mean() * 0.28)
            label_scores.append((label, score))
        top = sorted(label_scores, key=lambda item: item[1], reverse=True)[:5]
        best_label, best_score = top[0]
        raw = np.array([score for _, score in top], dtype=np.float32)
        raw = (raw - raw.max()) / 0.045
        weights = np.exp(raw)
        weights = weights / max(float(weights.sum()), 1e-8)
        normalized = [(label, float(weight)) for (label, _), weight in zip(top, weights, strict=True)]
        return {
            "label": best_label,
            "score": max(0.0, min(1.0, (best_score + 1) / 2)),
            "top_labels": normalized,
        }

    def _load_projector(self) -> SemanticProjector | None:
        path = Path(settings.artifact_dir) / "umap_model.pkl"
        if not path.exists():
            return None
        return SemanticProjector(path)

    def _load_anchor_index(self) -> AnchorIndex | None:
        embeddings_path = Path(settings.artifact_dir) / "anchor_embeddings.npy"
        labels_path = Path(settings.artifact_dir) / "anchor_labels.json"
        if not embeddings_path.exists() or not labels_path.exists():
            return None
        return AnchorIndex(embeddings_path, labels_path)
