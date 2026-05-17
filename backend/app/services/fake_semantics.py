import math
from app.services.label_colors import LABELS


class FakeSemanticEngine:
    """Deterministic semantic stream used before CLIP/UMAP artifacts exist."""

    def next_point(self, timestamp: float, active_query: str = "") -> dict[str, object]:
        t = timestamp / 1000.0
        radius = 3.4 + math.sin(t * 0.71) * 0.6
        x = math.cos(t * 1.1) * radius
        y = math.sin(t * 1.7) * 1.55
        z = math.sin(t * 1.1) * radius
        label_index = int(abs(math.atan2(z, x) / (math.pi * 2)) * len(LABELS)) % len(LABELS)
        label = LABELS[label_index]
        score = 0.28 + abs(math.sin(t * 1.4)) * 0.38
        speed = abs(math.sin(t * 2.2)) * 0.34

        return {
            "type": "latent_point",
            "x": x,
            "y": y,
            "z": z,
            "label": label,
            "score": score,
            "top_labels": [
                [label, score],
                [LABELS[(label_index + 1) % len(LABELS)], max(score - 0.12, 0.05)],
                [LABELS[(label_index + 2) % len(LABELS)], max(score - 0.2, 0.03)],
            ],
            "nearest_cluster": label,
            "semantic_speed": speed,
            "timestamp": timestamp,
            "query_similarity": self._query_similarity(active_query, label, t),
        }

    def query(self, query: str) -> dict[str, object]:
        if not query:
            return {
                "type": "query_result",
                "query": "",
                "x": 0,
                "y": 0,
                "z": 0,
                "live_similarity": None,
            }

        seed = sum(ord(char) for char in query)
        angle = (seed % 360) * math.pi / 180
        return {
            "type": "query_result",
            "query": query,
            "x": math.cos(angle) * 2.4,
            "y": math.sin(angle * 1.7) * 1.4,
            "z": math.sin(angle) * 2.4,
            "live_similarity": None,
        }

    def _query_similarity(self, query: str, label: str, t: float) -> float | None:
        if not query:
            return None
        direct_match = query.lower().replace(" ", "_") in label
        base = 0.52 if direct_match else 0.22
        return min(0.92, base + abs(math.sin(t * 0.8)) * 0.22)
