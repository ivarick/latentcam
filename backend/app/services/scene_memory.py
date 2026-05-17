from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass
class SceneLandmark:
    id: int
    embedding: np.ndarray
    exemplars: list[np.ndarray]
    visual: np.ndarray | None
    visual_exemplars: list[np.ndarray]
    point: np.ndarray
    hits: int
    last_seen: int


class SceneMemory:
    """Session-local semantic landmark map.

    CLIP embeddings can move slightly from exposure, autofocus, JPEG noise, and tiny
    camera motion. The landmark map makes the demo behave like a coordinate system:
    once a view is recognized as the same scene, it returns the exact same point.
    """

    def __init__(
        self,
        match_threshold: float = 0.94,
        loose_threshold: float = 0.918,
        max_landmarks: int = 96,
        min_point_distance: float = 1.05,
    ) -> None:
        self.match_threshold = match_threshold
        self.loose_threshold = loose_threshold
        self.max_landmarks = max_landmarks
        self.min_point_distance = min_point_distance
        self.landmarks: list[SceneLandmark] = []
        self.frame_index = 0
        self.next_id = 1
        self.origin: np.ndarray | None = None

    def resolve(
        self,
        embedding: np.ndarray,
        proposed_point: np.ndarray,
        visual: np.ndarray | None = None,
    ) -> dict[str, object]:
        self.frame_index += 1
        vector = self._normalize(embedding)
        visual_vector = self._normalize(visual) if visual is not None else None
        proposed = self._session_point(np.asarray(proposed_point, dtype=np.float32).reshape(3))
        best_similarity: float | None = None
        best_semantic_similarity: float | None = None

        if self.landmarks:
            best, best_similarity, best_semantic_similarity = self._best_match(vector, visual_vector)
            proposed_distance = float(np.linalg.norm(proposed - best.point))

            if best_similarity >= self.match_threshold or (
                best_similarity >= self.loose_threshold and proposed_distance < self.min_point_distance
            ):
                self._reinforce_landmark(best, vector, visual_vector)
                best.hits += 1
                best.last_seen = self.frame_index
                return {
                    "point": best.point.copy(),
                    "landmark_id": best.id,
                    "locked": True,
                    "match_similarity": best_similarity,
                    "semantic_similarity": best_semantic_similarity,
                    "novelty": max(0.0, 1.0 - best_similarity),
                    "anomaly": False,
                    "memory_field": self._memory_field(vector),
                    "landmark_count": len(self.landmarks),
                    "landmark_hits": best.hits,
                }

        point = self._spread_point(proposed, vector)
        landmark = self._add_landmark(vector, point, visual_vector)
        novelty = 1.0 if best_similarity is None else max(0.0, 1.0 - best_similarity)
        return {
            "point": point.copy(),
            "landmark_id": landmark.id,
            "locked": False,
            "match_similarity": best_similarity,
            "semantic_similarity": best_semantic_similarity,
            "novelty": novelty,
            "anomaly": best_similarity is None or best_similarity < self.loose_threshold,
            "memory_field": self._memory_field(vector),
            "landmark_count": len(self.landmarks),
            "landmark_hits": 1,
        }

    def _add_landmark(
        self,
        embedding: np.ndarray,
        point: np.ndarray,
        visual: np.ndarray | None,
    ) -> SceneLandmark:
        if len(self.landmarks) >= self.max_landmarks:
            oldest_index = min(range(len(self.landmarks)), key=lambda index: self.landmarks[index].last_seen)
            self.landmarks.pop(oldest_index)
        landmark = SceneLandmark(
            id=self.next_id,
            embedding=embedding.copy(),
            exemplars=[embedding.copy()],
            visual=visual.copy() if visual is not None else None,
            visual_exemplars=[visual.copy()] if visual is not None else [],
            point=point.astype(np.float32),
            hits=1,
            last_seen=self.frame_index,
        )
        self.next_id += 1
        self.landmarks.append(landmark)
        return landmark

    def _best_match(
        self,
        embedding: np.ndarray,
        visual: np.ndarray | None,
    ) -> tuple[SceneLandmark, float, float]:
        best = self.landmarks[0]
        best_similarity = -1.0
        best_semantic_similarity = -1.0
        for landmark in self.landmarks:
            prototype_similarity = float(np.dot(landmark.embedding, embedding))
            exemplar_similarity = max(float(np.dot(exemplar, embedding)) for exemplar in landmark.exemplars)
            semantic_similarity = max(prototype_similarity, exemplar_similarity)
            visual_similarity = self._visual_similarity(landmark, visual)
            if visual_similarity is None or semantic_similarity >= 0.965:
                similarity = semantic_similarity
            else:
                similarity = semantic_similarity * 0.86 + visual_similarity * 0.14
            if similarity > best_similarity:
                best = landmark
                best_similarity = similarity
                best_semantic_similarity = semantic_similarity
        return best, best_similarity, best_semantic_similarity

    def _reinforce_landmark(
        self,
        landmark: SceneLandmark,
        embedding: np.ndarray,
        visual: np.ndarray | None,
    ) -> None:
        landmark.embedding = self._normalize(landmark.embedding * 0.985 + embedding * 0.015)
        if len(landmark.exemplars) >= 8:
            nearest_exemplar_similarity = 1.0
        else:
            nearest_exemplar_similarity = max(float(np.dot(exemplar, embedding)) for exemplar in landmark.exemplars)
        if nearest_exemplar_similarity < 0.985 and len(landmark.exemplars) < 8:
            landmark.exemplars.append(embedding.copy())
        if visual is None:
            return
        if landmark.visual is None:
            landmark.visual = visual.copy()
            landmark.visual_exemplars = [visual.copy()]
            return
        landmark.visual = self._normalize(landmark.visual * 0.97 + visual * 0.03)
        nearest_visual_similarity = max(float(np.dot(exemplar, visual)) for exemplar in landmark.visual_exemplars)
        if nearest_visual_similarity < 0.965 and len(landmark.visual_exemplars) < 8:
            landmark.visual_exemplars.append(visual.copy())

    def _session_point(self, proposed: np.ndarray) -> np.ndarray:
        if self.origin is None:
            self.origin = proposed.astype(np.float32)
        return np.clip((proposed - self.origin) * 0.92, -5.8, 5.8).astype(np.float32)

    def _spread_point(self, proposed: np.ndarray, embedding: np.ndarray) -> np.ndarray:
        point = proposed.astype(np.float32).copy()
        if not self.landmarks:
            return point

        for _ in range(5):
            closest_distance = min(float(np.linalg.norm(point - landmark.point)) for landmark in self.landmarks)
            if closest_distance >= self.min_point_distance:
                return np.clip(point, -5.8, 5.8)
            fingerprint = np.concatenate([embedding[:64], point * 0.013])
            point += self._fingerprint_direction(fingerprint) * (self.min_point_distance - closest_distance + 0.34)

        return np.clip(point, -5.8, 5.8)

    def _memory_field(self, embedding: np.ndarray, limit: int = 8) -> list[dict[str, float | int]]:
        if not self.landmarks:
            return []
        similarities = np.array(
            [
                max(
                    float(np.dot(landmark.embedding, embedding)),
                    max(float(np.dot(exemplar, embedding)) for exemplar in landmark.exemplars),
                )
                for landmark in self.landmarks
            ]
        )
        top_indices = np.argsort(similarities)[-limit:][::-1]
        field = []
        for index in top_indices:
            similarity = float(similarities[int(index)])
            if similarity < 0.82:
                continue
            landmark = self.landmarks[int(index)]
            field.append(
                {
                    "x": float(landmark.point[0]),
                    "y": float(landmark.point[1]),
                    "z": float(landmark.point[2]),
                    "landmark_id": landmark.id,
                    "similarity": similarity,
                    "hits": landmark.hits,
                }
            )
        return field

    def _visual_similarity(self, landmark: SceneLandmark, visual: np.ndarray | None) -> float | None:
        if visual is None or not landmark.visual_exemplars:
            return None
        prototype_similarity = float(np.dot(landmark.visual, visual)) if landmark.visual is not None else -1.0
        exemplar_similarity = max(float(np.dot(exemplar, visual)) for exemplar in landmark.visual_exemplars)
        return max(prototype_similarity, exemplar_similarity)

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        vector = embedding.astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return vector
        return vector / norm

    @staticmethod
    def _fingerprint_direction(values: np.ndarray) -> np.ndarray:
        digest = hashlib.sha256(np.round(values.astype(np.float32), 3).tobytes()).digest()
        ints = np.frombuffer(digest[:12], dtype=np.uint32).astype(np.float32)
        direction = (ints / np.float32(2**32 - 1)) * 2 - 1
        norm = float(np.linalg.norm(direction))
        if norm == 0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return direction / norm
