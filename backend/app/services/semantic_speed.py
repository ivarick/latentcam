import numpy as np


class SemanticSpeedTracker:
    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self.previous_embedding: np.ndarray | None = None
        self.smoothed_speed = 0.0

    def update(self, embedding: np.ndarray) -> float:
        vector = embedding.astype(np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if norm == 0:
            current_speed = 0.0
        else:
            vector = vector / norm
            if self.previous_embedding is None:
                current_speed = 0.0
            else:
                current_speed = float(1 - np.clip(np.dot(vector, self.previous_embedding), -1, 1))
            self.previous_embedding = vector

        self.smoothed_speed = self.alpha * current_speed + (1 - self.alpha) * self.smoothed_speed
        return self.smoothed_speed

    def fake_speed(self, raw_speed: float) -> float:
        self.smoothed_speed = self.alpha * raw_speed + (1 - self.alpha) * self.smoothed_speed
        return self.smoothed_speed
