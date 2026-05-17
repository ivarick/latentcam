import numpy as np

from app.services.semantic_speed import SemanticSpeedTracker


def test_semantic_speed_is_zero_for_first_embedding() -> None:
    tracker = SemanticSpeedTracker()
    assert tracker.update(np.array([1.0, 0.0], dtype=np.float32)) == 0.0


def test_semantic_speed_increases_for_orthogonal_embedding() -> None:
    tracker = SemanticSpeedTracker(alpha=1.0)
    tracker.update(np.array([1.0, 0.0], dtype=np.float32))
    assert tracker.update(np.array([0.0, 1.0], dtype=np.float32)) == 1.0
