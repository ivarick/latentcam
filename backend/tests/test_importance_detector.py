from app.services.inspector import ImportanceDetector, SemanticFrameRecord


def make_record(**overrides) -> SemanticFrameRecord:
    values = {
        "session_id": "session_001",
        "frame_id": 1,
        "timestamp_ms": 100.0,
        "xyz": (0.0, 0.0, 0.0),
        "embedding_path": None,
        "image_path": None,
        "image_b64": None,
        "embedding": None,
        "top_labels": [("phone", 0.4)],
        "nearest_cluster": "phone",
        "semantic_speed": 0.0,
        "previous_frame_id": None,
        "next_frame_id": None,
        "active_query": "",
        "query_similarity": None,
    }
    values.update(overrides)
    return SemanticFrameRecord(**values)


def test_importance_detector_flags_speed_query_and_cluster_change() -> None:
    detector = ImportanceDetector()

    assert detector.is_important(make_record(semantic_speed=0.2))
    assert detector.is_important(make_record(query_similarity=0.31))
    assert detector.is_important(make_record(nearest_cluster="desk"), make_record(nearest_cluster="phone"))
    assert not detector.is_important(make_record(semantic_speed=0.02), make_record(nearest_cluster="phone"))
