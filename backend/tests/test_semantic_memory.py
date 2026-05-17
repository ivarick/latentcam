import numpy as np

from app.services.inspector import SemanticSessionMemory


def test_semantic_memory_links_previous_and_next(tmp_path) -> None:
    memory = SemanticSessionMemory(tmp_path)
    first = memory.add_record(
        session_id="session_001",
        timestamp_ms=100.0,
        xyz=(1.0, 2.0, 3.0),
        top_labels=[("phone", 0.4)],
        nearest_cluster="phone",
        semantic_speed=0.0,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    second = memory.add_record(
        session_id="session_001",
        timestamp_ms=200.0,
        xyz=(2.0, 3.0, 4.0),
        top_labels=[("desk", 0.3)],
        nearest_cluster="desk",
        semantic_speed=0.22,
        embedding=np.array([0.0, 1.0], dtype=np.float32),
    )

    assert first.previous_frame_id is None
    assert first.next_frame_id == second.frame_id
    assert second.previous_frame_id == first.frame_id
    assert second.next_frame_id is None

    loaded = memory.get("session_001", first.frame_id)
    assert loaded is not None
    assert loaded.embedding is not None
    assert loaded.image_path is None
    assert loaded.image_b64 is None
    assert loaded.next_frame_id == second.frame_id


def test_semantic_memory_can_keep_payloads_in_ram(tmp_path) -> None:
    memory = SemanticSessionMemory(tmp_path, persist_payloads=False)
    record = memory.add_record(
        session_id="session_001",
        timestamp_ms=100.0,
        xyz=(1.0, 2.0, 3.0),
        top_labels=[("phone", 0.4)],
        nearest_cluster="phone",
        semantic_speed=0.0,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        image_data_url="data:image/jpeg;base64,AAAA",
    )

    assert record.embedding is not None
    assert record.embedding_path is None
    assert record.image_path is None
    assert record.image_b64 == "AAAA"
