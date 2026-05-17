import asyncio
import pytest

from app.services.inspector import SceneDescriptionError, SceneDescriptor, SemanticFrameRecord


class FakeOllama:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def generate_json(self, prompt: str):
        self.calls += 1
        assert "Use the vision model observation when available" in prompt
        return self.payload


def make_record(**overrides) -> SemanticFrameRecord:
    values = {
        "session_id": "session_001",
        "frame_id": 1,
        "timestamp_ms": 64200.0,
        "xyz": (0.0, 0.0, 0.0),
        "embedding_path": None,
        "image_path": None,
        "image_b64": None,
        "embedding": None,
        "top_labels": [("phone", 0.36), ("hand", 0.31), ("desk", 0.27)],
        "nearest_cluster": "phone",
        "semantic_speed": 0.23,
        "previous_frame_id": None,
        "next_frame_id": None,
        "active_query": "phone",
        "query_similarity": 0.34,
    }
    values.update(overrides)
    return SemanticFrameRecord(**values)


def test_template_description_is_popup_safe() -> None:
    descriptor = SceneDescriptor()
    message = descriptor.message(
        descriptor.template_description(make_record(), make_record(top_labels=[("face", 0.33), ("room", 0.28)])),
        make_record(),
        source="template",
        status="partial",
    )

    assert message["type"] == "scene_description"
    assert message["source"] == "template"
    assert message["status"] == "partial"
    assert message["title"] == "Reading scene memory"
    assert "local vision system" in message["description"]


def test_deepseek_description_validates_json() -> None:
    descriptor = SceneDescriptor()
    description = asyncio.run(
        descriptor.deepseek_description(
            make_record(),
            None,
            None,
            FakeOllama(
                {
                    "title": "Phone appears near the camera",
                    "description": "The selected moment appears close to phone and hand concepts near a desk setup.",
                    "transition": "The scene shifted from face/room toward phone/hand/desk.",
                    "confidence_note": "This is based on semantic matches rather than direct visual captioning.",
                    "semantic_tags": ["phone", "hand", "desk"],
                }
            ),
        )
    )

    assert description.semantic_tags == ["phone", "hand", "desk"]


def test_deepseek_description_rejects_invalid_json_shape() -> None:
    descriptor = SceneDescriptor()

    with pytest.raises(SceneDescriptionError):
        asyncio.run(descriptor.deepseek_description(make_record(), None, None, FakeOllama({"title": "missing fields"})))
