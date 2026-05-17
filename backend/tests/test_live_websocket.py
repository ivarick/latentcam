from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.routes import live
from app.services.inspector import SceneDescription, SceneDescriptor


class FastDescriptor(SceneDescriptor):
    async def deepseek_description(self, record, previous, next_record, ollama, observation=None):
        return SceneDescription(
            title="Phone appears nearby",
            description="The selected point appears close to phone and hand concepts.",
            transition="The scene shifted toward phone/hand.",
            confidence_note="Generated from semantic metadata.",
            semantic_tags=["phone", "hand"],
        )


def test_websocket_frame_then_inspect_point(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(settings, "session_store_dir", tmp_path)
    monkeypatch.setattr(live, "SceneDescriptor", FastDescriptor)

    client = TestClient(app)
    with client.websocket_connect("/ws/live") as websocket:
        websocket.send_json({"type": "frame", "session_id": "session_ws", "timestamp_ms": 100.0})
        point = websocket.receive_json()

        assert point["type"] == "latent_point"
        assert point["session_id"] == "session_ws"
        assert point["frame_id"] == 1
        assert point["top_labels"]
        assert point["nearest_cluster"]

        websocket.send_json({"type": "inspect_point", "session_id": "session_ws", "frame_id": 1})
        first_description = websocket.receive_json()
        final = first_description
        if first_description["status"] == "partial":
            final = websocket.receive_json()

        assert first_description["type"] == "scene_description"
        assert first_description["status"] in {"partial", "final"}
        assert final["type"] == "scene_description"
        assert final["status"] == "final"


def test_websocket_unknown_inspect_point_returns_error(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(settings, "session_store_dir", tmp_path)

    client = TestClient(app)
    with client.websocket_connect("/ws/live") as websocket:
        websocket.send_json({"type": "inspect_point", "session_id": "missing", "frame_id": 404})
        message = websocket.receive_json()

        assert message["type"] == "error"
        assert "No semantic memory" in message["message"]
