from app.services.inspector import DescriptionCache


def test_description_cache_returns_cached_payload(tmp_path) -> None:
    cache = DescriptionCache(tmp_path)
    payload = {
        "type": "scene_description",
        "source": "deepseek",
        "status": "final",
        "session_id": "session_001",
        "frame_id": 7,
        "title": "Phone appears nearby",
    }

    cache.set("session_001", 7, "v1", payload)

    assert cache.get("session_001", 7, "v1") == payload
    assert cache.get("session_001", 8, "v1") is None
