import asyncio
import base64
import json
import time
from io import BytesIO
from uuid import uuid4

import httpx
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from PIL import Image

from app.config import settings
from app.schemas.messages import FrameMessage, InspectPointMessage, QueryMessage
from app.services.fake_semantics import FakeSemanticEngine
from app.services.gpu_demo_engine import GpuDemoEngine
from app.services.image_codec import ImageDecodeError, decode_data_url, decode_image_bytes
from app.services.inspector import (
    DescriptionCache,
    ImportanceDetector,
    OllamaVisionClient,
    SceneDescription,
    SceneDescriptionError,
    SceneDescriptor,
    SemanticFrameRecord,
    SemanticSessionMemory,
    clean_session_id,
    fit_text,
)
from app.services.scene_memory import SceneMemory
from app.services.semantic_speed import SemanticSpeedTracker
from app.services.visual_signature import visual_signature

router = APIRouter()
gpu_engine: GpuDemoEngine | None = None
vision_warmup_task: asyncio.Task | None = None
vision_warmed_at = 0.0


def get_gpu_engine() -> GpuDemoEngine:
    global gpu_engine
    if gpu_engine is None:
        gpu_engine = GpuDemoEngine()
    return gpu_engine


def warm_vision_model_background() -> None:
    global vision_warmup_task
    if settings.fake_mode:
        return
    if vision_warmed_at and time.perf_counter() - vision_warmed_at < 25 * 60:
        return
    if vision_warmup_task is not None and not vision_warmup_task.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    vision_warmup_task = loop.create_task(warm_vision_model())


async def warm_vision_model() -> None:
    global vision_warmed_at
    image = Image.new("RGB", (16, 16), (24, 24, 24))
    out = BytesIO()
    image.save(out, format="JPEG", quality=60)
    image_b64 = base64.b64encode(out.getvalue()).decode("ascii")
    payload = {
        "model": settings.ollama_vision_model,
        "messages": [
            {
                "role": "user",
                "content": 'Return minified JSON only: {"ok":true}',
                "images": [image_b64],
            }
        ],
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.0, "num_ctx": 512, "num_predict": 8, "num_batch": 1},
    }
    try:
        async with httpx.AsyncClient(timeout=settings.vision_caption_timeout) as client:
            response = await client.post(settings.ollama_chat_url, json=payload)
            response.raise_for_status()
        vision_warmed_at = time.perf_counter()
    except Exception as exc:
        print(f"[LatentCam] gemma4 warmup failed: {exc}")


@router.websocket("/ws/live")
async def live_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    warm_vision_model_background()
    engine = FakeSemanticEngine()
    gpu = None if settings.fake_mode else get_gpu_engine()
    if gpu is not None:
        await websocket.send_json(gpu.anchor_cloud())
    speed_tracker = SemanticSpeedTracker(alpha=0.22)
    scene_memory = SceneMemory()
    semantic_memory = SemanticSessionMemory(
        settings.session_store_dir,
        persist_payloads=False,
        persist_metadata=settings.persist_session_metadata,
    )
    descriptor = SceneDescriptor()
    description_cache = DescriptionCache(settings.session_store_dir)
    vision = OllamaVisionClient(settings.ollama_chat_url, settings.ollama_vision_model, settings.vision_caption_timeout)
    importance_detector = ImportanceDetector()
    active_query = ""
    cached_visual = None
    cached_point: dict[str, object] | None = None
    cached_embedding = None
    default_session_id = clean_session_id(f"session_{int(time.time() * 1000)}_{uuid4().hex[:6]}")
    last_binary_session_id = default_session_id
    send_lock = asyncio.Lock()
    background_tasks: set[asyncio.Task] = set()
    description_jobs: set[tuple[str, int]] = set()
    description_semaphore = asyncio.Semaphore(1)
    last_pregen_at = 0.0
    visual_description_cache: list[tuple[np.ndarray, dict[str, object]]] = []

    async def send_json(message: dict[str, object]) -> None:
        async with send_lock:
            await websocket.send_json(message)

    def track_task(task: asyncio.Task) -> None:
        background_tasks.add(task)
        def done_callback(done: asyncio.Task) -> None:
            background_tasks.discard(done)
            if done.cancelled():
                return
            exc = done.exception()
            if exc is not None:
                print(f"[LatentCam] background task failed: {exc!r}")

        task.add_done_callback(done_callback)

    def fallback_description_message(record: SemanticFrameRecord, source: str = "template_error") -> dict[str, object]:
        previous = semantic_memory.previous(record)
        next_record = semantic_memory.next(record)
        description = descriptor.metadata_fallback_description(record, previous, next_record)
        return descriptor.message(description, record, source=source, status="final")

    def description_from_cached_payload(
        record: SemanticFrameRecord,
        payload: dict[str, object],
        similarity: float,
    ) -> dict[str, object]:
        previous = semantic_memory.previous(record)
        next_record = semantic_memory.next(record)
        template = descriptor.template_description(record, previous, next_record)
        tags = payload.get("semantic_tags")
        if not isinstance(tags, list) or not tags:
            tags = [label for label, _ in record.top_labels[:5]]
        description = SceneDescription(
            title=fit_text(str(payload.get("title") or "Selected visual memory"), 60),
            description=fit_text(str(payload.get("description") or payload.get("visual_summary") or ""), 180),
            transition=template.transition,
            confidence_note=fit_text(f"Reused from a near-identical visual memory ({similarity:.3f}).", 160),
            semantic_tags=[str(tag) for tag in tags[:5]],
        )
        message = descriptor.message(description, record, source="visual_cache", status="final")
        message["visual_cache_similarity"] = round(similarity, 4)
        return message

    def find_visual_description(record: SemanticFrameRecord) -> dict[str, object] | None:
        if record.visual_signature is None or not visual_description_cache:
            return None
        best_payload = None
        best_similarity = -1.0
        for signature, payload in visual_description_cache:
            similarity = float(record.visual_signature @ signature)
            if similarity > best_similarity:
                best_similarity = similarity
                best_payload = payload
        if best_payload is None or best_similarity < settings.visual_caption_cache_similarity:
            return None
        return description_from_cached_payload(record, best_payload, best_similarity)

    def remember_visual_description(record: SemanticFrameRecord, message: dict[str, object]) -> None:
        if record.visual_signature is None or message.get("source") != vision.model:
            return
        visual_description_cache.append((record.visual_signature.copy(), dict(message)))
        while len(visual_description_cache) > settings.visual_caption_cache_limit:
            visual_description_cache.pop(0)

    async def describe_scene(record: SemanticFrameRecord, send_result: bool) -> None:
        job_key = (record.session_id, record.frame_id)
        if job_key in description_jobs:
            if send_result:
                wait_deadline = time.perf_counter() + max(4.0, settings.vision_inspect_timeout)
                while time.perf_counter() < wait_deadline:
                    await asyncio.sleep(0.1)
                    cached = description_cache.get(record.session_id, record.frame_id, settings.description_version)
                    if cached is not None:
                        cached = dict(cached)
                        cached["source"] = "cache"
                        cached["status"] = "final"
                        await send_json(cached)
                        return
                message = fallback_description_message(record)
                await send_json(message)
            return
        cached = description_cache.get(record.session_id, record.frame_id, settings.description_version)
        if cached is not None:
            if send_result:
                cached = dict(cached)
                cached["source"] = "cache"
                cached["status"] = "final"
                await send_json(cached)
            return
        visual_cached = find_visual_description(record)
        if visual_cached is not None:
            description_cache.set(record.session_id, record.frame_id, settings.description_version, visual_cached)
            if send_result:
                await send_json(visual_cached)
            return
        description_jobs.add(job_key)
        previous = semantic_memory.previous(record)
        next_record = semantic_memory.next(record)
        message = fallback_description_message(record)
        describe_started = time.perf_counter()
        try:
            async with description_semaphore:
                try:
                    observation = await asyncio.wait_for(
                        descriptor.vision_observation(record, vision),
                        timeout=max(4.0, settings.vision_inspect_timeout),
                    )
                    description = descriptor.description_from_observation(record, previous, next_record, observation)
                    message = descriptor.message(description, record, source=vision.model, status="final")
                    remember_visual_description(record, message)
                except (asyncio.TimeoutError, SceneDescriptionError) as exc:
                    print(f"[LatentCam] gemma4 caption fallback for {record.session_id}/{record.frame_id}: {exc}")
                    message = fallback_description_message(record)
                description_cache.set(record.session_id, record.frame_id, settings.description_version, message)
        except Exception as exc:
            print(f"[LatentCam] description failed for {record.session_id}/{record.frame_id}: {exc!r}")
            description_cache.set(record.session_id, record.frame_id, settings.description_version, message)
        finally:
            description_jobs.discard(job_key)
        print(
            "[LatentCam] description",
            {
                "frame_id": record.frame_id,
                "source": message.get("source"),
                "elapsed_ms": round((time.perf_counter() - describe_started) * 1000, 1),
                "send_result": send_result,
            },
        )
        if send_result:
            await send_json(message)

    def maybe_pre_generate_description(record: SemanticFrameRecord, point: dict[str, object]) -> None:
        nonlocal last_pregen_at
        if not settings.pre_generate_descriptions:
            return
        now = time.perf_counter()
        if now - last_pregen_at < 1.6 or description_semaphore.locked():
            return
        if description_cache.get(record.session_id, record.frame_id, settings.description_version) is not None:
            return
        stable = bool(point.get("locked")) or float(point.get("semantic_speed") or 0.0) < 0.035
        interesting = bool(point.get("important")) or bool(point.get("anomaly")) or int(point.get("landmark_hits") or 0) in {2, 4}
        if not (stable or interesting):
            return
        last_pregen_at = now
        track_task(asyncio.create_task(describe_scene(record, send_result=False)))

    try:
        while True:
            incoming = await websocket.receive()
            started = time.perf_counter()
            if incoming.get("type") == "websocket.disconnect":
                break
            binary_frame = incoming.get("bytes")

            if binary_frame is not None:
                payload = {"type": "frame_binary"}
                message_type = "frame_binary"
            else:
                raw = incoming.get("text")
                if raw is None:
                    await send_json({"type": "error", "message": "Invalid websocket message."})
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    await send_json({"type": "error", "message": "Invalid JSON message."})
                    continue

                message_type = payload.get("type")

            if message_type == "hello":
                last_binary_session_id = clean_session_id(str(payload.get("session_id") or default_session_id))
                await send_json({"type": "hello", "session_id": last_binary_session_id})
                continue

            if message_type == "ping":
                await send_json({"type": "pong", "session_id": clean_session_id(str(payload.get("session_id") or last_binary_session_id))})
                continue

            if message_type in {"query", "set_query"}:
                query = QueryMessage.model_validate(payload)
                active_query = query.query.strip()
                if settings.fake_mode:
                    await send_json(engine.query(active_query))
                else:
                    await send_json(get_gpu_engine().query(active_query))
                continue

            if message_type == "inspect_point":
                inspect = InspectPointMessage.model_validate(payload)
                record = semantic_memory.get(inspect.session_id, inspect.frame_id)
                if record is None:
                    await send_json(
                        {
                            "type": "error",
                            "message": f"No semantic memory for frame {inspect.frame_id}.",
                            "session_id": inspect.session_id,
                            "frame_id": inspect.frame_id,
                        }
                    )
                    continue

                cached_description = description_cache.get(
                    record.session_id,
                    record.frame_id,
                    settings.description_version,
                )
                if cached_description is not None:
                    cached_description = dict(cached_description)
                    cached_description["source"] = "cache"
                    cached_description["status"] = "final"
                    await send_json(cached_description)
                    continue

                visual_cached = find_visual_description(record)
                if visual_cached is not None:
                    description_cache.set(record.session_id, record.frame_id, settings.description_version, visual_cached)
                    await send_json(visual_cached)
                    continue

                previous = semantic_memory.previous(record)
                next_record = semantic_memory.next(record)
                template = descriptor.template_description(record, previous, next_record)
                await send_json(descriptor.message(template, record, source="template", status="partial"))
                track_task(asyncio.create_task(describe_scene(record, send_result=True)))
                continue

            if message_type not in {"frame", "frame_binary"}:
                await send_json({"type": "error", "message": f"Unsupported message type: {message_type}"})
                continue

            frame = None
            if message_type == "frame":
                frame = FrameMessage.model_validate(payload)
                session_id = clean_session_id(frame.session_id or default_session_id)
                timestamp_ms = (
                    float(frame.timestamp_ms)
                    if frame.timestamp_ms is not None
                    else float(frame.timestamp) if frame.timestamp is not None else time.time() * 1000
                )
                frame_data_url = frame.frame
            else:
                session_id = last_binary_session_id
                timestamp_ms = time.time() * 1000
                frame_data_url = None

            try:
                if binary_frame is not None:
                    image = decode_image_bytes(
                        binary_frame,
                        max_bytes=settings.max_frame_bytes,
                        max_dimension=settings.max_frame_dimension,
                    )
                else:
                    image = (
                        decode_data_url(
                            frame_data_url,
                            max_bytes=settings.max_frame_bytes,
                            max_dimension=settings.max_frame_dimension,
                        )
                        if frame_data_url
                        else None
                    )
            except ImageDecodeError as exc:
                await send_json({"type": "error", "message": str(exc)})
                continue

            embedding = None
            if settings.fake_mode or image is None:
                point = engine.next_point(timestamp_ms, active_query=active_query)
                point["semantic_speed"] = speed_tracker.fake_speed(point["semantic_speed"])
            else:
                visual = visual_signature(image)
                visual_cache_similarity = float((cached_visual @ visual)) if cached_visual is not None else 0.0
                if cached_point is not None and visual_cache_similarity >= 0.9985:
                    point = dict(cached_point)
                    embedding = cached_embedding
                    point["timestamp"] = timestamp_ms
                    point["semantic_speed"] = speed_tracker.fake_speed(0.0)
                    point["inference_ms"] = 0.0
                    point["cache_hit"] = True
                else:
                    infer_started = time.perf_counter()
                    gpu = get_gpu_engine()
                    embedding = gpu.embedder.embed_image(image)
                    infer_ms = (time.perf_counter() - infer_started) * 1000
                    speed = speed_tracker.update(embedding)
                    proposed_point = gpu.project(embedding)
                    memory_info = scene_memory.resolve(embedding, proposed_point, visual=visual)
                    point = gpu.frame_from_embedding(
                        embedding,
                        timestamp_ms,
                        active_query,
                        speed,
                        point_override=memory_info.pop("point"),
                        memory_info=memory_info,
                    )
                    point["inference_ms"] = round(infer_ms, 2)
                    point["cache_hit"] = False
                    cached_visual = visual
                    cached_point = dict(point)
                    cached_embedding = embedding
                point["device"] = get_gpu_engine().embedder.device

            point["type"] = "latent_point"
            point["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            top_labels = normalize_top_labels(point.get("top_labels"))
            if not top_labels:
                label = str(point.get("label") or "latent")
                top_labels = [(label, float(point.get("score") or 0.0))]
                point["top_labels"] = top_labels
            nearest_cluster = str(point.get("nearest_cluster") or top_labels[0][0])
            point["nearest_cluster"] = nearest_cluster
            record = semantic_memory.add_record(
                session_id=session_id,
                timestamp_ms=timestamp_ms,
                xyz=(float(point["x"]), float(point["y"]), float(point["z"])),
                top_labels=top_labels,
                nearest_cluster=nearest_cluster,
                semantic_speed=float(point.get("semantic_speed") or 0.0),
                embedding=embedding,
                image=image,
                image_bytes=binary_frame,
                image_data_url=frame_data_url,
                visual_signature=visual if not settings.fake_mode and image is not None else None,
                active_query=active_query,
                query_similarity=point.get("query_similarity"),
            )
            previous_record = semantic_memory.previous(record)
            point.update(
                {
                    "session_id": record.session_id,
                    "frame_id": record.frame_id,
                    "timestamp": record.timestamp_ms,
                    "timestamp_ms": record.timestamp_ms,
                    "previous_frame_id": record.previous_frame_id,
                    "next_frame_id": record.next_frame_id,
                    "top_labels": record.top_labels,
                }
            )
            point["important"] = importance_detector.is_important(record, previous_record)
            maybe_pre_generate_description(record, point)
            print(
                "[LatentCam] frame",
                {
                    "mode": "fake" if settings.fake_mode else "gpu",
                    "label": point.get("label"),
                    "frame_id": point.get("frame_id"),
                    "latency_ms": point.get("latency_ms"),
                    "inference_ms": point.get("inference_ms"),
                    "device": point.get("device"),
                    "locked": point.get("locked"),
                    "landmarks": point.get("landmark_count"),
                },
            )
            await send_json(point)
    except WebSocketDisconnect:
        for task in background_tasks:
            task.cancel()
        return
    finally:
        for task in background_tasks:
            task.cancel()


def normalize_top_labels(value: object) -> list[tuple[str, float]]:
    if not isinstance(value, list):
        return []
    labels: list[tuple[str, float]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        labels.append((str(item[0]), float(item[1])))
    return labels
