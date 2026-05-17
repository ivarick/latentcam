from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import base64
from io import BytesIO
import json
import re
import sqlite3
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, ValidationError, field_validator


@dataclass
class SemanticFrameRecord:
    session_id: str
    frame_id: int
    timestamp_ms: float
    xyz: tuple[float, float, float]
    embedding_path: str | None
    image_path: str | None
    image_b64: str | None
    embedding: np.ndarray | None
    top_labels: list[tuple[str, float]]
    nearest_cluster: str
    semantic_speed: float
    previous_frame_id: int | None
    next_frame_id: int | None
    active_query: str
    query_similarity: float | None
    image_bytes: bytes | None = None
    visual_signature: np.ndarray | None = None


class SemanticSessionMemory:
    """Session memory for sampled semantic frames and click inspection."""

    def __init__(self, root_dir: Path, persist_payloads: bool = True, persist_metadata: bool = True) -> None:
        self.root_dir = Path(root_dir)
        self.persist_payloads = persist_payloads
        self.persist_metadata = persist_metadata
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict[int, SemanticFrameRecord]] = {}
        self.last_frame_id: dict[str, int] = {}
        self.next_frame_id: dict[str, int] = {}

    def add_record(
        self,
        session_id: str,
        timestamp_ms: float,
        xyz: tuple[float, float, float],
        top_labels: list[tuple[str, float]],
        nearest_cluster: str,
        semantic_speed: float,
        embedding: np.ndarray | None = None,
        image=None,
        image_bytes: bytes | None = None,
        image_data_url: str | None = None,
        visual_signature: np.ndarray | None = None,
        active_query: str = "",
        query_similarity: float | None = None,
    ) -> SemanticFrameRecord:
        session_id = clean_session_id(session_id)
        frame_id = self.next_frame_id.get(session_id, 1)
        previous_frame_id = self.last_frame_id.get(session_id)
        embedding_path = self._save_embedding(session_id, frame_id, embedding) if self.persist_payloads and embedding is not None else None
        image_path = self._save_image(session_id, frame_id, image) if self.persist_payloads and image is not None else None
        record = SemanticFrameRecord(
            session_id=session_id,
            frame_id=frame_id,
            timestamp_ms=float(timestamp_ms),
            xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            embedding_path=embedding_path,
            image_path=image_path,
            image_b64=data_url_payload(image_data_url),
            embedding=embedding.copy() if embedding is not None else None,
            top_labels=[(str(label), float(score)) for label, score in top_labels],
            nearest_cluster=str(nearest_cluster or (top_labels[0][0] if top_labels else "latent")),
            semantic_speed=float(semantic_speed),
            previous_frame_id=previous_frame_id,
            next_frame_id=None,
            active_query=active_query,
            query_similarity=query_similarity,
            image_bytes=bytes(image_bytes) if image_bytes is not None else None,
            visual_signature=visual_signature.copy() if visual_signature is not None else None,
        )

        self.records.setdefault(session_id, {})[frame_id] = record
        if previous_frame_id is not None:
            previous = self.records[session_id][previous_frame_id]
            previous.next_frame_id = frame_id
            if self.persist_metadata:
                self._persist_record(previous)

        if self.persist_metadata:
            self._persist_record(record)
        self.last_frame_id[session_id] = frame_id
        self.next_frame_id[session_id] = frame_id + 1
        return record

    def get(self, session_id: str, frame_id: int) -> SemanticFrameRecord | None:
        session_id = clean_session_id(session_id)
        record = self.records.get(session_id, {}).get(frame_id)
        if record is not None:
            return record
        if not self.persist_metadata:
            return None
        return self._load_record(session_id, frame_id)

    def previous(self, record: SemanticFrameRecord) -> SemanticFrameRecord | None:
        if record.previous_frame_id is None:
            return None
        return self.get(record.session_id, record.previous_frame_id)

    def next(self, record: SemanticFrameRecord) -> SemanticFrameRecord | None:
        if record.next_frame_id is None:
            return None
        return self.get(record.session_id, record.next_frame_id)

    def _session_dir(self, session_id: str) -> Path:
        path = self.root_dir / clean_session_id(session_id)
        path.mkdir(parents=True, exist_ok=True)
        (path / "embeddings").mkdir(exist_ok=True)
        (path / "frames").mkdir(exist_ok=True)
        return path

    def _db_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "metadata.sqlite"

    def _connect(self, session_id: str) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path(session_id))
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                timestamp_ms REAL NOT NULL,
                x REAL NOT NULL,
                y REAL NOT NULL,
                z REAL NOT NULL,
                embedding_path TEXT,
                image_path TEXT,
                top_labels_json TEXT NOT NULL,
                nearest_cluster TEXT NOT NULL,
                semantic_speed REAL NOT NULL,
                previous_frame_id INTEGER,
                next_frame_id INTEGER,
                active_query TEXT NOT NULL,
                query_similarity REAL,
                created_at REAL NOT NULL
            )
            """
        )
        columns = {row[1] for row in connection.execute("PRAGMA table_info(frames)").fetchall()}
        if "image_path" not in columns:
            connection.execute("ALTER TABLE frames ADD COLUMN image_path TEXT")
        return connection

    def _persist_record(self, record: SemanticFrameRecord) -> None:
        with self._connect(record.session_id) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id, session_id, timestamp_ms, x, y, z, embedding_path, image_path,
                    top_labels_json, nearest_cluster, semantic_speed,
                    previous_frame_id, next_frame_id, active_query,
                    query_similarity, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.frame_id,
                    record.session_id,
                    record.timestamp_ms,
                    record.xyz[0],
                    record.xyz[1],
                    record.xyz[2],
                    record.embedding_path,
                    record.image_path,
                    json.dumps(record.top_labels),
                    record.nearest_cluster,
                    record.semantic_speed,
                    record.previous_frame_id,
                    record.next_frame_id,
                    record.active_query,
                    record.query_similarity,
                    time.time(),
                ),
            )

    def _load_record(self, session_id: str, frame_id: int) -> SemanticFrameRecord | None:
        db_path = self._db_path(session_id)
        if not db_path.exists():
            return None
        with self._connect(session_id) as connection:
            row = connection.execute(
                """
                SELECT session_id, frame_id, timestamp_ms, x, y, z, embedding_path,
                       image_path, top_labels_json, nearest_cluster, semantic_speed,
                       previous_frame_id, next_frame_id, active_query, query_similarity
                FROM frames WHERE frame_id = ?
                """,
                (frame_id,),
            ).fetchone()
        if row is None:
            return None
        embedding = None
        embedding_path = row[6]
        if embedding_path and Path(embedding_path).exists():
            embedding = np.load(embedding_path).astype(np.float32)
        record = SemanticFrameRecord(
            session_id=row[0],
            frame_id=int(row[1]),
            timestamp_ms=float(row[2]),
            xyz=(float(row[3]), float(row[4]), float(row[5])),
            embedding_path=embedding_path,
            image_path=row[7],
            image_b64=None,
            embedding=embedding,
            top_labels=[(str(label), float(score)) for label, score in json.loads(row[8])],
            nearest_cluster=str(row[9]),
            semantic_speed=float(row[10]),
            previous_frame_id=row[11],
            next_frame_id=row[12],
            active_query=str(row[13] or ""),
            query_similarity=row[14],
            image_bytes=None,
            visual_signature=None,
        )
        self.records.setdefault(session_id, {})[record.frame_id] = record
        return record

    def _save_embedding(self, session_id: str, frame_id: int, embedding: np.ndarray) -> str:
        path = self._session_dir(session_id) / "embeddings" / f"frame_{frame_id:06d}.npy"
        np.save(path, embedding.astype(np.float32))
        return str(path)

    def _save_image(self, session_id: str, frame_id: int, image) -> str:
        path = self._session_dir(session_id) / "frames" / f"frame_{frame_id:06d}.jpg"
        copy = image.copy()
        copy.thumbnail((448, 448))
        copy.save(path, format="JPEG", quality=82, optimize=True)
        return str(path)


class DescriptionCache:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "description_cache.sqlite"
        self._ensure_schema()

    def get(self, session_id: str, frame_id: int, version: str) -> dict[str, object] | None:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT payload_json FROM descriptions WHERE session_id = ? AND frame_id = ? AND version = ?",
                (clean_session_id(session_id), frame_id, version),
            ).fetchone()
        return None if row is None else json.loads(row[0])

    def set(self, session_id: str, frame_id: int, version: str, payload: dict[str, object]) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO descriptions (
                    session_id, frame_id, version, payload_json, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_session_id(session_id),
                    frame_id,
                    version,
                    json.dumps(payload),
                    str(payload.get("source", "")),
                    time.time(),
                ),
            )

    def _ensure_schema(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS descriptions (
                    session_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (session_id, frame_id, version)
                )
                """
            )


class ImportanceDetector:
    def __init__(self, speed_threshold: float = 0.18, query_threshold: float = 0.30) -> None:
        self.speed_threshold = speed_threshold
        self.query_threshold = query_threshold

    def is_important(self, record: SemanticFrameRecord, previous: SemanticFrameRecord | None = None) -> bool:
        if record.semantic_speed > self.speed_threshold:
            return True
        if record.query_similarity is not None and record.query_similarity > self.query_threshold:
            return True
        return previous is not None and previous.nearest_cluster != record.nearest_cluster


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url: str, model: str, timeout_seconds: float = 45.0) -> None:
        self.url = url
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": 220},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(self.url, json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc

        try:
            raw = response.json()["response"]
            parsed = json.loads(raw)
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise OllamaError("Ollama did not return valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama JSON response was not an object.")
        return parsed


class OllamaVisionClient:
    def __init__(self, url: str, model: str, timeout_seconds: float = 60.0) -> None:
        self.url = url
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def describe_image_json(self, image_path: str, prompt: str) -> dict[str, Any]:
        path = Path(image_path)
        if not path.exists():
            raise OllamaError(f"Image not found: {image_path}")
        return await self.describe_image_b64_json(base64.b64encode(path.read_bytes()).decode("ascii"), prompt)

    async def describe_image_b64_json(self, image_b64: str, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": "30m",
            "options": {"temperature": 0.03, "num_ctx": 512, "num_predict": 110},
        }
        raw = await self._post_chat_payload(payload)
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise OllamaError("Ollama vision model did not return valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama vision JSON response was not an object.")
        return parsed

    async def _post_chat_payload(self, payload: dict[str, Any]) -> str:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                return await self._post_chat_once(client, payload)
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:240] if exc.response is not None else str(exc)
            if "memory layout cannot be allocated" in detail.lower():
                return await self._recover_and_retry(payload)
            raise OllamaError(detail) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc

    async def _post_chat_once(self, client: httpx.AsyncClient, payload: dict[str, Any]) -> str:
        response = await client.post(self.url, json=payload)
        response.raise_for_status()
        try:
            raw = response.json()["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise OllamaError("Ollama vision model did not return a chat message.") from exc
        return raw

    async def _recover_and_retry(self, payload: dict[str, Any]) -> str:
        unload_url = self.url.rsplit("/", 1)[0] + "/generate"
        unload_payload = {"model": self.model, "prompt": "", "stream": False, "keep_alive": 0}
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                await client.post(unload_url, json=unload_payload)
        except httpx.HTTPError:
            pass
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                return await self._post_chat_once(client, payload)
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:240] if exc.response is not None else str(exc)
            raise OllamaError(detail) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc


class VisionSceneObservation(BaseModel):
    title: str = Field(max_length=70)
    visual_summary: str = Field(max_length=220)
    visible_objects: list[str] = Field(default_factory=list, max_length=6)
    spatial_relation: str = Field(default="", max_length=120)
    uncertainty: str = Field(default="", max_length=160)

    @field_validator("title", "visual_summary", "spatial_relation", "uncertainty")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return " ".join(value.strip().split())

    @field_validator("visible_objects")
    @classmethod
    def clean_objects(cls, value: list[str]) -> list[str]:
        cleaned = []
        for item in value:
            text = str(item).strip().lower().replace("_", " ")
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned[:6]


class SceneDescription(BaseModel):
    title: str = Field(max_length=60)
    description: str = Field(max_length=180)
    transition: str = Field(max_length=140)
    confidence_note: str = Field(max_length=160)
    semantic_tags: list[str] = Field(max_length=5)

    @field_validator("title", "description", "transition", "confidence_note")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return " ".join(value.strip().split())

    @field_validator("semantic_tags")
    @classmethod
    def clean_tags(cls, value: list[str]) -> list[str]:
        cleaned = []
        for tag in value:
            text = str(tag).strip().replace("_", " ")
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned[:5]


class SceneDescriptor:
    def template_description(
        self,
        record: SemanticFrameRecord,
        previous: SemanticFrameRecord | None = None,
        next_record: SemanticFrameRecord | None = None,
    ) -> SceneDescription:
        current = label_names(record.top_labels, limit=3)
        previous_labels = label_names(previous.top_labels, limit=2) if previous else []
        transition = transition_text(previous_labels, current)
        if next_record is not None and next_record.nearest_cluster != record.nearest_cluster:
            transition = f"{transition} It later moved toward {join_labels(label_names(next_record.top_labels, limit=2))}."
        return SceneDescription(
            title="Reading scene memory",
            description="Inspecting the selected moment with the local vision system.",
            transition=fit_text(transition, 140),
            confidence_note="This is based on semantic metadata, not direct visual captioning.",
            semantic_tags=current,
        )

    def metadata_fallback_description(
        self,
        record: SemanticFrameRecord,
        previous: SemanticFrameRecord | None = None,
        next_record: SemanticFrameRecord | None = None,
    ) -> SceneDescription:
        current = label_names(record.top_labels, limit=3)
        previous_labels = label_names(previous.top_labels, limit=2) if previous else []
        title = f"{join_labels(current[:2], slash=True).title()} Moment" if current else "Selected Moment"
        description = (
            f"The saved visual read did not finish, but this point stayed closest to {join_labels(current)}."
            if current
            else "The saved visual read did not finish, but this point is still part of the selected trail."
        )
        return SceneDescription(
            title=fit_text(title, 60),
            description=fit_text(description, 180),
            transition=fit_text(transition_text(previous_labels, current), 140),
            confidence_note="Fallback from semantic memory because the local vision caption did not complete.",
            semantic_tags=current,
        )

    def description_from_observation(
        self,
        record: SemanticFrameRecord,
        previous: SemanticFrameRecord | None,
        next_record: SemanticFrameRecord | None,
        observation: VisionSceneObservation,
    ) -> SceneDescription:
        current = label_names(record.top_labels, limit=3)
        transition = transition_text(label_names(previous.top_labels, limit=2) if previous else [], current)
        if next_record is not None and next_record.nearest_cluster != record.nearest_cluster:
            transition = f"{transition} It later moved toward {join_labels(label_names(next_record.top_labels, limit=2))}."
        summary = observation.visual_summary
        return SceneDescription(
            title=fit_text(scene_title(observation), 60),
            description=fit_text(summary, 180),
            transition=fit_text(transition, 140),
            confidence_note=fit_text(observation.uncertainty or "Generated from the selected stored frame.", 160),
            semantic_tags=(observation.visible_objects or current)[:5],
        )

    def message(self, description: SceneDescription, record: SemanticFrameRecord, source: str, status: str) -> dict[str, object]:
        return {
            "type": "scene_description",
            "source": source,
            "status": status,
            "session_id": record.session_id,
            "frame_id": record.frame_id,
            "timestamp_ms": record.timestamp_ms,
            "title": description.title,
            "description": description.description,
            "transition": description.transition,
            "confidence_note": description.confidence_note,
            "semantic_tags": description.semantic_tags,
            "semantic_speed": record.semantic_speed,
            "preview_image": frame_preview_data_url(record),
        }

    async def deepseek_description(
        self,
        record: SemanticFrameRecord,
        previous: SemanticFrameRecord | None,
        next_record: SemanticFrameRecord | None,
        ollama: OllamaClient,
        observation: VisionSceneObservation | None = None,
    ) -> SceneDescription:
        try:
            return SceneDescription.model_validate(await ollama.generate_json(self.build_prompt(record, previous, next_record, observation)))
        except (OllamaError, ValidationError) as exc:
            raise SceneDescriptionError(str(exc)) from exc

    async def vision_observation(self, record: SemanticFrameRecord, vision: OllamaVisionClient) -> VisionSceneObservation:
        try:
            if record.image_bytes:
                raw = await vision.describe_image_b64_json(
                    compact_image_b64(record.image_bytes),
                    self.build_vision_prompt(record),
                )
            elif record.image_b64:
                raw = await vision.describe_image_b64_json(compact_image_b64(base64.b64decode(record.image_b64)), self.build_vision_prompt(record))
            elif record.image_path:
                raw = await vision.describe_image_b64_json(compact_image_b64(Path(record.image_path).read_bytes()), self.build_vision_prompt(record))
            else:
                raise SceneDescriptionError("Selected frame image was not stored.")
            return VisionSceneObservation.model_validate(raw)
        except Exception as exc:
            raise SceneDescriptionError(str(exc)) from exc

    def build_prompt(
        self,
        record: SemanticFrameRecord,
        previous: SemanticFrameRecord | None,
        next_record: SemanticFrameRecord | None,
        observation: VisionSceneObservation | None = None,
    ) -> str:
        vision_block = (
            f"""Vision model observation:
title: {observation.title}
summary: {observation.visual_summary}
visible objects: {", ".join(observation.visible_objects) or "none"}
spatial relation: {observation.spatial_relation or "none"}
uncertainty: {observation.uncertainty}
"""
            if observation is not None
            else "Vision model observation: unavailable\n"
        )
        return f"""You are generating a short text popup for a live semantic webcam visualization.
Use the vision model observation when available. Use semantic signals only as supporting context.
Do not invent details beyond the observation and semantic context. Use cautious wording like "appears", "likely", or "close to".
Do not mention embeddings, CLIP, UMAP, vector space, or model internals.
Do not explain your reasoning. Return JSON only.
Keep the title under 60 characters, description under 180 characters, transition under 140 characters, confidence_note under 160 characters.

{vision_block}
Current point:
timestamp_seconds: {record.timestamp_ms / 1000:.1f}
top labels:
{label_lines(record.top_labels)}
Previous point top labels:
{label_lines(previous.top_labels) if previous else "- none"}
Next point top labels:
{label_lines(next_record.top_labels) if next_record else "- none"}
semantic_speed: {record.semantic_speed:.3f}
nearest_cluster: {record.nearest_cluster}
active_query: {record.active_query or "none"}
query_similarity: {"none" if record.query_similarity is None else f"{record.query_similarity:.3f}"}

Return strict JSON with exactly:
{{
  "title": "...",
  "description": "...",
  "transition": "...",
  "confidence_note": "...",
  "semantic_tags": ["..."]
}}"""

    def build_vision_prompt(self, record: SemanticFrameRecord) -> str:
        tags = ", ".join(label_names(record.top_labels, limit=4)) or "none"
        return f"""Look at the camera image. Return minified JSON only.
Describe visible pixels with concrete nouns. No reasoning, brands, identity, or guesses.
Use hints only if they match the image: {tags}
Keep title 2-5 words, visual_summary under 16 words, spatial_relation under 6 words.
JSON keys exactly: title, visual_summary, visible_objects, spatial_relation, uncertainty.
Example: {{"title":"Phone on desk","visual_summary":"A phone sits close to the camera beside a desk.","visible_objects":["phone","desk"],"spatial_relation":"near camera","uncertainty":""}}"""


class SceneDescriptionError(RuntimeError):
    pass


def clean_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_id.strip())
    return cleaned[:80] or "session"


def data_url_payload(data_url: str | None) -> str | None:
    if not data_url or "," not in data_url:
        return None
    header, payload = data_url.split(",", 1)
    return payload if ";base64" in header else None


def label_names(labels: list[tuple[str, float]], limit: int = 3) -> list[str]:
    return [label.replace("_", " ") for label, _ in labels[:limit]]


def join_labels(labels: list[str], slash: bool = False) -> str:
    if not labels:
        return "latent"
    return (" / " if slash else ", ").join(labels)


def transition_text(previous: list[str], current: list[str]) -> str:
    if previous and current:
        return f"The scene shifted from {join_labels(previous, slash=True)} toward {join_labels(current, slash=True)}."
    if current:
        return f"The selected point is close to {join_labels(current, slash=True)}."
    return "The selected point is part of the live semantic trail."


def label_lines(labels: list[tuple[str, float]]) -> str:
    if not labels:
        return "- none"
    return "\n".join(f"- {label.replace('_', ' ')}: {score:.3f}" for label, score in labels[:5])


def fit_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def scene_title(observation: VisionSceneObservation) -> str:
    title = observation.title.strip()
    generic = {
        "scene",
        "view",
        "camera view",
        "dark scene",
        "unclear scene",
        "low light scene",
        "image",
        "frame",
        "ar memory popup",
        "memory popup",
        "ar popup",
        "phone overlay",
    }
    if title.lower() not in generic:
        return title
    objects = [item for item in observation.visible_objects if item and item not in {"scene", "view", "image", "frame"}]
    if objects:
        return " and ".join(objects[:2]).title()
    return title or "Selected Moment"


def normalize_spatial_relation(value: str) -> str:
    text = " ".join((value or "").strip().split())
    if not text:
        return ""
    lowered = text.lower()
    if lowered == "centered":
        return "centered in frame."
    if lowered in {"left", "right", "top", "bottom"}:
        return f"positioned toward the {lowered} side of the frame."
    if lowered.endswith("."):
        return text
    return text


def compact_image_b64(raw: bytes, max_side: int = 256, quality: int = 60) -> str:
    image = Image.open(BytesIO(raw))
    image.load()
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    out = BytesIO()
    image.save(out, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(out.getvalue()).decode("ascii")


def frame_preview_data_url(record: SemanticFrameRecord, max_side: int = 176, quality: int = 58) -> str | None:
    try:
        if record.image_bytes:
            raw = record.image_bytes
        elif record.image_b64:
            raw = base64.b64decode(record.image_b64)
        elif record.image_path and Path(record.image_path).exists():
            raw = Path(record.image_path).read_bytes()
        else:
            return None
        image = Image.open(BytesIO(raw))
        image.load()
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        out = BytesIO()
        image.save(out, format="JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")
    except Exception:
        return None
