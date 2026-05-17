from pydantic import BaseModel, Field


class FrameMessage(BaseModel):
    type: str = Field(default="frame", pattern="^frame$")
    session_id: str | None = None
    frame: str | None = None
    timestamp: float | None = None
    timestamp_ms: float | None = None


class QueryMessage(BaseModel):
    type: str = Field(default="query", pattern="^(query|set_query)$")
    session_id: str | None = None
    query: str = ""


class InspectPointMessage(BaseModel):
    type: str = Field(default="inspect_point", pattern="^inspect_point$")
    session_id: str
    frame_id: int


class EmbeddingPointMessage(BaseModel):
    type: str = "latent_point"
    session_id: str | None = None
    frame_id: int | None = None
    timestamp_ms: float | None = None
    x: float
    y: float
    z: float
    label: str
    score: float
    top_labels: list[tuple[str, float]]
    nearest_cluster: str | None = None
    semantic_speed: float
    timestamp: float
    latency_ms: float
    query_similarity: float | None = None


class QueryResultMessage(BaseModel):
    type: str = "query_result"
    query: str
    x: float
    y: float
    z: float
    live_similarity: float | None = None
