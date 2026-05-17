from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LATENTCAM_", env_file=".env", extra="ignore")

    app_name: str = "LatentCam"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://127.0.0.1:3000", "http://localhost:3000"])
    artifact_dir: Path = Path(__file__).resolve().parent / "artifacts"
    max_frame_bytes: int = 10_000_000
    max_frame_dimension: int = 512
    fake_mode: bool = True
    clip_model: str = "ViT-B-16"
    clip_pretrained: str = "laion2b_s34b_b88k"
    clip_crop_count: int = 1
    device: str = "auto"
    session_store_dir: Path = Path(__file__).resolve().parent / "artifacts" / "sessions"
    persist_session_metadata: bool = False
    description_version: str = "v11"
    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "deepseek-r1:14b"
    ollama_chat_url: str = "http://localhost:11434/api/chat"
    ollama_vision_model: str = "gemma4:e4b"
    vision_caption_timeout: float = 75.0
    vision_inspect_timeout: float = 14.0
    pre_generate_descriptions: bool = False
    visual_caption_cache_similarity: float = 0.9975
    visual_caption_cache_limit: int = 32


settings = Settings()
