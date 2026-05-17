from fastapi import APIRouter

from app.config import settings
from app.routes import live

router = APIRouter()


@router.get("/health")
def health() -> dict[str, object]:
    cuda_available = None
    torch_version = None
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        torch_version = torch.__version__
    except Exception:
        pass

    return {
        "ok": True,
        "app": settings.app_name,
        "fake_mode": settings.fake_mode,
        "clip_loaded": live.gpu_engine is not None,
        "clip_device": getattr(getattr(live.gpu_engine, "embedder", None), "device", None),
        "cuda_available": cuda_available,
        "torch_version": torch_version,
    }
