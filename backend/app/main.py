from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.health import router as health_router
from app.routes.live import get_gpu_engine, warm_vision_model_background
from app.routes.live import router as live_router


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(live_router)

    @app.middleware("http")
    async def disable_phone_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/phone"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    phone_web_dir = Path(__file__).resolve().parents[2] / "phone-web"
    if phone_web_dir.exists():
        app.mount("/phone", StaticFiles(directory=phone_web_dir, html=True), name="phone")

        @app.get("/")
        def phone_redirect() -> RedirectResponse:
            return RedirectResponse("/phone/")

    @app.on_event("startup")
    async def warm_gpu_model() -> None:
        if not settings.fake_mode:
            get_gpu_engine()
            warm_vision_model_background()

    return app


app = create_app()
