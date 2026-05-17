# LatentCam

LatentCam is a phone-based live semantic HUD. The phone browser shows the live camera feed and renders a floating 3D latent-space map. A local PC backend receives sampled frames over WebSocket, runs OpenCLIP on the GPU, stores semantic memory, and uses a local Gemma4 vision model through Ollama to describe tapped memory points.

The current working demo is:

```text
phone browser camera -> FastAPI WebSocket -> RTX GPU OpenCLIP -> latent HUD -> tap point -> Gemma4 scene description
```

## Features

- Mobile browser demo, no Expo install required.
- Live video with canvas-based 3D latent HUD overlay.
- CUDA OpenCLIP frame embedding on the PC backend.
- Stable semantic memory points with revisitable trails and dwell regions.
- Click-to-describe inspector for previous latent points.
- Small visual preview plus liquid-glass text popup.
- Local-only inference: frames stay on your PC backend and local Ollama runtime.

## Project Structure

```text
backend/                  FastAPI backend, OpenCLIP, memory, Gemma4 inspector
phone-web/                Phone browser client served at /phone/
run_phone_demo.ps1        Best one-command demo launcher
start_backend_gpu.ps1     Foreground backend setup/debug launcher
```

Only `backend/` and `phone-web/` are needed for the current demo.

## Requirements

- Windows with PowerShell
- Python 3.10 or 3.11
- NVIDIA GPU with CUDA-capable PyTorch
- Ollama installed
- Ollama model:

```powershell
ollama pull gemma4:e4b
```

The tested machine used an RTX 3060 12GB.

## Quick Start

From the repo root:

```powershell
.\start_backend_gpu.ps1
```

This creates `backend\.venv` if needed, installs Python dependencies, checks CUDA, and starts the backend at:

```text
http://127.0.0.1:8000
```

For the phone demo with HTTPS tunnel:

```powershell
.\run_phone_demo.ps1
```

When the script prints a tunnel URL like:

```text
https://abc.lhr.life
```

open this on the phone:

```text
https://abc.lhr.life/phone/
```

The phone page auto-starts the backend connection once the camera is live.

## Backend API

Health:

```text
GET /health
```

Phone app:

```text
GET /phone/
```

Live socket:

```text
WS /ws/live
```

Important WebSocket messages:

```json
{ "type": "latent_point", "frame_id": 12, "x": 0.1, "y": -0.4, "z": 0.7 }
```

```json
{ "type": "inspect_point", "session_id": "phone_session", "frame_id": 12 }
```

```json
{ "type": "scene_description", "status": "final", "title": "...", "description": "..." }
```

## Configuration

Environment variables use the `LATENTCAM_` prefix. Common values:

```powershell
$env:LATENTCAM_FAKE_MODE="false"
$env:LATENTCAM_DEVICE="auto"
$env:LATENTCAM_OLLAMA_VISION_MODEL="gemma4:e4b"
$env:LATENTCAM_PRE_GENERATE_DESCRIPTIONS="false"
```

See [.env.example](.env.example) for a complete starter config.

## Development

Install backend dependencies:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run tests:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```

Check the phone client syntax:

```powershell
node --check phone-web\app.js
```

## Notes

- The HUD coordinates are a practical projection of CLIP-style semantic embeddings, not exact high-dimensional distances.
- If UMAP/anchor artifacts are present, the backend can use them. Otherwise it falls back to deterministic CLIP text-axis projection so the demo remains runnable.
- Gemma4 is used for visual scene descriptions. It is called selectively on tapped points, not every live frame.
- Runtime logs, cache databases, session images, model artifacts, virtual environments, and Node dependencies are ignored by Git.
