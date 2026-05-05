# FingerForge

FingerForge is a webcam-based hand drawing tool. It tracks your hands with
MediaPipe and draws persistent graphics directly on the camera preview.

## Features

- Live webcam preview with hand landmark overlay
- One-hand pinch drawing for freehand strokes
- Two-hand pinch-and-spread gesture for straight lines
- Keyboard-only undo and clear, so hand poses do not erase drawings by accident
- Mirrored/normal camera toggle
- Optional Open3D renderer code kept separate from the default camera workflow

## Controls

| Input | Action |
|---|---|
| One-hand thumb-index pinch + move | Draw a purple freehand stroke |
| Two-hand thumb-index pinches close together, then spread | Preview and place a straight line |
| `U` | Undo the latest line or stroke |
| `C` | Clear all camera drawings |
| `M` | Toggle mirrored/normal camera view |
| `Q` | Quit |

For straight lines, start with both pinches close together, pull your hands
apart until the green preview appears, then release to keep the line.

## Requirements

- Windows
- Python 3.9, 3.10, or 3.11
- Webcam access
- `hand_landmarker.task` in the project root

## Setup

```powershell
cd D:\Projects\FingerForge
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\download_model.ps1
python main.py
```

If PowerShell blocks activation scripts:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Files

| File | Purpose |
|---|---|
| `main.py` | Webcam loop, detector orchestration, HUD, keyboard controls |
| `camera_canvas.py` | Persistent camera-screen lines and strokes |
| `detector.py` | Threaded MediaPipe Hand Landmarker wrapper |
| `gesture.py` | Geometry helpers and optional gesture recognizer |
| `config.py` | Camera, gesture, detector, and renderer settings |
| `download_model.ps1` | Downloads the MediaPipe hand model |
| `tests/` | Unit tests |

## Optional Renderer

The old Open3D renderer is disabled by default. To try the renderer smoke test:

```powershell
python -m pip install -r requirements-renderer.txt
python manual_renderer_test.py
```

## Tests

```powershell
python -m pytest -p no:cacheprovider tests
```
