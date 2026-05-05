"""Manual Open3D renderer smoke test.

Run with:
    .venv\\Scripts\\python.exe manual_renderer_test.py
"""

from __future__ import annotations

import time

from model import ModelState
from renderer import Open3DRenderer


def main() -> int:
    model = ModelState()
    a = model.add_vertex([-0.6, 0.0, 0.0])
    b = model.add_vertex([0.6, 0.0, 0.0])
    c = model.add_vertex([0.0, 0.8, 0.0])
    model.select_vertex(a)
    model.select_vertex(b)
    model.connect_selected()
    model.select_vertex(c)
    model.faces.append((a, b, c))

    renderer = Open3DRenderer()
    renderer.start()
    renderer.submit_state(model)

    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            renderer.orbit(0.01, 0.0)
            time.sleep(0.05)
    finally:
        renderer.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
