"""FingerForge entry point and runtime orchestration."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import config


HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

FINGERTIP_INDICES = {4, 8, 12, 16, 20}


def _load_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is not installed. Activate the project environment and run "
            "`pip install -r requirements.txt`."
        ) from exc
    return cv2


def startup_check() -> None:
    major, minor = sys.version_info[:2]
    if major != 3 or minor < 9 or minor > 11:
        raise RuntimeError(
            f"Python {major}.{minor} is not supported by this MediaPipe build. "
            "Create a Python 3.9-3.11 virtual environment and run again."
        )

    required_modules = ["cv2", "mediapipe", "numpy"]
    if config.RENDERER.enabled:
        required_modules.append("open3d")

    missing = [module for module in required_modules if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(
            "Missing dependencies: "
            + ", ".join(missing)
            + ". Install them with `pip install -r requirements.txt`."
        )

    if not config.DETECTOR.model_path.exists():
        raise RuntimeError(
            f"Missing MediaPipe model file: {config.DETECTOR.model_path}. "
            f"Download {config.DETECTOR.model_url} and save it as hand_landmarker.task."
        )


def configure_capture(cv2):
    capture = cv2.VideoCapture(config.CAMERA.index)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera index {config.CAMERA.index}. "
            "Check the configured camera index in config.py."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA.height)
    capture.set(cv2.CAP_PROP_FPS, config.CAMERA.target_fps)
    return capture


def normalized_to_world(point):
    x = 1.0 - point.x if config.COORDINATES.mirror_x else point.x
    return [
        x * config.COORDINATES.x_scale + config.COORDINATES.x_offset,
        (1.0 - point.y) * config.COORDINATES.y_scale + config.COORDINATES.y_offset,
        point.z * config.COORDINATES.z_scale + config.COORDINATES.z_offset,
    ]


def dispatch_gesture(event, model, renderer) -> bool:
    if event.point is None:
        return False

    world_point = normalized_to_world(event.point)
    action = config.GESTURE_ACTIONS.get(event.name)
    changed_model = False

    if action == "add_or_select_vertex":
        nearest = model.nearest_vertex(
            world_point,
            max_distance=config.GESTURES.pinch_select_radius_world,
        )
        if nearest is None:
            nearest = model.add_vertex(world_point)
        model.select_vertex(nearest)
        changed_model = True
    elif action == "connect_selected":
        changed_model = model.connect_selected() is not None
    elif action == "scale_up":
        model.scale(config.GESTURES.scale_up_factor)
        changed_model = True
    elif action == "scale_down":
        model.scale(config.GESTURES.scale_down_factor)
        changed_model = True
    elif action == "select_nearest_vertex":
        nearest = model.nearest_vertex(world_point)
        if nearest is not None:
            model.select_vertex(nearest)
            changed_model = True
    elif action == "delete_selected":
        changed_model = model.delete_selected()
    elif action == "orbit_camera":
        renderer.orbit(event.orbit_delta[0], event.orbit_delta[1])

    return changed_model


def draw_landmarks(cv2, frame, result) -> None:
    if result is None:
        return

    height, width = frame.shape[:2]
    for hand in result.hands:
        points = [
            (int(landmark.x * width), int(landmark.y * height))
            for landmark in hand.landmarks
        ]
        for start, end in HAND_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(frame, points[start], points[end], (90, 220, 255), 2, cv2.LINE_AA)

        for index, point in enumerate(points):
            radius = 6 if index in FINGERTIP_INDICES else 4
            color = (0, 140, 255) if index in FINGERTIP_INDICES else (255, 255, 255)
            cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)


def draw_hud(
    cv2,
    frame,
    model,
    gesture_name: str,
    canvas_status: str,
    status: str,
    export_message: str,
    mirror_preview: bool,
) -> None:
    selected = model.selected_element
    lines = [
        f"Gesture: {gesture_name}",
        f"Canvas: {canvas_status}",
        f"3D vertices: {len(model.vertices)}  Edges: {len(model.edges)}  Selected: {selected}",
        status,
        export_message,
        f"View: {'mirrored' if mirror_preview else 'normal'}",
        "Q quit   E export PLY   C clear   U undo   M mirror",
    ]

    x, y = 16, 30
    for line in [line for line in lines if line]:
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (10, 10, 10),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        y += 27


def export_model(model) -> str:
    path = model.export(config.DEFAULT_EXPORT_PATH)
    return f"Exported: {Path(path).name}"


def run_app() -> int:
    startup_check()
    cv2 = _load_cv2()

    from camera_canvas import CameraCanvas
    from detector import HandDetector
    from gesture import GestureRecognizer
    from model import ModelState

    capture = configure_capture(cv2)
    detector = HandDetector()
    recognizer = GestureRecognizer()
    model = ModelState()
    canvas = CameraCanvas()
    renderer = None
    if config.RENDERER.enabled:
        from renderer import Open3DRenderer

        renderer = Open3DRenderer()

    latest_result = None
    last_hands_seen_at = time.monotonic()
    export_message = ""
    fps = 0.0
    frame_count = 0
    fps_window_started_at = time.monotonic()
    mirror_preview = config.CAMERA.mirror_preview

    try:
        detector.start()
        if renderer is not None:
            renderer.start()
            renderer.submit_state(model)

        cv2.namedWindow(config.CAMERA.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.CAMERA.window_name, config.CAMERA.width, config.CAMERA.height)

        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera read failed. The device may have disconnected.")
            if mirror_preview:
                frame = cv2.flip(frame, 1)

            timestamp_ms = int(time.monotonic() * 1000)
            detector.submit_frame(frame.copy(), timestamp_ms)

            result = detector.get_latest_result()
            if result is not None:
                latest_result = result
                if result.has_hands:
                    last_hands_seen_at = time.monotonic()

            event = recognizer.update(latest_result)
            if event is not None:
                print(f"Gesture fired: {event.name}")
                if renderer is not None and dispatch_gesture(event, model, renderer):
                    renderer.submit_state(model)

            canvas.update(latest_result)

            no_hands_seconds = time.monotonic() - last_hands_seen_at
            status = "No hands detected" if no_hands_seconds > config.DETECTOR.no_hands_prompt_seconds else ""
            frame_count += 1
            now = time.monotonic()
            if now - fps_window_started_at >= 1.0:
                fps = frame_count / (now - fps_window_started_at)
                frame_count = 0
                fps_window_started_at = now

            canvas.draw(cv2, frame)
            draw_landmarks(cv2, frame, latest_result)
            draw_hud(
                cv2,
                frame,
                model,
                recognizer.current_gesture,
                canvas.status,
                f"{status}  FPS: {fps:.1f}".strip(),
                export_message,
                mirror_preview,
            )
            cv2.imshow(config.CAMERA.window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("e"):
                try:
                    export_message = export_model(model)
                    print(export_message)
                except RuntimeError as exc:
                    export_message = f"Export failed: {exc}"
            if key == ord("c"):
                canvas.clear()
            if key == ord("u"):
                canvas.undo()
            if key == ord("m"):
                mirror_preview = not mirror_preview
    finally:
        detector.stop()
        if renderer is not None:
            renderer.stop()
        capture.release()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    try:
        return run_app()
    except RuntimeError as exc:
        print(f"FingerForge startup error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
