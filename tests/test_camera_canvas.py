from camera_canvas import CameraCanvas
from detector import DetectionResult, HandData, Landmark


def _hand_with_pinch(x, y):
    landmarks = [Landmark(0.0, 0.0, 0.0) for _ in range(21)]
    landmarks[4] = Landmark(x, y, 0.0)
    landmarks[8] = Landmark(x + 0.01, y, 0.0)
    return HandData(landmarks=landmarks, world_landmarks=[], handedness="unknown")


def test_clear_resets_live_stroke_state():
    canvas = CameraCanvas()
    canvas._stroke_active = True
    canvas.live_stroke = [(0.1, 0.1)]

    canvas.clear()

    assert canvas.live_stroke == []
    assert canvas._stroke_active is False
    assert canvas.status == "Canvas cleared"


def test_clear_resets_live_line_state():
    canvas = CameraCanvas()
    canvas._line_active = True
    canvas._line_started_close = True
    canvas._line_was_visible = True
    canvas._last_line = ((0.1, 0.1), (0.8, 0.8))
    canvas.live_line = canvas._last_line

    canvas.clear()
    canvas._finish_line()

    assert canvas.live_line is None
    assert canvas.lines == []
    assert canvas._line_active is False


def test_two_hand_preview_commits_on_release():
    canvas = CameraCanvas()
    result = DetectionResult(
        timestamp_ms=1,
        hands=[
            _hand_with_pinch(0.4, 0.5),
            _hand_with_pinch(0.48, 0.5),
        ],
    )

    canvas.update(result)
    assert canvas.live_line is not None

    canvas.update(None)
    assert len(canvas.lines) == 1
    assert canvas.live_line is None
