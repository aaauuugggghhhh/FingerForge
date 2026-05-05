"""Persistent graphics drawn directly on the webcam preview."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import config
from detector import DetectionResult, Landmark
from gesture import distance_2d, is_pinching, pinch_point


Point2D = tuple[float, float]
Line2D = tuple[Point2D, Point2D]


def _point_tuple(point: Landmark) -> Point2D:
    return (float(point.x), float(point.y))


def _point_distance(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class CameraCanvas:
    """Stores AR-style shapes in normalized camera coordinates."""

    lines: list[Line2D] = field(default_factory=list)
    strokes: list[list[Point2D]] = field(default_factory=list)
    live_line: Optional[Line2D] = None
    live_stroke: list[Point2D] = field(default_factory=list)
    status: str = "Ready"

    _line_active: bool = False
    _line_started_close: bool = False
    _line_was_visible: bool = False
    _line_initial_distance: float = 0.0
    _line_max_distance: float = 0.0
    _last_line: Optional[Line2D] = None
    _stroke_active: bool = False

    def update(self, result: Optional[DetectionResult]) -> None:
        if result is None or not result.hands:
            self._finish_line()
            self._finish_stroke()
            self.status = "Show hands to draw"
            return

        valid_hands = [hand for hand in result.hands if len(hand.landmarks) >= 21]
        pinch_hands = [
            hand
            for hand in valid_hands
            if is_pinching(hand, config.GESTURES.pinch_distance_threshold)
        ]

        if len(pinch_hands) >= 2:
            self._finish_stroke()
            self._update_two_hand_line(pinch_hands[:2])
            return

        self._finish_line()

        if len(pinch_hands) == 1:
            self._update_one_hand_stroke(pinch_hands[0])
            return

        self._finish_stroke()
        self.status = "Ready"

    def clear(self) -> None:
        self._reset_live_state()
        self.lines.clear()
        self.strokes.clear()
        self.status = "Canvas cleared"

    def undo(self) -> None:
        self._reset_live_state()
        if self.strokes and (not self.lines or len(self.strokes[-1]) >= 2):
            self.strokes.pop()
            self.status = "Undid stroke"
            return
        if self.lines:
            self.lines.pop()
            self.status = "Undid line"
            return
        if self.strokes:
            self.strokes.pop()
            self.status = "Undid stroke"
            return
        self.status = "Nothing to undo"

    def draw(self, cv2, frame) -> None:
        for line in self.lines:
            self._draw_line(cv2, frame, line, (0, 210, 255), 4)
        for stroke in self.strokes:
            self._draw_stroke(cv2, frame, stroke, (255, 80, 160), 4)

        if self.live_line is not None:
            self._draw_line(cv2, frame, self.live_line, (40, 255, 120), 3)
        if len(self.live_stroke) >= 2:
            self._draw_stroke(cv2, frame, self.live_stroke, (180, 255, 80), 3)

    def _update_two_hand_line(self, hands) -> None:
        first = pinch_point(hands[0])
        second = pinch_point(hands[1])
        line = (_point_tuple(first), _point_tuple(second))
        current_distance = distance_2d(first, second)

        if not self._line_active:
            self._line_active = True
            self._line_started_close = current_distance <= config.GESTURES.line_start_distance
            self._line_initial_distance = current_distance
            self._line_max_distance = current_distance

        if current_distance <= config.GESTURES.line_start_distance and not self._line_started_close:
            self._line_initial_distance = current_distance
            self._line_max_distance = current_distance
            self._line_started_close = True

        self._line_max_distance = max(self._line_max_distance, current_distance)
        self._last_line = line

        if self._line_started_close:
            self.live_line = line
            self._line_was_visible = True
            spread_delta = current_distance - self._line_initial_distance
            if (
                current_distance >= config.GESTURES.line_commit_distance
                or spread_delta >= config.GESTURES.line_min_spread_delta
            ):
                self.status = "Drawing line"
            else:
                self.status = "Bring pinches together, then spread"
        else:
            self.live_line = None
            self.status = "Start line with pinches close together"

    def _finish_line(self) -> None:
        if (
            self._line_active
            and self._line_started_close
            and self._line_was_visible
            and self._last_line is not None
            and self._line_length(self._last_line) >= config.GESTURES.line_min_visible_length
        ):
            self.lines.append(self._last_line)
            self.status = "Line placed"

        self._line_active = False
        self._line_started_close = False
        self._line_was_visible = False
        self._line_initial_distance = 0.0
        self._line_max_distance = 0.0
        self._last_line = None
        self.live_line = None

    def _reset_live_state(self) -> None:
        self._line_active = False
        self._line_started_close = False
        self._line_was_visible = False
        self._line_initial_distance = 0.0
        self._line_max_distance = 0.0
        self._last_line = None
        self._stroke_active = False
        self.live_line = None
        self.live_stroke.clear()

    @staticmethod
    def _line_length(line: Line2D) -> float:
        return _point_distance(line[0], line[1])

    def _update_one_hand_stroke(self, hand) -> None:
        point = _point_tuple(pinch_point(hand))
        if not self._stroke_active:
            self._stroke_active = True
            self.live_stroke = [point]
            self.status = "Drawing stroke"
            return

        if _point_distance(self.live_stroke[-1], point) >= config.GESTURES.stroke_min_point_distance:
            self.live_stroke.append(point)
        self.status = "Drawing stroke"

    def _finish_stroke(self) -> None:
        if self._stroke_active and len(self.live_stroke) >= 2:
            self.strokes.append(list(self.live_stroke))
            self.status = "Stroke placed"
        self._stroke_active = False
        self.live_stroke.clear()

    @staticmethod
    def _to_pixel(frame, point: Point2D) -> tuple[int, int]:
        height, width = frame.shape[:2]
        return (int(point[0] * width), int(point[1] * height))

    def _draw_line(self, cv2, frame, line: Line2D, color, thickness: int) -> None:
        start = self._to_pixel(frame, line[0])
        end = self._to_pixel(frame, line[1])
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
        cv2.circle(frame, start, 7, color, -1, cv2.LINE_AA)
        cv2.circle(frame, end, 7, color, -1, cv2.LINE_AA)

    def _draw_stroke(self, cv2, frame, stroke: list[Point2D], color, thickness: int) -> None:
        for start, end in zip(stroke, stroke[1:]):
            cv2.line(
                frame,
                self._to_pixel(frame, start),
                self._to_pixel(frame, end),
                color,
                thickness,
                cv2.LINE_AA,
            )
