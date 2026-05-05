"""Geometry-based gesture recognition for FingerForge."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import config
from detector import DetectionResult, HandData, Landmark


THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
WRIST = 0

FINGER_JOINTS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


@dataclass(frozen=True)
class GestureEvent:
    name: str
    point: Optional[Landmark] = None
    hand_index: Optional[int] = None
    orbit_delta: tuple[float, float] = (0.0, 0.0)
    details: str = ""


def distance(a: Landmark, b: Landmark) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def distance_2d(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def midpoint(a: Landmark, b: Landmark) -> Landmark:
    return Landmark(x=(a.x + b.x) * 0.5, y=(a.y + b.y) * 0.5, z=(a.z + b.z) * 0.5)


def palm_center(hand: HandData) -> Landmark:
    points = [hand.landmarks[index] for index in (0, 5, 9, 13, 17)]
    return Landmark(
        x=sum(point.x for point in points) / len(points),
        y=sum(point.y for point in points) / len(points),
        z=sum(point.z for point in points) / len(points),
    )


def is_pinching(hand: HandData, threshold: float) -> bool:
    return distance_2d(hand.landmarks[THUMB_TIP], hand.landmarks[INDEX_TIP]) <= threshold


def pinch_point(hand: HandData) -> Landmark:
    return midpoint(hand.landmarks[THUMB_TIP], hand.landmarks[INDEX_TIP])


def finger_extension_state(hand: HandData) -> dict[str, bool]:
    landmarks = hand.landmarks
    wrist = landmarks[WRIST]
    state = {}

    thumb_cmc, thumb_mcp, thumb_ip, thumb_tip = FINGER_JOINTS["thumb"]
    thumb_anchor = landmarks[INDEX_TIP - 3]
    state["thumb"] = distance_2d(landmarks[thumb_tip], thumb_anchor) > (
        distance_2d(landmarks[thumb_ip], thumb_anchor) * 1.18
    )

    for name in ("index", "middle", "ring", "pinky"):
        _mcp, pip, _dip, tip = FINGER_JOINTS[name]
        state[name] = distance_2d(landmarks[tip], wrist) > (
            distance_2d(landmarks[pip], wrist) * 1.12
        )
    return state


def is_open_palm(hand: HandData) -> bool:
    state = finger_extension_state(hand)
    if not all(state.values()):
        return False

    tips = [hand.landmarks[index] for index in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)]
    spread = sum(distance_2d(a, b) for a, b in zip(tips, tips[1:])) / 4.0
    return spread >= 0.045


def is_fist(hand: HandData) -> bool:
    state = finger_extension_state(hand)
    return not any(state.values())


def index_only_extended(hand: HandData) -> bool:
    state = finger_extension_state(hand)
    return state["index"] and not state["middle"] and not state["ring"] and not state["pinky"]


class GestureRecognizer:
    def __init__(self, gesture_config: config.GestureConfig = config.GESTURES):
        self.config = gesture_config
        self.current_gesture = "none"
        self._candidate: Optional[str] = None
        self._candidate_frames = 0
        self._last_fire_at: dict[str, float] = {}
        self._last_two_hand_distance: Optional[float] = None
        self._two_hand_motion_frames = 0
        self._index_history: Deque[Landmark] = deque(maxlen=self.config.circle_history_frames)
        self._last_index_point: Optional[Landmark] = None

    def update(self, result: Optional[DetectionResult]) -> Optional[GestureEvent]:
        raw_event = self._classify(result)
        raw_name = raw_event.name if raw_event else "none"
        self.current_gesture = raw_name

        if raw_event is None:
            self._candidate = None
            self._candidate_frames = 0
            return None

        if raw_event.name != self._candidate:
            self._candidate = raw_event.name
            self._candidate_frames = 1
        else:
            self._candidate_frames += 1

        if self._candidate_frames < self.config.debounce_frames:
            return None

        now = time.monotonic()
        last_fire = self._last_fire_at.get(raw_event.name, 0.0)
        if now - last_fire < self.config.same_action_cooldown_seconds:
            return None

        self._last_fire_at[raw_event.name] = now
        return raw_event

    def _classify(self, result: Optional[DetectionResult]) -> Optional[GestureEvent]:
        if result is None or not result.hands:
            self._last_two_hand_distance = None
            self._two_hand_motion_frames = 0
            self._index_history.clear()
            self._last_index_point = None
            return None

        pinch_hands = [
            (index, hand)
            for index, hand in enumerate(result.hands)
            if len(hand.landmarks) >= 21 and is_pinching(hand, self.config.pinch_distance_threshold)
        ]

        two_hand_event = self._classify_two_hand_pinch(pinch_hands)
        if two_hand_event:
            return two_hand_event

        circle_event = self._classify_circle(result.hands)
        if circle_event:
            return circle_event

        for index, hand in enumerate(result.hands):
            if len(hand.landmarks) < 21:
                continue
            if is_open_palm(hand):
                return GestureEvent("open_palm", point=palm_center(hand), hand_index=index)
            if is_fist(hand):
                return GestureEvent("fist", point=palm_center(hand), hand_index=index)
            if is_pinching(hand, self.config.pinch_distance_threshold):
                return GestureEvent("pinch", point=pinch_point(hand), hand_index=index)

        return None

    def _classify_two_hand_pinch(self, pinch_hands: list[tuple[int, HandData]]) -> Optional[GestureEvent]:
        if len(pinch_hands) < 2:
            self._last_two_hand_distance = None
            self._two_hand_motion_frames = 0
            return None

        left = pinch_point(pinch_hands[0][1])
        right = pinch_point(pinch_hands[1][1])
        center = midpoint(left, right)
        current_distance = distance_2d(left, right)

        if self._last_two_hand_distance is None:
            self._last_two_hand_distance = current_distance
            return None

        delta = current_distance - self._last_two_hand_distance
        self._last_two_hand_distance = current_distance

        if abs(delta) < self.config.two_hand_motion_threshold:
            return GestureEvent("two_hand_pinch_together", point=center, details="stable")

        self._two_hand_motion_frames += 1
        if delta > 0:
            return GestureEvent("two_hand_pinch_apart", point=center, details=f"delta={delta:.4f}")

        if self._two_hand_motion_frames >= self.config.sustained_scale_frames:
            return GestureEvent("two_hand_pinch_inward_hold", point=center, details=f"delta={delta:.4f}")
        return GestureEvent("two_hand_pinch_together", point=center, details=f"delta={delta:.4f}")

    def _classify_circle(self, hands: list[HandData]) -> Optional[GestureEvent]:
        circle_hand = None
        for index, hand in enumerate(hands):
            if len(hand.landmarks) >= 21 and index_only_extended(hand):
                circle_hand = (index, hand)
                break

        if circle_hand is None:
            self._index_history.clear()
            self._last_index_point = None
            return None

        hand_index, hand = circle_hand
        point = hand.landmarks[INDEX_TIP]
        self._index_history.append(point)

        orbit_delta = (0.0, 0.0)
        if self._last_index_point is not None:
            orbit_delta = (
                point.x - self._last_index_point.x,
                point.y - self._last_index_point.y,
            )
        self._last_index_point = point

        if len(self._index_history) < self.config.circle_history_frames:
            return None

        if self._history_forms_circle():
            return GestureEvent(
                "one_finger_circle",
                point=point,
                hand_index=hand_index,
                orbit_delta=orbit_delta,
            )
        return None

    def _history_forms_circle(self) -> bool:
        points = list(self._index_history)
        center_x = sum(point.x for point in points) / len(points)
        center_y = sum(point.y for point in points) / len(points)
        radii = [math.hypot(point.x - center_x, point.y - center_y) for point in points]
        average_radius = sum(radii) / len(radii)
        if average_radius < self.config.circle_min_radius:
            return False

        angles = [math.atan2(point.y - center_y, point.x - center_x) for point in points]
        unwrapped = [angles[0]]
        for angle in angles[1:]:
            previous = unwrapped[-1]
            while angle - previous > math.pi:
                angle -= 2 * math.pi
            while angle - previous < -math.pi:
                angle += 2 * math.pi
            unwrapped.append(angle)

        angle_span = abs(unwrapped[-1] - unwrapped[0])
        return math.degrees(angle_span) >= self.config.circle_min_angle_degrees

