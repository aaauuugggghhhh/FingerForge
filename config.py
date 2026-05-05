"""Central configuration for FingerForge.

Keep runtime tuning here so gesture logic, rendering, and capture code can
change behavior without scattering constants through the app.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
HAND_LANDMARKER_MODEL = Path(
    os.environ.get("FINGERFORGE_MODEL_PATH", PROJECT_ROOT / "hand_landmarker.task")
)
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_EXPORT_PATH = PROJECT_ROOT / "fingerforge_export.ply"


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 30
    window_name: str = "FingerForge Webcam"
    mirror_preview: bool = True


@dataclass(frozen=True)
class DetectorConfig:
    model_path: Path = HAND_LANDMARKER_MODEL
    model_url: str = HAND_LANDMARKER_MODEL_URL
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.65
    min_hand_presence_confidence: float = 0.65
    min_tracking_confidence: float = 0.6
    result_queue_size: int = 2
    frame_queue_size: int = 1
    no_hands_prompt_seconds: float = 2.5
    delegate: str = "auto"


@dataclass(frozen=True)
class GestureConfig:
    pinch_distance_threshold: float = 0.075
    open_palm_extension_threshold: float = 0.78
    fist_curl_threshold: float = 0.62
    two_hand_motion_threshold: float = 0.012
    circle_history_frames: int = 24
    circle_min_radius: float = 0.025
    circle_min_angle_degrees: float = 240.0
    debounce_frames: int = 5
    same_action_cooldown_seconds: float = 0.7
    pinch_select_radius_world: float = 0.18
    sustained_scale_frames: int = 12
    scale_up_factor: float = 1.1
    scale_down_factor: float = 0.9
    line_start_distance: float = 0.28
    line_commit_distance: float = 0.18
    line_min_spread_delta: float = 0.08
    line_min_visible_length: float = 0.035
    stroke_min_point_distance: float = 0.01


@dataclass(frozen=True)
class CoordinateConfig:
    x_scale: float = 4.0
    y_scale: float = 3.0
    z_scale: float = 2.5
    x_offset: float = -2.0
    y_offset: float = -1.5
    z_offset: float = 0.0
    mirror_x: bool = True


@dataclass(frozen=True)
class RendererConfig:
    enabled: bool = False
    width: int = 1024
    height: int = 768
    window_name: str = "FingerForge Model"
    vertex_radius: float = 0.035
    edge_radius: float = 0.012
    grid_size: float = 5.0
    grid_step: float = 0.5
    selected_color: tuple[float, float, float] = (1.0, 0.48, 0.0)
    vertex_color: tuple[float, float, float] = (0.12, 0.55, 0.95)
    edge_color: tuple[float, float, float] = (0.85, 0.88, 0.92)
    face_color: tuple[float, float, float] = (0.32, 0.68, 0.72)


CAMERA = CameraConfig()
DETECTOR = DetectorConfig()
GESTURES = GestureConfig()
COORDINATES = CoordinateConfig()
RENDERER = RendererConfig()


GESTURE_ACTIONS = {
    "pinch": "add_or_select_vertex",
    "two_hand_pinch_together": "connect_selected",
    "two_hand_pinch_inward_hold": "scale_down",
    "two_hand_pinch_apart": "scale_up",
    "open_palm": "select_nearest_vertex",
    "fist": "delete_selected",
    "one_finger_circle": "orbit_camera",
}
