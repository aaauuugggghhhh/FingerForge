"""Threaded MediaPipe Hand Landmarker wrapper."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import config


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class HandData:
    landmarks: list[Landmark]
    world_landmarks: list[Landmark]
    handedness: str = "unknown"
    score: float = 0.0


@dataclass(frozen=True)
class DetectionResult:
    timestamp_ms: int
    hands: list[HandData]

    @property
    def has_hands(self) -> bool:
        return bool(self.hands)


def _load_mediapipe():
    try:
        import mediapipe as mp  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is not installed. Activate the project environment and run "
            "`pip install -r requirements.txt`."
        ) from exc
    return mp


def _landmark_list(values: Iterable[object]) -> list[Landmark]:
    return [
        Landmark(
            x=float(getattr(value, "x")),
            y=float(getattr(value, "y")),
            z=float(getattr(value, "z")),
        )
        for value in values
    ]


def _handedness_label(categories: Iterable[object]) -> tuple[str, float]:
    categories = list(categories)
    if not categories:
        return "unknown", 0.0

    category = categories[0]
    return (
        str(getattr(category, "category_name", "unknown")),
        float(getattr(category, "score", 0.0)),
    )


class HandDetector:
    """Consumes BGR frames in one thread and publishes landmark results."""

    def __init__(self, detector_config: config.DetectorConfig = config.DETECTOR):
        self.config = detector_config
        self._frame_queue: "queue.Queue[tuple[object, int]]" = queue.Queue(
            maxsize=self.config.frame_queue_size
        )
        self._result_queue: "queue.Queue[DetectionResult]" = queue.Queue(
            maxsize=self.config.result_queue_size
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        if not self.config.model_path.exists():
            raise RuntimeError(
                f"Missing MediaPipe model file: {self.config.model_path}. "
                f"Download it from {self.config.model_url} and place it in the project root."
            )

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="HandDetector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def submit_frame(self, frame, timestamp_ms: Optional[int] = None) -> None:
        if self._error:
            raise RuntimeError(f"Detector thread failed: {self._error}") from self._error

        timestamp = timestamp_ms if timestamp_ms is not None else int(time.monotonic() * 1000)
        self._put_latest(self._frame_queue, (frame, timestamp))

    def get_latest_result(self) -> Optional[DetectionResult]:
        latest = None
        while True:
            try:
                latest = self._result_queue.get_nowait()
            except queue.Empty:
                return latest

    def _run(self) -> None:
        try:
            mp = _load_mediapipe()
            cv2 = self._load_cv2()
            landmarker = self._create_landmarker(mp)
            last_timestamp_ms = -1

            with landmarker:
                while not self._stop_event.is_set():
                    try:
                        frame, timestamp_ms = self._frame_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    if timestamp_ms <= last_timestamp_ms:
                        timestamp_ms = last_timestamp_ms + 1
                    last_timestamp_ms = timestamp_ms

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)
                    self._put_latest(self._result_queue, self._convert_result(result, timestamp_ms))
        except BaseException as exc:
            self._error = exc

    def _create_landmarker(self, mp):
        last_error = None
        for delegate_name in self._delegate_candidates():
            try:
                delegate = getattr(mp.tasks.BaseOptions.Delegate, delegate_name)
                base_options = mp.tasks.BaseOptions(
                    model_asset_path=str(self.config.model_path),
                    delegate=delegate,
                )
                options = mp.tasks.vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_hands=self.config.max_num_hands,
                    min_hand_detection_confidence=self.config.min_hand_detection_confidence,
                    min_hand_presence_confidence=self.config.min_hand_presence_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                )
                return mp.tasks.vision.HandLandmarker.create_from_options(options)
            except Exception as exc:
                last_error = exc
                if delegate_name == "CPU":
                    break
        raise RuntimeError(f"Could not create MediaPipe Hand Landmarker: {last_error}") from last_error

    def _delegate_candidates(self) -> list[str]:
        configured = self.config.delegate.strip().upper()
        if configured in {"CPU", "GPU"}:
            return [configured]

        if self._torch_cuda_available():
            return ["GPU", "CPU"]
        return ["CPU"]

    @staticmethod
    def _torch_cuda_available() -> bool:
        try:
            import torch  # type: ignore
        except ImportError:
            return False
        return bool(torch.cuda.is_available())

    @staticmethod
    def _load_cv2():
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is not installed. Activate the project environment and run "
                "`pip install -r requirements.txt`."
            ) from exc
        return cv2

    @staticmethod
    def _convert_result(result, timestamp_ms: int) -> DetectionResult:
        hands = []
        image_landmarks = getattr(result, "hand_landmarks", []) or []
        world_landmarks = getattr(result, "hand_world_landmarks", []) or []
        handedness = getattr(result, "handedness", []) or []

        for index, landmarks in enumerate(image_landmarks):
            world = world_landmarks[index] if index < len(world_landmarks) else []
            label, score = _handedness_label(handedness[index] if index < len(handedness) else [])
            hands.append(
                HandData(
                    landmarks=_landmark_list(landmarks),
                    world_landmarks=_landmark_list(world),
                    handedness=label,
                    score=score,
                )
            )
        return DetectionResult(timestamp_ms=timestamp_ms, hands=hands)

    @staticmethod
    def _put_latest(target_queue, value) -> None:
        try:
            target_queue.put_nowait(value)
            return
        except queue.Full:
            pass

        try:
            target_queue.get_nowait()
        except queue.Empty:
            pass
        target_queue.put_nowait(value)
