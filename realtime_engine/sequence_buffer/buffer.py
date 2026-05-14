"""
Sequence buffer for temporal lip movement data.

Collects frames over time and provides sliding window sequences
for the speech recognition model. Implements temporal smoothing
and confidence-based filtering.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field


@dataclass
class FrameData:
    """Single frame of lip tracking data."""
    lip_roi: np.ndarray
    landmarks: np.ndarray
    confidence: float
    mouth_open_ratio: float
    timestamp: float


class SequenceBuffer:
    """
    Manages temporal sequences of lip tracking data for model inference.

    Features:
    - Sliding window of configurable length
    - Confidence-based frame filtering
    - Temporal smoothing via exponential moving average
    - Motion detection to trigger inference only during speech
    """

    def __init__(
        self,
        sequence_length: int = 25,
        stride: int = 5,
        min_confidence: float = 0.3,
        motion_threshold: float = 0.02,
        smoothing_alpha: float = 0.7,
    ):
        self.sequence_length = sequence_length
        self.stride = stride
        self.min_confidence = min_confidence
        self.motion_threshold = motion_threshold
        self.smoothing_alpha = smoothing_alpha

        self.frames: deque[FrameData] = deque(maxlen=sequence_length * 2)
        self.frame_count = 0
        self.last_inference_frame = 0
        self._smoothed_landmarks: np.ndarray | None = None

    def add_frame(self, frame_data: FrameData) -> None:
        """Add a new frame to the buffer."""
        if frame_data.confidence < self.min_confidence:
            return

        # Apply temporal smoothing to landmarks
        if self._smoothed_landmarks is not None:
            frame_data.landmarks = (
                self.smoothing_alpha * frame_data.landmarks
                + (1 - self.smoothing_alpha) * self._smoothed_landmarks
            )

        self._smoothed_landmarks = frame_data.landmarks.copy()
        self.frames.append(frame_data)
        self.frame_count += 1

    def is_ready(self) -> bool:
        """Check if buffer has enough frames for inference."""
        if len(self.frames) < self.sequence_length:
            return False

        if self.frame_count - self.last_inference_frame < self.stride:
            return False

        return self._detect_motion()

    def get_sequence(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Get the current sequence for inference.

        Returns:
            Tuple of (lip_images, landmarks) arrays ready for model input,
            or None if not enough data.
        """
        if len(self.frames) < self.sequence_length:
            return None

        # Get the most recent sequence_length frames
        recent_frames = list(self.frames)[-self.sequence_length:]

        lip_images = np.stack(
            [f.lip_roi for f in recent_frames], axis=0
        )  # (seq_len, H, W)
        landmarks = np.stack(
            [f.landmarks.flatten() for f in recent_frames], axis=0
        )  # (seq_len, 80)

        # Add channel dimension to images: (seq_len, 1, H, W)
        lip_images = lip_images[:, np.newaxis, :, :]

        self.last_inference_frame = self.frame_count

        return lip_images, landmarks

    def _detect_motion(self) -> bool:
        """Detect if there is sufficient lip motion for speech."""
        if len(self.frames) < 5:
            return False

        recent = list(self.frames)[-5:]
        mouth_ratios = [f.mouth_open_ratio for f in recent]

        # Check if mouth open ratio varies (indicating speech)
        ratio_range = max(mouth_ratios) - min(mouth_ratios)
        if ratio_range > self.motion_threshold:
            return True

        # Check landmark movement
        landmarks = [f.landmarks for f in recent]
        motion = 0.0
        for i in range(1, len(landmarks)):
            motion += float(np.mean(np.abs(landmarks[i] - landmarks[i - 1])))
        avg_motion = motion / (len(landmarks) - 1)

        return avg_motion > self.motion_threshold

    def get_motion_level(self) -> float:
        """Get current motion level (0-1)."""
        if len(self.frames) < 3:
            return 0.0

        recent = list(self.frames)[-3:]
        landmarks = [f.landmarks for f in recent]
        motion = 0.0
        for i in range(1, len(landmarks)):
            motion += float(np.mean(np.abs(landmarks[i] - landmarks[i - 1])))
        return min(1.0, motion / (len(landmarks) - 1) / 0.1)

    def clear(self) -> None:
        """Clear the buffer."""
        self.frames.clear()
        self.frame_count = 0
        self.last_inference_frame = 0
        self._smoothed_landmarks = None

    @property
    def buffer_fill_ratio(self) -> float:
        """How full the buffer is (0-1)."""
        return min(1.0, len(self.frames) / self.sequence_length)
