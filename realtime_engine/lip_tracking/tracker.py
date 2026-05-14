"""
Real-time lip tracking using MediaPipe Face Mesh.

Extracts 468 facial landmarks, isolates lip region landmarks,
crops lip ROI, and provides normalized features for the model.
"""

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None

# MediaPipe lip landmark indices (20 outer + 20 inner = 40 points)
OUTER_LIP_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]
INNER_LIP_INDICES = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]
ALL_LIP_INDICES = OUTER_LIP_INDICES + INNER_LIP_INDICES

# Face oval for ROI computation
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
    176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]


class LipTracker:
    """Real-time lip tracking and ROI extraction using MediaPipe."""

    def __init__(
        self,
        lip_roi_size: tuple[int, int] = (96, 48),
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_num_faces: int = 1,
    ):
        self.lip_roi_size = lip_roi_size
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.max_num_faces = max_num_faces
        self.face_mesh = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize MediaPipe Face Mesh."""
        if mp is None:
            print("Warning: MediaPipe not available. Using landmark simulation.")
            self._initialized = False
            return False

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=self.max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._initialized = True
        return True

    def process_frame(self, frame: np.ndarray) -> dict | None:
        """
        Process a single video frame.

        Args:
            frame: BGR image from webcam (H, W, 3)

        Returns:
            Dictionary with:
                - landmarks: (40, 2) normalized lip landmark coordinates
                - lip_roi: (H, W) grayscale lip ROI image
                - confidence: detection confidence score
                - mouth_open_ratio: ratio indicating how open the mouth is
                - lip_bbox: (x, y, w, h) bounding box of lip region
            None if no face detected.
        """
        if not self._initialized:
            return self._simulate_detection(frame)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]

        # Extract lip landmarks
        lip_points = []
        for idx in ALL_LIP_INDICES:
            lm = face_landmarks.landmark[idx]
            lip_points.append([lm.x, lm.y])

        lip_points = np.array(lip_points, dtype=np.float32)

        # Get pixel coordinates for ROI cropping
        lip_pixels = lip_points.copy()
        lip_pixels[:, 0] *= w
        lip_pixels[:, 1] *= h

        # Compute bounding box with padding
        x_min = int(max(0, lip_pixels[:, 0].min() - 15))
        x_max = int(min(w, lip_pixels[:, 0].max() + 15))
        y_min = int(max(0, lip_pixels[:, 1].min() - 10))
        y_max = int(min(h, lip_pixels[:, 1].max() + 10))

        bbox_w = x_max - x_min
        bbox_h = y_max - y_min

        if bbox_w < 10 or bbox_h < 5:
            return None

        # Crop and resize lip ROI
        lip_roi = frame[y_min:y_max, x_min:x_max]
        lip_roi_gray = cv2.cvtColor(lip_roi, cv2.COLOR_BGR2GRAY)
        lip_roi_resized = cv2.resize(
            lip_roi_gray, self.lip_roi_size, interpolation=cv2.INTER_AREA
        )

        # Normalize to [0, 1]
        lip_roi_normalized = lip_roi_resized.astype(np.float32) / 255.0

        # Normalize landmarks relative to lip bounding box
        normalized_landmarks = lip_points.copy()
        lip_center_x = (lip_points[:, 0].min() + lip_points[:, 0].max()) / 2
        lip_center_y = (lip_points[:, 1].min() + lip_points[:, 1].max()) / 2
        lip_range_x = lip_points[:, 0].max() - lip_points[:, 0].min()
        lip_range_y = lip_points[:, 1].max() - lip_points[:, 1].min()

        if lip_range_x > 0 and lip_range_y > 0:
            normalized_landmarks[:, 0] = (
                lip_points[:, 0] - lip_center_x
            ) / lip_range_x
            normalized_landmarks[:, 1] = (
                lip_points[:, 1] - lip_center_y
            ) / lip_range_y

        # Compute mouth open ratio
        mouth_open_ratio = self._compute_mouth_open_ratio(lip_points)

        # Compute confidence from landmark stability
        confidence = self._compute_confidence(face_landmarks)

        return {
            "landmarks": normalized_landmarks,
            "lip_roi": lip_roi_normalized,
            "confidence": confidence,
            "mouth_open_ratio": mouth_open_ratio,
            "lip_bbox": (x_min, y_min, bbox_w, bbox_h),
        }

    def _compute_mouth_open_ratio(self, lip_points: np.ndarray) -> float:
        """Compute how open the mouth is (0 = closed, 1 = wide open)."""
        # Upper lip center (index 5 in outer = landmark 17)
        # Lower lip center (index 15 in outer = landmark 0)
        upper_lip = lip_points[5]  # top center outer
        lower_lip = lip_points[15]  # bottom center outer

        # Left and right corners
        left_corner = lip_points[0]  # landmark 61
        right_corner = lip_points[10]  # landmark 291

        vertical = np.linalg.norm(upper_lip - lower_lip)
        horizontal = np.linalg.norm(left_corner - right_corner)

        if horizontal < 1e-6:
            return 0.0

        ratio = float(vertical / horizontal)
        return min(1.0, ratio)

    def _compute_confidence(self, face_landmarks) -> float:
        """Estimate detection confidence from landmark visibility."""
        visibilities = []
        for idx in ALL_LIP_INDICES:
            lm = face_landmarks.landmark[idx]
            if hasattr(lm, "visibility"):
                visibilities.append(lm.visibility)

        if not visibilities:
            return 0.5

        return float(np.mean(visibilities))

    def _simulate_detection(self, frame: np.ndarray) -> dict | None:
        """Simulate lip detection when MediaPipe is not available (for testing)."""
        h, w = frame.shape[:2]

        # Generate synthetic lip landmarks
        center_x, center_y = w / 2, h / 2 + h * 0.15
        lip_width, lip_height = w * 0.15, h * 0.06

        landmarks = np.zeros((40, 2), dtype=np.float32)
        for i in range(20):
            angle = 2 * np.pi * i / 20
            r_x = lip_width * (0.5 + 0.1 * np.sin(angle * 3))
            r_y = lip_height * (0.5 + 0.1 * np.cos(angle * 2))
            landmarks[i] = [
                (center_x + r_x * np.cos(angle)) / w,
                (center_y + r_y * np.sin(angle)) / h,
            ]

        for i in range(20):
            angle = 2 * np.pi * i / 20
            r_x = lip_width * 0.35
            r_y = lip_height * 0.35
            landmarks[20 + i] = [
                (center_x + r_x * np.cos(angle)) / w,
                (center_y + r_y * np.sin(angle)) / h,
            ]

        # Create synthetic lip ROI
        lip_roi = np.random.rand(*self.lip_roi_size[::-1]).astype(np.float32) * 0.3

        return {
            "landmarks": landmarks,
            "lip_roi": lip_roi,
            "confidence": 0.85,
            "mouth_open_ratio": 0.3,
            "lip_bbox": (
                int(center_x - lip_width),
                int(center_y - lip_height),
                int(lip_width * 2),
                int(lip_height * 2),
            ),
        }

    def release(self):
        """Release MediaPipe resources."""
        if self.face_mesh:
            self.face_mesh.close()
            self.face_mesh = None
            self._initialized = False
