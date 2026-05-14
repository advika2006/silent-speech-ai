"""
Data preprocessing pipeline for lip reading datasets.

Handles loading, preprocessing, and augmentation of lip reading
datasets (LRW, GRID, LRS2/LRS3) for model training.
"""

import os
import cv2
import numpy as np
from typing import Optional

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    torch = None
    Dataset = object
    DataLoader = None


class LipReadingDataset(Dataset):
    """
    Dataset class for lip reading video data.

    Supports multiple dataset formats:
    - LRW (Lip Reading in the Wild): word-level classification
    - GRID: sentence-level recognition
    - LRS2/LRS3: continuous speech recognition

    Each sample consists of a sequence of lip ROI frames and
    corresponding landmark coordinates.
    """

    VOCAB = list(" ABCDEFGHIJKLMNOPQRSTUVWXYZ'")  # 27 chars
    CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(VOCAB)}  # 0 = blank

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        sequence_length: int = 25,
        lip_roi_size: tuple[int, int] = (96, 48),
        augment: bool = True,
    ):
        self.data_dir = data_dir
        self.split = split
        self.sequence_length = sequence_length
        self.lip_roi_size = lip_roi_size
        self.augment = augment and split == "train"

        self.samples: list[dict] = []
        self._load_dataset()

    def _load_dataset(self) -> None:
        """Load dataset file list."""
        split_dir = os.path.join(self.data_dir, self.split)
        if not os.path.exists(split_dir):
            print(f"Dataset directory not found: {split_dir}")
            print("Generating synthetic dataset for demo...")
            self._generate_synthetic_data()
            return

        for label_dir in sorted(os.listdir(split_dir)):
            label_path = os.path.join(split_dir, label_dir)
            if not os.path.isdir(label_path):
                continue

            for video_file in sorted(os.listdir(label_path)):
                if video_file.endswith((".mp4", ".avi", ".mpg")):
                    self.samples.append(
                        {
                            "video_path": os.path.join(label_path, video_file),
                            "label": label_dir.upper(),
                        }
                    )

        print(f"Loaded {len(self.samples)} samples for {self.split} split")

    def _generate_synthetic_data(self, num_samples: int = 1000) -> None:
        """Generate synthetic training data for demo/testing."""
        words = [
            "HELLO", "WORLD", "HELP", "PLEASE", "THANK", "YOU",
            "WATER", "FOOD", "YES", "NO", "GOOD", "BAD",
            "DOCTOR", "PAIN", "NEED", "WANT", "WHERE", "WHAT",
            "HOW", "WHY", "COME", "GO", "STOP", "WAIT",
        ]

        for i in range(num_samples):
            word = words[i % len(words)]
            self.samples.append(
                {
                    "video_path": None,  # Synthetic
                    "label": word,
                    "synthetic": True,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        if sample.get("synthetic", False):
            lip_images, landmarks = self._generate_synthetic_frames(sample["label"])
        else:
            lip_images, landmarks = self._load_video_frames(sample["video_path"])

        # Apply augmentation
        if self.augment:
            lip_images, landmarks = self._augment(lip_images, landmarks)

        # Encode label
        label_encoded = self._encode_label(sample["label"])

        if torch is not None:
            return {
                "lip_images": torch.from_numpy(lip_images).float(),
                "landmarks": torch.from_numpy(landmarks).float(),
                "label": torch.tensor(label_encoded, dtype=torch.long),
                "label_length": torch.tensor(len(label_encoded), dtype=torch.long),
                "text": sample["label"],
            }

        return {
            "lip_images": lip_images,
            "landmarks": landmarks,
            "label": label_encoded,
            "text": sample["label"],
        }

    def _load_video_frames(
        self, video_path: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load and preprocess video frames."""
        cap = cv2.VideoCapture(video_path)
        frames = []

        while len(frames) < self.sequence_length:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, self.lip_roi_size)
            normalized = resized.astype(np.float32) / 255.0
            frames.append(normalized)

        cap.release()

        # Pad or trim to sequence_length
        while len(frames) < self.sequence_length:
            frames.append(np.zeros(self.lip_roi_size[::-1], dtype=np.float32))

        frames = frames[: self.sequence_length]

        lip_images = np.stack(frames, axis=0)[:, np.newaxis, :, :]
        landmarks = np.random.randn(self.sequence_length, 80).astype(np.float32) * 0.1

        return lip_images, landmarks

    def _generate_synthetic_frames(
        self, label: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate synthetic lip frames for a word."""
        frames = []
        landmarks_list = []

        for t in range(self.sequence_length):
            phase = t / self.sequence_length
            char_idx = min(int(phase * len(label)), len(label) - 1)

            # Generate lip shape based on character
            frame = np.zeros(self.lip_roi_size[::-1], dtype=np.float32)
            char_val = ord(label[char_idx]) / 255.0

            # Simulate mouth movement
            center_y, center_x = frame.shape[0] // 2, frame.shape[1] // 2
            mouth_open = 0.3 + 0.4 * np.sin(phase * np.pi * 2) * char_val

            for y in range(frame.shape[0]):
                for x in range(frame.shape[1]):
                    dy = (y - center_y) / frame.shape[0]
                    dx = (x - center_x) / frame.shape[1]
                    dist = np.sqrt(dx**2 + (dy / mouth_open) ** 2)
                    if dist < 0.4:
                        frame[y, x] = max(0, 1.0 - dist * 2.5) * 0.8

            frames.append(frame)

            # Generate landmarks
            lm = np.zeros(80, dtype=np.float32)
            for i in range(40):
                angle = 2 * np.pi * i / 40
                r = 0.3 + 0.1 * mouth_open * np.sin(angle * 3)
                lm[i * 2] = 0.5 + r * np.cos(angle) * 0.3
                lm[i * 2 + 1] = 0.5 + r * np.sin(angle) * 0.2 * mouth_open

            landmarks_list.append(lm)

        lip_images = np.stack(frames, axis=0)[:, np.newaxis, :, :]
        landmarks = np.stack(landmarks_list, axis=0)

        return lip_images, landmarks

    def _augment(
        self,
        lip_images: np.ndarray,
        landmarks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation."""
        # Random horizontal flip
        if np.random.random() > 0.5:
            lip_images = lip_images[:, :, :, ::-1].copy()
            landmarks[:, 0::2] = 1.0 - landmarks[:, 0::2]

        # Random brightness
        brightness = 1.0 + np.random.uniform(-0.2, 0.2)
        lip_images = np.clip(lip_images * brightness, 0, 1)

        # Random noise
        if np.random.random() > 0.7:
            noise = np.random.randn(*lip_images.shape).astype(np.float32) * 0.02
            lip_images = np.clip(lip_images + noise, 0, 1)

        # Random temporal jitter
        if np.random.random() > 0.8:
            shift = np.random.randint(-2, 3)
            if shift != 0:
                lip_images = np.roll(lip_images, shift, axis=0)
                landmarks = np.roll(landmarks, shift, axis=0)

        return lip_images, landmarks

    def _encode_label(self, text: str) -> list[int]:
        """Encode text label to indices."""
        return [self.CHAR_TO_IDX.get(c, 0) for c in text.upper() if c in self.CHAR_TO_IDX]


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    sequence_length: int = 25,
    num_workers: int = 4,
) -> tuple:
    """Create train and validation data loaders."""
    if DataLoader is None:
        raise ImportError("PyTorch is required for data loading")

    train_dataset = LipReadingDataset(
        data_dir=data_dir, split="train", sequence_length=sequence_length, augment=True
    )

    val_dataset = LipReadingDataset(
        data_dir=data_dir, split="val", sequence_length=sequence_length, augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
