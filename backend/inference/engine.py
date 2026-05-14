"""
Real-time inference engine for silent speech recognition.

Manages the full pipeline: lip tracking → feature extraction →
model inference → CTC decoding → LLM completion.
"""

import time
import asyncio
import numpy as np
from typing import Optional

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

try:
    import torch
except ImportError:
    torch = None

from realtime_engine.lip_tracking.tracker import LipTracker
from realtime_engine.sequence_buffer.buffer import SequenceBuffer, FrameData
from realtime_engine.decoder.ctc_decoder import CTCDecoder
from llm.gemini.client import GeminiClient


class InferenceEngine:
    """
    Main inference engine that orchestrates the full pipeline.

    Pipeline:
        Camera Frame → Lip Detection → Feature Extraction →
        Sequence Buffering → Model Inference → CTC Decoding →
        LLM Sentence Completion → Final Output
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        sequence_length: int = 25,
        gemini_api_key: Optional[str] = None,
    ):
        self.device = device
        self.model_path = model_path
        self.model = None
        self._model_loaded = False

        # Pipeline components
        self.lip_tracker = LipTracker(lip_roi_size=(96, 48))
        self.sequence_buffer = SequenceBuffer(
            sequence_length=sequence_length, stride=5
        )
        self.decoder = CTCDecoder(beam_width=10, smoothing_window=3)
        self.gemini_client = GeminiClient(api_key=gemini_api_key)

        # State
        self.current_text = ""
        self.suggestions: list[str] = []
        self.confidence = 0.0
        self.is_speaking = False
        self.emotion = "neutral"
        self.words_buffer: list[str] = []

        # Performance tracking
        self.inference_times: list[float] = []
        self.fps = 0.0

    async def initialize(self) -> dict:
        """Initialize all pipeline components."""
        status = {
            "lip_tracker": False,
            "model": False,
            "gemini": False,
        }

        # Initialize lip tracker
        status["lip_tracker"] = self.lip_tracker.initialize()

        # Load model
        status["model"] = self._load_model()

        # Initialize Gemini
        status["gemini"] = self.gemini_client.initialize()

        return status

    def _load_model(self) -> bool:
        """Load the speech recognition model."""
        if torch is None:
            print("PyTorch not available. Using simulation mode.")
            return False

        try:
            from ai_model.models.lip_reading_model import create_model

            self.model = create_model(device=self.device)
            self.model.eval()

            if self.model_path and os.path.exists(self.model_path):
                checkpoint = torch.load(
                    self.model_path, map_location=self.device, weights_only=True
                )
                self.model.load_state_dict(checkpoint)
                print(f"Model loaded from {self.model_path}")

            self._model_loaded = True
            return True

        except Exception as e:
            print(f"Model loading failed: {e}")
            return False

    async def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process a single video frame through the full pipeline.

        Args:
            frame: BGR image from webcam (H, W, 3)

        Returns:
            Dictionary with recognition results
        """
        start_time = time.time()

        result = {
            "text": self.current_text,
            "suggestions": self.suggestions,
            "confidence": self.confidence,
            "is_speaking": False,
            "emotion": self.emotion,
            "motion_level": 0.0,
            "buffer_fill": 0.0,
            "fps": self.fps,
            "lip_detected": False,
            "lip_bbox": None,
        }

        # Step 1: Lip detection
        tracking_result = self.lip_tracker.process_frame(frame)
        if tracking_result is None:
            result["lip_detected"] = False
            return result

        result["lip_detected"] = True
        result["lip_bbox"] = tracking_result["lip_bbox"]

        # Step 2: Add to sequence buffer
        frame_data = FrameData(
            lip_roi=tracking_result["lip_roi"],
            landmarks=tracking_result["landmarks"],
            confidence=tracking_result["confidence"],
            mouth_open_ratio=tracking_result["mouth_open_ratio"],
            timestamp=time.time(),
        )
        self.sequence_buffer.add_frame(frame_data)

        result["motion_level"] = self.sequence_buffer.get_motion_level()
        result["buffer_fill"] = self.sequence_buffer.buffer_fill_ratio
        result["is_speaking"] = result["motion_level"] > 0.3
        self.is_speaking = result["is_speaking"]

        # Step 3: Run inference when ready
        if self.sequence_buffer.is_ready():
            sequence = self.sequence_buffer.get_sequence()
            if sequence is not None:
                lip_images, landmarks = sequence
                text, confidence = await self._run_inference(lip_images, landmarks)

                if text and confidence > 0.3:
                    self.current_text = text
                    self.confidence = confidence
                    result["text"] = text
                    result["confidence"] = confidence

                    # Track words for suggestion trigger
                    words = text.split()
                    if len(words) >= 2:
                        self.suggestions = await self.gemini_client.complete_sentence(
                            text, num_suggestions=5
                        )
                        result["suggestions"] = self.suggestions

        # Update FPS
        elapsed = time.time() - start_time
        self.inference_times.append(elapsed)
        if len(self.inference_times) > 30:
            self.inference_times = self.inference_times[-30:]
        self.fps = 1.0 / max(np.mean(self.inference_times), 1e-6)
        result["fps"] = round(self.fps, 1)

        return result

    async def _run_inference(
        self, lip_images: np.ndarray, landmarks: np.ndarray
    ) -> tuple[str, float]:
        """Run model inference on a sequence."""
        if not self._model_loaded or self.model is None:
            return self._simulate_inference(lip_images, landmarks)

        try:
            with torch.no_grad():
                lip_tensor = torch.from_numpy(lip_images).float().unsqueeze(0)
                lm_tensor = torch.from_numpy(landmarks).float().unsqueeze(0)

                lip_tensor = lip_tensor.to(self.device)
                lm_tensor = lm_tensor.to(self.device)

                log_probs = self.model(lip_tensor, lm_tensor)
                log_probs_np = log_probs[:, 0, :].cpu().numpy()

                text, confidence = self.decoder.decode_with_smoothing(
                    log_probs_np, use_beam_search=True
                )
                return text, confidence

        except Exception as e:
            print(f"Inference error: {e}")
            return "", 0.0

    def _simulate_inference(
        self, lip_images: np.ndarray, landmarks: np.ndarray
    ) -> tuple[str, float]:
        """Simulate inference for demo/testing purposes."""
        motion = float(np.std(landmarks))

        demo_phrases = [
            "HELLO",
            "HOW ARE YOU",
            "I NEED HELP",
            "THANK YOU",
            "PLEASE WAIT",
            "CAN YOU HEAR ME",
            "I AM FINE",
            "GOOD MORNING",
            "WHAT TIME IS IT",
            "WHERE AM I",
        ]

        phrase_idx = int(motion * 1000) % len(demo_phrases)
        confidence = 0.7 + 0.3 * min(1.0, motion * 10)

        return demo_phrases[phrase_idx], confidence

    async def accept_suggestion(self, suggestion: str) -> dict:
        """Accept a sentence suggestion as the final output."""
        self.current_text = suggestion
        self.gemini_client.add_context(suggestion)

        corrected = await self.gemini_client.correct_grammar(suggestion)
        intent = await self.gemini_client.detect_intent(suggestion)

        self.words_buffer.clear()
        self.suggestions.clear()

        return {
            "accepted_text": suggestion,
            "corrected_text": corrected,
            "intent": intent,
        }

    def reset(self) -> None:
        """Reset the engine state."""
        self.sequence_buffer.clear()
        self.decoder.reset()
        self.current_text = ""
        self.suggestions.clear()
        self.confidence = 0.0
        self.is_speaking = False
        self.words_buffer.clear()
        self.inference_times.clear()

    def release(self) -> None:
        """Release all resources."""
        self.lip_tracker.release()
        self.reset()
