"""
CTC Decoder with beam search and language model integration.

Provides both greedy and beam search decoding for CTC output,
with temporal smoothing to reduce prediction flickering.
"""

import numpy as np
from collections import Counter


VOCAB = ["-"] + list(" ABCDEFGHIJKLMNOPQRSTUVWXYZ'")
BLANK_IDX = 0


class CTCDecoder:
    """CTC decoder with beam search and temporal smoothing."""

    def __init__(
        self,
        beam_width: int = 10,
        smoothing_window: int = 3,
        confidence_threshold: float = 0.3,
    ):
        self.beam_width = beam_width
        self.smoothing_window = smoothing_window
        self.confidence_threshold = confidence_threshold
        self.prediction_history: list[str] = []

    def greedy_decode(self, log_probs: np.ndarray) -> tuple[str, float]:
        """
        Greedy CTC decoding.

        Args:
            log_probs: (seq_len, num_classes) log probabilities

        Returns:
            Tuple of (decoded_text, confidence)
        """
        predictions = np.argmax(log_probs, axis=-1)
        max_probs = np.max(log_probs, axis=-1)

        chars = []
        confidences = []
        prev = -1

        for idx, prob in zip(predictions, max_probs):
            if idx != BLANK_IDX and idx != prev:
                if idx < len(VOCAB):
                    chars.append(VOCAB[idx])
                    confidences.append(float(np.exp(prob)))
            prev = idx

        text = "".join(chars).strip()
        confidence = float(np.mean(confidences)) if confidences else 0.0

        return text, confidence

    def beam_search_decode(self, log_probs: np.ndarray) -> list[tuple[str, float]]:
        """
        Beam search CTC decoding.

        Args:
            log_probs: (seq_len, num_classes) log probabilities

        Returns:
            List of (text, score) tuples sorted by score descending
        """
        probs = np.exp(log_probs)
        seq_len, num_classes = probs.shape

        # beams: list of (prefix, last_char_idx, score)
        beams: list[tuple[str, int, float]] = [("", -1, 1.0)]

        for t in range(seq_len):
            new_beams: dict[str, float] = {}

            for prefix, last_char, score in beams:
                for c in range(num_classes):
                    p = float(probs[t, c])
                    new_score = score * p

                    if new_score < 1e-10:
                        continue

                    if c == BLANK_IDX:
                        key = prefix
                    elif c == last_char:
                        key = prefix  # Collapse repeated chars
                    else:
                        char = VOCAB[c] if c < len(VOCAB) else ""
                        key = prefix + char

                    if key in new_beams:
                        new_beams[key] = max(new_beams[key], new_score)
                    else:
                        new_beams[key] = new_score

            sorted_beams = sorted(
                new_beams.items(), key=lambda x: x[1], reverse=True
            )[: self.beam_width]

            beams = []
            for prefix, score in sorted_beams:
                last_char = (
                    VOCAB.index(prefix[-1]) if prefix and prefix[-1] in VOCAB else -1
                )
                beams.append((prefix, last_char, score))

        results = [
            (prefix.strip(), score) for prefix, _, score in beams if prefix.strip()
        ]
        return results if results else [("", 0.0)]

    def decode_with_smoothing(
        self, log_probs: np.ndarray, use_beam_search: bool = True
    ) -> tuple[str, float]:
        """
        Decode with temporal smoothing using majority voting.

        Args:
            log_probs: (seq_len, num_classes) log probabilities
            use_beam_search: whether to use beam search or greedy

        Returns:
            Tuple of (smoothed_text, confidence)
        """
        if use_beam_search:
            results = self.beam_search_decode(log_probs)
            text, confidence = results[0]
        else:
            text, confidence = self.greedy_decode(log_probs)

        if confidence < self.confidence_threshold:
            text = ""

        # Add to history for smoothing
        self.prediction_history.append(text)
        if len(self.prediction_history) > self.smoothing_window:
            self.prediction_history = self.prediction_history[-self.smoothing_window:]

        # Majority voting on recent predictions
        if len(self.prediction_history) >= self.smoothing_window:
            counter = Counter(self.prediction_history)
            smoothed_text = counter.most_common(1)[0][0]
            return smoothed_text, confidence

        return text, confidence

    def reset(self) -> None:
        """Reset prediction history."""
        self.prediction_history.clear()
