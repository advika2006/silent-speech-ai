"""
Silent Speech Recognition Model Architecture
CNN (EfficientNet/MobileNet) + BiLSTM + Transformer Attention + CTC Decoder

This model processes sequences of lip ROI frames and outputs character-level
predictions using CTC loss for alignment-free training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer attention."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CNNFeatureExtractor(nn.Module):
    """
    Lightweight CNN feature extractor for lip ROI images.
    Uses depthwise separable convolutions for efficiency (MobileNet-style).
    """

    def __init__(self, output_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1 -> 32 channels
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2: 32 -> 64 channels (depthwise separable)
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32),
            nn.Conv2d(32, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3: 64 -> 128 channels (depthwise separable)
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, groups=64),
            nn.Conv2d(64, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 4: 128 -> 256 channels (depthwise separable)
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128),
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(256, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, channels, height, width)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(self.fc(x))
        return x


class LandmarkFeatureExtractor(nn.Module):
    """
    Extract features from lip landmark coordinates.
    Processes 40 lip landmark points (x, y) = 80 values.
    """

    def __init__(self, input_dim: int = 80, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SilentSpeechModel(nn.Module):
    """
    Full Silent Speech Recognition Model.

    Architecture:
        CNN Feature Extraction → Landmark Feature Extraction →
        Feature Fusion → BiLSTM → Transformer Attention → CTC Output

    Args:
        num_classes: Number of output characters (alphabet + blank + space)
        cnn_output_dim: CNN feature dimension
        landmark_dim: Landmark feature dimension
        hidden_dim: BiLSTM hidden dimension
        num_lstm_layers: Number of BiLSTM layers
        num_attention_heads: Number of transformer attention heads
        num_transformer_layers: Number of transformer encoder layers
        dropout: Dropout rate
    """

    VOCAB = list(" ABCDEFGHIJKLMNOPQRSTUVWXYZ'")  # 27 chars + blank
    BLANK_IDX = 0

    def __init__(
        self,
        num_classes: int = 28,
        cnn_output_dim: int = 256,
        landmark_dim: int = 128,
        hidden_dim: int = 256,
        num_lstm_layers: int = 2,
        num_attention_heads: int = 8,
        num_transformer_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # Feature extractors
        self.cnn_extractor = CNNFeatureExtractor(output_dim=cnn_output_dim)
        self.landmark_extractor = LandmarkFeatureExtractor(output_dim=landmark_dim)

        # Feature fusion
        fused_dim = cnn_output_dim + landmark_dim
        self.fusion_fc = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # BiLSTM for temporal modeling
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0,
        )

        # Project BiLSTM output (2 * hidden_dim) to hidden_dim for transformer
        self.lstm_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Positional encoding for transformer
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=dropout)

        # Transformer encoder for attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )

        # CTC output layer
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        lip_images: torch.Tensor,
        landmarks: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            lip_images: (batch, seq_len, 1, H, W) grayscale lip ROI images
            landmarks: (batch, seq_len, 80) lip landmark coordinates

        Returns:
            log_probs: (seq_len, batch, num_classes) log probabilities for CTC
        """
        batch_size, seq_len = lip_images.shape[:2]

        # Extract CNN features for each frame
        lip_flat = lip_images.view(batch_size * seq_len, *lip_images.shape[2:])
        cnn_features = self.cnn_extractor(lip_flat)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)

        # Extract landmark features
        landmark_flat = landmarks.view(batch_size * seq_len, -1)
        lm_features = self.landmark_extractor(landmark_flat)
        lm_features = lm_features.view(batch_size, seq_len, -1)

        # Fuse features
        fused = torch.cat([cnn_features, lm_features], dim=-1)
        fused = self.fusion_fc(fused)

        # BiLSTM
        lstm_out, _ = self.bilstm(fused)
        lstm_out = self.lstm_proj(lstm_out)

        # Transformer attention
        transformer_in = self.pos_encoder(lstm_out)
        transformer_out = self.transformer_encoder(transformer_in)

        # CTC output
        logits = self.output_fc(transformer_out)
        log_probs = F.log_softmax(logits, dim=-1)

        # CTC expects (seq_len, batch, classes)
        log_probs = log_probs.permute(1, 0, 2)

        return log_probs

    @staticmethod
    def decode_ctc_greedy(log_probs: torch.Tensor) -> list[str]:
        """Greedy CTC decoding."""
        predictions = log_probs.argmax(dim=-1).T  # (batch, seq_len)
        results = []
        vocab = ["-"] + list(" ABCDEFGHIJKLMNOPQRSTUVWXYZ'")

        for pred in predictions:
            chars = []
            prev = -1
            for idx in pred:
                idx = idx.item()
                if idx != 0 and idx != prev:  # Skip blank and repeated
                    if idx < len(vocab):
                        chars.append(vocab[idx])
                prev = idx
            results.append("".join(chars).strip())
        return results

    @staticmethod
    def decode_ctc_beam(
        log_probs: torch.Tensor, beam_width: int = 10
    ) -> list[str]:
        """
        Beam search CTC decoding for better accuracy.
        """
        vocab = ["-"] + list(" ABCDEFGHIJKLMNOPQRSTUVWXYZ'")
        batch_size = log_probs.shape[1]
        results = []

        for b in range(batch_size):
            probs = log_probs[:, b, :].exp()
            # beams: list of (prefix, last_char, score)
            beams = [("", -1, 1.0)]

            for t in range(probs.shape[0]):
                new_beams: dict[str, float] = {}

                for prefix, last_char, score in beams:
                    for c in range(probs.shape[1]):
                        p = probs[t, c].item()
                        new_score = score * p

                        if c == 0:  # blank
                            key = prefix
                        elif c == last_char:
                            key = prefix
                        else:
                            key = prefix + (vocab[c] if c < len(vocab) else "")

                        if key in new_beams:
                            new_beams[key] = max(new_beams[key], new_score)
                        else:
                            new_beams[key] = new_score

                # Keep top beams
                sorted_beams = sorted(
                    new_beams.items(), key=lambda x: x[1], reverse=True
                )[:beam_width]
                beams = [
                    (prefix, ord(prefix[-1]) if prefix else -1, score)
                    for prefix, score in sorted_beams
                ]

            results.append(beams[0][0].strip() if beams else "")

        return results


def create_model(device: str = "cpu") -> SilentSpeechModel:
    """Create and return the model."""
    model = SilentSpeechModel()
    model = model.to(device)
    return model


def get_model_summary(model: SilentSpeechModel) -> dict:
    """Get model parameter summary."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "model_size_mb": total_params * 4 / (1024 * 1024),
    }
