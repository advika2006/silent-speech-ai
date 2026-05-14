"""
Training script for the Silent Speech Recognition model.

Supports:
- Phase 1: Word classification training
- Phase 2: Sentence recognition training
- Phase 3: Fine-tuning with custom data

Uses CTC loss for alignment-free training with learning rate scheduling
and early stopping.
"""

import os
import sys
import time
import json
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
except ImportError:
    print("PyTorch is required for training. Install with: pip install torch")
    sys.exit(1)

from ai_model.models.lip_reading_model import SilentSpeechModel, get_model_summary
from ai_model.preprocessing.data_pipeline import create_data_loaders


class Trainer:
    """Model trainer with CTC loss, LR scheduling, and checkpointing."""

    def __init__(
        self,
        model: SilentSpeechModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cpu",
        learning_rate: float = 1e-3,
        checkpoint_dir: str = "checkpoints",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        # CTC Loss
        self.ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=1e-4
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )

        # Training state
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.history: list[dict] = []

    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in self.train_loader:
            lip_images = batch["lip_images"].to(self.device)
            landmarks = batch["landmarks"].to(self.device)
            labels = batch["label"].to(self.device)
            label_lengths = batch["label_length"].to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            log_probs = self.model(lip_images, landmarks)

            # CTC loss
            input_lengths = torch.full(
                (lip_images.size(0),), log_probs.size(0), dtype=torch.long
            ).to(self.device)

            loss = self.ctc_loss(log_probs, labels, input_lengths, label_lengths)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        self.scheduler.step()

        avg_loss = total_loss / max(num_batches, 1)
        return {
            "train_loss": avg_loss,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        correct = 0
        total = 0

        for batch in self.val_loader:
            lip_images = batch["lip_images"].to(self.device)
            landmarks = batch["landmarks"].to(self.device)
            labels = batch["label"].to(self.device)
            label_lengths = batch["label_length"].to(self.device)

            log_probs = self.model(lip_images, landmarks)

            input_lengths = torch.full(
                (lip_images.size(0),), log_probs.size(0), dtype=torch.long
            ).to(self.device)

            loss = self.ctc_loss(log_probs, labels, input_lengths, label_lengths)

            if not (torch.isnan(loss) or torch.isinf(loss)):
                total_loss += loss.item()
                num_batches += 1

            # Decode and check accuracy
            decoded = SilentSpeechModel.decode_ctc_greedy(log_probs)
            for pred, gt_text in zip(decoded, batch["text"]):
                total += 1
                if pred.strip().upper() == gt_text.strip().upper():
                    correct += 1

        avg_loss = total_loss / max(num_batches, 1)
        accuracy = correct / max(total, 1)

        return {"val_loss": avg_loss, "accuracy": accuracy}

    def train(
        self,
        num_epochs: int = 50,
        patience: int = 10,
        save_every: int = 5,
    ) -> list[dict]:
        """
        Full training loop with early stopping.

        Args:
            num_epochs: Maximum number of epochs
            patience: Early stopping patience
            save_every: Save checkpoint every N epochs

        Returns:
            Training history
        """
        summary = get_model_summary(self.model)
        print(f"\nModel Summary:")
        print(f"  Parameters: {summary['total_parameters']:,}")
        print(f"  Size: {summary['model_size_mb']:.1f} MB")
        print(f"  Device: {self.device}")
        print(f"\nStarting training for {num_epochs} epochs...\n")

        for epoch in range(num_epochs):
            self.epoch = epoch + 1
            start_time = time.time()

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            elapsed = time.time() - start_time

            # Log
            metrics = {
                "epoch": self.epoch,
                **train_metrics,
                **val_metrics,
                "time": elapsed,
            }
            self.history.append(metrics)

            print(
                f"Epoch {self.epoch:3d}/{num_epochs} | "
                f"Train Loss: {train_metrics['train_loss']:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Accuracy: {val_metrics['accuracy']:.2%} | "
                f"LR: {train_metrics['lr']:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Save checkpoint
            if self.epoch % save_every == 0:
                self._save_checkpoint(f"checkpoint_epoch_{self.epoch}.pt")

            # Early stopping
            if val_metrics["val_loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["val_loss"]
                self.patience_counter = 0
                self._save_checkpoint("best_model.pt")
                print(f"  → New best model saved!")
            else:
                self.patience_counter += 1
                if self.patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {self.epoch}")
                    break

        # Save final model
        self._save_checkpoint("final_model.pt")
        self._save_history()

        print(f"\nTraining complete! Best val loss: {self.best_val_loss:.4f}")
        return self.history

    def _save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(
            {
                "epoch": self.epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_val_loss": self.best_val_loss,
            },
            path,
        )

    def _save_history(self) -> None:
        """Save training history to JSON."""
        path = os.path.join(self.checkpoint_dir, "training_history.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)


def main():
    """Main training entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Train Silent Speech Model")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu/cuda/auto)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--sequence-length", type=int, default=25)
    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")

    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
    )

    # Create model
    model = SilentSpeechModel()

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
    )

    # Train
    trainer.train(num_epochs=args.epochs, patience=args.patience)


if __name__ == "__main__":
    main()
