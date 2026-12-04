"""Train and evaluate a small classifier on extracted MediaPipe features."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.landmarks.classifier import LandmarkClassifier


def load_split(path: Path) -> TensorDataset:
    data = np.load(path)
    features = torch.from_numpy(data["X"].astype(np.float32))
    labels = torch.from_numpy(data["y"].astype(np.int64))
    if len(features) == 0:
        raise ValueError(f"No extracted samples found in {path}")
    return TensorDataset(features, labels)


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            predictions = model(features).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/landmarks"))
    parser.add_argument("--output", type=Path, default=Path("runs/mediapipe_landmarks/best.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    train_data = load_split(args.data / "train.npz")
    valid_data = load_split(args.data / "valid.npz")
    test_data = load_split(args.data / "test.npz")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size)
    test_loader = DataLoader(test_data, batch_size=args.batch_size)

    model = LandmarkClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_valid_accuracy = -1.0
    patience, epochs_without_improvement = 12, 0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        valid_accuracy = accuracy(model, valid_loader, device)
        train_loss = total_loss / len(train_data)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss: {train_loss:.4f} | val_accuracy: {valid_accuracy:.4f}"
        )

        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": 63,
                    "num_classes": 26,
                    "best_valid_accuracy": best_valid_accuracy,
                },
                args.output,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping.")
                break

    checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_accuracy = accuracy(model, test_loader, device)
    print(f"Best validation accuracy: {best_valid_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Saved model: {args.output}")


if __name__ == "__main__":
    main()
