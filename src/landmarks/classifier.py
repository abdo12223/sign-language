"""Small PyTorch classifier for MediaPipe hand landmark features."""

import torch
from torch import nn


class LandmarkClassifier(nn.Module):
    """Classify 63 normalized hand landmark values into ASL alphabet classes."""

    def __init__(self, input_size: int = 63, num_classes: int = 26):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)
