"""Petit CNN pour classer 16 symboles manuscrits (28x28, niveaux de gris).

Volontairement petit : tout doit tourner sur un CPU.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_CLASSES


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2),                      # 28 -> 14
            nn.Dropout(dropout * 0.5),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2),                      # 14 -> 7
            nn.Dropout(dropout * 0.5),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: nn.Module, path: str, meta: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(),
                "meta": meta or {}}, path)


def load_model(path: str, device: str = "cpu") -> Tuple[SmallCNN, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    model = SmallCNN()
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    model.eval()
    return model, blob.get("meta", {})
