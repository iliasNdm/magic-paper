"""Inference : image de case -> symbole + confiance."""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .boxes import Box, extract_symbol
from .config import CLASSES, MODEL_PATH
from .model import SmallCNN, load_model


class Classifier:
    """Enveloppe autour du CNN : prend des imagettes 28x28, rend des symboles."""

    def __init__(self, model_path: str = MODEL_PATH, device: str = "cpu",
                 threads: int = 1):
        self.device = device
        self.classes = list(CLASSES)
        if threads > 0:
            torch.set_num_threads(threads)
        if os.path.exists(model_path):
            self.model, self.meta = load_model(model_path, device)
            self.trained = True
        else:                      # repli : modele non entraine (tests unitaires)
            self.model = SmallCNN().to(device)
            self.model.eval()
            self.meta = {}
            self.trained = False
        self.model_path = model_path

    @property
    def val_accuracy(self) -> Optional[float]:
        return self.meta.get("val_accuracy")

    @torch.no_grad()
    def predict_batch(self, images: Sequence[np.ndarray]
                      ) -> List[Tuple[str, float]]:
        """Liste d'imagettes 28x28 uint8 -> [(symbole, confiance), ...]."""
        if not images:
            return []
        arr = np.stack([np.asarray(im, dtype=np.uint8) for im in images])
        x = torch.from_numpy(arr).float().div_(255.0).unsqueeze(1).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        conf, idx = probs.max(dim=1)
        return [(self.classes[int(i)], float(c))
                for i, c in zip(idx.numpy(), conf.numpy())]

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        return self.predict_batch([image])[0]

    @torch.no_grad()
    def probabilities(self, image: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(image, dtype=np.uint8)).float()
        x = x.div_(255.0).unsqueeze(0).unsqueeze(0).to(self.device)
        return F.softmax(self.model(x), dim=1).numpy()[0]

    def classify_boxes(self, warped: np.ndarray, boxes: Sequence[Box]
                       ) -> List[Tuple[str, float]]:
        """Decoupe puis classe chaque case de la feuille redressee."""
        crops = []
        valid = []
        for i, box in enumerate(boxes):
            crop = extract_symbol(warped, box)
            if crop is not None:
                crops.append(crop)
                valid.append(i)
        results: List[Tuple[str, float]] = [("?", 0.0)] * len(boxes)
        for i, res in zip(valid, self.predict_batch(crops)):
            results[i] = res
        return results
