"""Tests du reseau de neurones."""
import os

import numpy as np
import torch

from magicpaper.config import NUM_CLASSES
from magicpaper.model import SmallCNN, count_parameters, load_model, save_model


def test_forme_de_sortie():
    m = SmallCNN()
    x = torch.zeros(4, 1, 28, 28)
    assert m(x).shape == (4, NUM_CLASSES)


def test_nombre_de_parametres_raisonnable():
    n = count_parameters(SmallCNN())
    assert 50_000 < n < 2_000_000, f"{n} parametres"


def test_sauvegarde_et_rechargement(tmp_out):
    path = os.path.join(tmp_out, "modele_test.pt")
    m = SmallCNN()
    m.eval()
    save_model(m, path, {"val_accuracy": 0.5})
    m2, meta = load_model(path)
    assert meta["val_accuracy"] == 0.5
    x = torch.rand(2, 1, 28, 28)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_mode_eval_est_deterministe():
    m = SmallCNN()
    m.eval()
    x = torch.rand(1, 1, 28, 28)
    with torch.no_grad():
        assert torch.allclose(m(x), m(x))


def test_gradients_circulent():
    m = SmallCNN()
    x = torch.rand(2, 1, 28, 28)
    y = torch.tensor([0, 1])
    loss = torch.nn.functional.cross_entropy(m(x), y)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)
