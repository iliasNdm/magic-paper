"""Tests des graphiques (ils doivent se generer sans fenetre)."""
import os

import numpy as np

from magicpaper.charts import (confusion_matrix, plot_confusion,
                               plot_history, plot_per_class_accuracy,
                               save_history)
from magicpaper.config import NUM_CLASSES


HISTORIQUE = {
    "train_loss": [2.1, 1.2, 0.8, 0.6],
    "val_loss": [1.9, 1.0, 0.7, 0.5],
    "train_acc": [0.3, 0.6, 0.8, 0.9],
    "val_acc": [0.35, 0.65, 0.85, 0.92],
}


def test_confusion_matrix():
    m = confusion_matrix([0, 1, 1, 2], [0, 1, 2, 2])
    assert m.shape == (NUM_CLASSES, NUM_CLASSES)
    assert m[0, 0] == 1 and m[1, 1] == 1 and m[1, 2] == 1 and m[2, 2] == 1
    assert m.sum() == 4


def test_plot_history(tmp_out):
    p = plot_history(HISTORIQUE, os.path.join(tmp_out, "courbes.png"))
    assert os.path.exists(p) and os.path.getsize(p) > 5000


def test_plot_confusion(tmp_out):
    m = np.eye(NUM_CLASSES, dtype=np.int64) * 10
    m[0, 1] = 3
    p = plot_confusion(m, os.path.join(tmp_out, "confusion.png"))
    assert os.path.exists(p) and os.path.getsize(p) > 5000


def test_plot_per_class(tmp_out):
    m = np.eye(NUM_CLASSES, dtype=np.int64) * 10
    p = plot_per_class_accuracy(m, os.path.join(tmp_out, "par_classe.png"))
    assert os.path.exists(p)


def test_save_history(tmp_out):
    import json
    p = save_history(HISTORIQUE, os.path.join(tmp_out, "hist.json"))
    with open(p, encoding="utf-8") as fh:
        assert json.load(fh)["val_acc"] == HISTORIQUE["val_acc"]


def test_matrice_vide_ne_plante_pas(tmp_out):
    m = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    assert os.path.exists(plot_confusion(
        m, os.path.join(tmp_out, "vide.png")))


def test_entrainement_dessai_nicrase_pas_les_rapports(tmp_out):
    """Un entrainement vers un autre modele ecrit ses graphiques a part.

    Garde-fou : un petit entrainement de verification avait ecrase les
    courbes et la matrice de confusion de l'entrainement de reference.
    """
    import inspect

    from magicpaper import train as train_mod
    from magicpaper.config import MODEL_PATH, REPORTS_DIR

    source = inspect.getsource(train_mod.train)
    assert "report_dir" in source
    assert "REPORTS_DIR" in source
    # la signature doit exposer report_dir
    params = inspect.signature(train_mod.train).parameters
    assert "report_dir" in params and params["report_dir"].default is None
    assert "out_path" in params and params["out_path"].default == MODEL_PATH
