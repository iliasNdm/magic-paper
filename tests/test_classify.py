"""Tests du classifieur."""
import numpy as np
import pytest

from magicpaper.boxes import find_boxes, sort_boxes_grid
from magicpaper.classify import Classifier
from magicpaper.config import CLASSES
from magicpaper.datasets import canonical
from magicpaper.sheet import detect_sheet, homography_from_corners, warp_sheet
from magicpaper.strokes import render_glyph

from conftest import needs_model


def test_fonctionne_meme_sans_modele_entraine(tmp_out):
    import os
    clf = Classifier(os.path.join(tmp_out, "aucun_modele.pt"))
    assert not clf.trained
    img = np.zeros((28, 28), np.uint8)
    sym, conf = clf.predict(img)
    assert sym in CLASSES and 0.0 <= conf <= 1.0


def test_predict_batch_vide():
    assert Classifier().predict_batch([]) == []


def test_probabilites_somment_a_un():
    clf = Classifier()
    p = clf.probabilities(np.zeros((28, 28), np.uint8))
    assert p.shape == (len(CLASSES),)
    assert abs(float(p.sum()) - 1.0) < 1e-5


@needs_model
@pytest.mark.parametrize("symbole", CLASSES)
def test_reconnait_les_glyphes_synthetiques(symbole):
    """Sur 12 variantes dessinees, au moins 10 doivent etre correctes."""
    clf = Classifier()
    rng = np.random.default_rng(hash(symbole) % 1000)
    images = []
    for _ in range(12):
        img = canonical(render_glyph(symbole, 56, rng))
        if img is not None:
            images.append(img)
    preds = [s for s, _ in clf.predict_batch(images)]
    bons = sum(p == symbole for p in preds)
    assert bons >= 10, f"{symbole} : {bons}/12 ({preds})"


@needs_model
def test_classification_dune_feuille_complete(scene):
    clf = Classifier()
    warped = warp_sheet(scene.frame,
                        homography_from_corners(detect_sheet(scene.frame)))
    cases = sort_boxes_grid(find_boxes(warped))
    preds = clf.classify_boxes(warped, cases)
    symboles = [s for s, _ in preds]
    attendu = [s for ligne in scene.layout for s in ligne]
    assert symboles == attendu
    assert all(c > 0.5 for _, c in preds)


@needs_model
def test_metadonnees_du_modele():
    clf = Classifier()
    assert clf.trained
    assert clf.val_accuracy is not None and 0.5 < clf.val_accuracy <= 1.0
    assert clf.meta["classes"] == CLASSES
