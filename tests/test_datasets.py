"""Tests de la fabrication du jeu de donnees."""
import numpy as np
import pytest

from magicpaper.config import CLASSES, NUM_CLASSES
from magicpaper.datasets import (SAFE_NAMES, augment, build_dataset, canonical,
                                 make_synthetic, to_binary)
from magicpaper.strokes import render_glyph


def test_canonical_normalise_en_28x28():
    img = render_glyph("3", 64, np.random.default_rng(0))
    out = canonical(img)
    assert out.shape == (28, 28) and out.dtype == np.uint8
    assert out.max() == 255 and out.min() == 0
    # l'image est quasi binaire : le redimensionnement laisse quelques
    # pixels intermediaires sur le contour du trait (anticrenelage)
    intermediaires = ((out > 20) & (out < 235)).mean()
    assert intermediaires < 0.30


def test_canonical_inverse_les_images_fond_clair():
    """Une image encre noire sur fond blanc doit donner encre blanche."""
    clair = render_glyph("3", 64, np.random.default_rng(0), ink=0,
                         background=255)
    out = canonical(clair)
    assert out is not None
    bord = np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])
    assert bord.mean() < 40, "le fond doit etre noir apres normalisation"


def test_canonical_image_vide():
    assert canonical(np.zeros((32, 32), np.uint8)) is None


@pytest.mark.parametrize("symbole", CLASSES)
def test_make_synthetic(symbole):
    imgs = make_synthetic(symbole, 5, seed=0)
    assert len(imgs) == 5
    for im in imgs:
        assert im.shape == (28, 28) and im.max() == 255


def test_make_synthetic_varie():
    imgs = make_synthetic("8", 6, seed=1)
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    identiques = sum(np.array_equal(imgs[i], imgs[j]) for i, j in pairs)
    assert identiques == 0, "les exemples synthetiques doivent differer"


def test_augment_garde_la_forme():
    rng = np.random.default_rng(0)
    base = canonical(render_glyph("5", 48, rng))
    for _ in range(25):
        out = augment(base, rng)
        assert out.shape == (28, 28) and out.dtype == np.uint8
        assert out.max() == 255, "l'augmentation ne doit pas effacer le symbole"


def test_augment_modifie_vraiment():
    rng = np.random.default_rng(7)
    base = canonical(render_glyph("5", 48, rng))
    differents = sum(not np.array_equal(base, augment(base, rng))
                     for _ in range(10))
    assert differents >= 8


def test_to_binary():
    img = np.zeros((20, 20), np.uint8)
    img[5:15, 5:15] = 200
    b = to_binary(img)
    assert set(np.unique(b)).issubset({0, 255})


def test_noms_de_dossiers_valides_sous_windows():
    interdits = set('<>:"/\\|?*')
    for nom in SAFE_NAMES.values():
        assert not (set(nom) & interdits), nom
    assert len(set(SAFE_NAMES.values())) == NUM_CLASSES


def test_build_dataset_sans_sources_externes():
    """Meme sans MNIST ni HASYv2, les 16 classes doivent exister."""
    b = build_dataset(per_class=12, use_hasy=False, use_mnist=False,
                      verbose=False, seed=0)
    assert b.train_x.shape[1:] == (28, 28)
    assert len(b.train_y) == 12 * NUM_CLASSES
    assert sorted(set(b.train_y.tolist())) == list(range(NUM_CLASSES))
    assert len(b.val_y) > 0
    for c in range(NUM_CLASSES):
        assert (b.train_y == c).sum() == 12


def test_build_dataset_classes_equilibrees():
    b = build_dataset(per_class=10, use_hasy=False, use_mnist=False,
                      verbose=False, seed=1)
    comptes = np.bincount(b.train_y, minlength=NUM_CLASSES)
    assert comptes.min() == comptes.max() == 10
