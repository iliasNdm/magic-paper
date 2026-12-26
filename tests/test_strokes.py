"""Tests du generateur de glyphes manuscrits."""
import numpy as np
import pytest

from magicpaper.config import CLASSES
from magicpaper.strokes import GLYPHS, render_glyph


def test_toutes_les_classes_ont_un_glyphe():
    assert set(GLYPHS) == set(CLASSES)


@pytest.mark.parametrize("symbole", CLASSES)
def test_rendu_non_vide(symbole):
    img = render_glyph(symbole, 28, np.random.default_rng(0))
    assert img.shape == (28, 28)
    assert img.dtype == np.uint8
    assert img.max() > 80, "le glyphe doit contenir de l'encre"
    encre = (img > 60).mean()
    assert 0.02 < encre < 0.65, f"proportion d'encre invraisemblable : {encre}"


@pytest.mark.parametrize("symbole", CLASSES)
def test_glyphe_dans_le_cadre(symbole):
    """Rien ne doit toucher le bord : le symbole est entierement visible."""
    img = render_glyph(symbole, 64, np.random.default_rng(1), rotate_deg=0.0,
                       slant=0.0)
    bord = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    assert bord.max() < 40


def test_meme_graine_meme_image():
    a = render_glyph("5", 28, np.random.default_rng(3))
    b = render_glyph("5", 28, np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_graines_differentes_images_differentes():
    a = render_glyph("5", 28, np.random.default_rng(3))
    b = render_glyph("5", 28, np.random.default_rng(99))
    assert not np.array_equal(a, b)


def test_symbole_inconnu():
    with pytest.raises(KeyError):
        render_glyph("@", 28)


def test_encre_sur_fond_inverse():
    img = render_glyph("1", 32, np.random.default_rng(0), ink=0, background=255)
    coins = [img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]]
    assert min(coins) > 200, "le fond doit etre clair"
