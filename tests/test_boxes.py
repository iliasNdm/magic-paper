"""Tests de la detection des cases et de l'extraction des symboles."""
import numpy as np
import pytest

from magicpaper.boxes import (Box, binarize, extract_symbol, find_boxes,
                              normalize_symbol, sort_boxes_grid)
from magicpaper.sheet import detect_sheet, homography_from_corners, warp_sheet
from magicpaper.synth import make_scene


def redresse(sc):
    H = homography_from_corners(detect_sheet(sc.frame))
    return warp_sheet(sc.frame, H)


def test_box_geometrie():
    b = Box(10, 20, 30, 40)
    assert b.center == (25.0, 40.0)
    assert b.area == 1200
    assert b.contains(25, 40)
    assert not b.contains(5, 40)
    assert b.contains(5, 40, margin=6)
    assert b.as_tuple() == (10, 20, 30, 40)


def test_binarize_encre_blanche():
    img = np.full((60, 60), 230, np.uint8)
    img[20:40, 20:40] = 30                   # un trait sombre
    b = binarize(img)
    assert b[30, 30] == 255                  # encre -> blanc
    assert b[5, 5] == 0                      # papier -> noir


@pytest.mark.parametrize("graine", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_seize_cases_trouvees(graine):
    sc = make_scene(seed=graine)
    cases = find_boxes(redresse(sc))
    assert len(cases) == 16, f"{len(cases)} cases au lieu de 16"


def test_cases_au_bon_endroit(scene):
    cases = sort_boxes_grid(find_boxes(redresse(scene)))
    verite = np.array([b.center for b in scene.boxes])
    for c in cases:
        d = np.linalg.norm(verite - np.array(c.center), axis=1).min()
        assert d < 20, f"case decalee de {d:.1f} px"


def test_tri_en_grille(scene):
    cases = sort_boxes_grid(find_boxes(redresse(scene)))
    # 4 lignes de 4 : chaque ligne doit etre triee de gauche a droite
    for ligne in range(4):
        xs = [c.center[0] for c in cases[ligne * 4:(ligne + 1) * 4]]
        assert xs == sorted(xs)
    ys = [cases[i * 4].center[1] for i in range(4)]
    assert ys == sorted(ys)


def test_aucune_case_sur_feuille_blanche():
    blanc = np.full((1130, 800, 3), 245, np.uint8)
    assert find_boxes(blanc) == []


def test_normalize_symbol_garde_les_proportions():
    """Un trait vertical fin doit rester fin apres normalisation."""
    img = np.zeros((100, 100), np.uint8)
    img[20:80, 48:52] = 255                  # barre verticale 4 x 60
    out = normalize_symbol(img, size=28, inner=20)
    ys, xs = np.nonzero(out)
    largeur = xs.max() - xs.min() + 1
    hauteur = ys.max() - ys.min() + 1
    assert hauteur == 20, "le grand cote doit mesurer exactement `inner`"
    rapport_source = 4 / 60
    rapport_sortie = largeur / hauteur
    assert abs(rapport_sortie - rapport_source) < 0.12


def test_normalize_symbol_centre():
    img = np.zeros((100, 100), np.uint8)
    img[5:25, 5:25] = 255                    # carre en haut a gauche
    out = normalize_symbol(img, size=28, inner=20)
    ys, xs = np.nonzero(out)
    assert abs(xs.mean() - 13.5) < 2.5
    assert abs(ys.mean() - 13.5) < 2.5


def test_normalize_symbol_image_vide():
    assert normalize_symbol(np.zeros((40, 40), np.uint8)) is None


def test_extract_symbol_renvoie_une_image(scene):
    w = redresse(scene)
    cases = sort_boxes_grid(find_boxes(w))
    for case in cases:
        img = extract_symbol(w, case)
        assert img is not None
        assert img.shape == (28, 28)
        assert img.max() == 255
        # le trait du cadre ne doit pas etre dans l'imagette
        bord = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        assert bord.mean() < 60


def test_extract_symbol_case_minuscule(scene):
    w = redresse(scene)
    assert extract_symbol(w, Box(10, 10, 4, 4)) is None
