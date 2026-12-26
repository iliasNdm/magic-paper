"""Tests du redressement de la feuille (homographie)."""
import numpy as np
import pytest

from magicpaper.sheet import (ManualCorners, detect_sheet,
                              homography_from_corners, order_corners,
                              transform_points, warp_sheet)
from magicpaper.synth import make_scene


def test_order_corners():
    melange = np.array([[100, 300], [300, 100], [100, 100], [300, 300]],
                       dtype=np.float32)
    ordonne = order_corners(melange)
    attendu = np.array([[100, 100], [300, 100], [300, 300], [100, 300]],
                       dtype=np.float32)
    assert np.allclose(ordonne, attendu)


def test_order_corners_est_idempotent():
    pts = np.array([[10, 12], [200, 5], [210, 190], [4, 180]], np.float32)
    une = order_corners(pts)
    deux = order_corners(une)
    assert np.allclose(une, deux)


@pytest.mark.parametrize("graine", [0, 1, 2, 3, 4, 5, 6, 7])
def test_detection_des_coins(graine):
    """Les coins trouves doivent etre a quelques pixels de la verite."""
    sc = make_scene(seed=graine)
    coins = detect_sheet(sc.frame)
    assert coins is not None, "feuille non detectee"
    erreur = np.abs(coins - sc.corners).max()
    assert erreur < 15, f"erreur de {erreur:.1f} px sur les coins"


def test_detection_renvoie_none_sur_image_uniforme():
    assert detect_sheet(np.full((200, 200, 3), 128, np.uint8)) is None


def test_detection_image_vide():
    assert detect_sheet(np.zeros((0, 0, 3), np.uint8)) is None


def test_homographie_et_redressement(scene):
    coins = detect_sheet(scene.frame)
    H = homography_from_corners(coins)
    redresse = warp_sheet(scene.frame, H)
    assert redresse.shape[:2] == (1130, 800)
    # les 4 coins doivent arriver sur les 4 coins du rectangle
    projete = transform_points(H, coins)
    attendu = np.array([[0, 0], [799, 0], [799, 1129], [0, 1129]], np.float32)
    assert np.abs(projete - attendu).max() < 1.0


def test_transform_points_aller_retour(scene):
    H = homography_from_corners(detect_sheet(scene.frame))
    pts = np.array([[100.0, 200.0], [640.0, 360.0]], np.float32)
    aller = transform_points(H, pts)
    retour = transform_points(np.linalg.inv(H), aller)
    assert np.abs(retour - pts).max() < 0.01


def test_coins_manuels():
    m = ManualCorners()
    assert not m.complete
    for p in [(10, 10), (100, 12), (102, 90), (8, 88)]:
        m.add(*p)
    assert m.complete
    assert m.corners().shape == (4, 2)
    m.add(999, 999)                      # ignore au-dela de 4
    assert len(m.points) == 4
    m.reset()
    assert m.corners() is None
