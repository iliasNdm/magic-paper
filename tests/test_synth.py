"""Tests du generateur de scenes synthetiques (il remplace la camera)."""
import os

import numpy as np
import pytest

from magicpaper.synth import (DEFAULT_LAYOUT, draw_finger, finger_path,
                              make_scene, make_sheet, random_corners,
                              render_video)


def test_disposition_par_defaut_contient_les_16_classes():
    from magicpaper.config import CLASSES
    symboles = [s for ligne in DEFAULT_LAYOUT for s in ligne]
    assert sorted(symboles) == sorted(CLASSES)


def test_make_sheet():
    feuille, cases, labels = make_sheet(rng=np.random.default_rng(0))
    assert feuille.shape == (1130, 800, 3)
    assert len(cases) == len(labels) == 16
    # les cases ne doivent pas se chevaucher
    for i, a in enumerate(cases):
        for b in cases[i + 1:]:
            recouvre = (a.x < b.x + b.w and b.x < a.x + a.w
                        and a.y < b.y + b.h and b.y < a.y + a.h)
            assert not recouvre


def test_scene_reproductible():
    a = make_scene(seed=5)
    b = make_scene(seed=5)
    assert np.array_equal(a.frame, b.frame)


def test_scenes_differentes_selon_la_graine():
    assert not np.array_equal(make_scene(seed=5).frame,
                              make_scene(seed=6).frame)


def test_scene_a_la_bonne_taille():
    sc = make_scene(seed=1, frame_w=640, frame_h=480)
    assert sc.frame.shape == (480, 640, 3)
    assert sc.corners.shape == (4, 2)


def test_key_center():
    sc = make_scene(seed=2)
    assert sc.key_center("5") is not None
    assert sc.key_center("@") is None


def test_random_corners_dans_le_cadre():
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = random_corners(1280, 720, rng)
        assert c[:, 0].min() >= 0 and c[:, 0].max() < 1280
        assert c[:, 1].min() >= 0 and c[:, 1].max() < 720


def test_finger_path_passe_par_les_touches():
    sc = make_scene(seed=3)
    chemin = finger_path(sc, ["1", "2"], fps=20, dwell_s=0.5)
    centre1 = np.array(sc.key_center("1"))
    centre2 = np.array(sc.key_center("2"))
    pts = np.array(chemin)
    assert np.linalg.norm(pts - centre1, axis=1).min() < 1.0
    assert np.linalg.norm(pts - centre2, axis=1).min() < 1.0


def test_finger_path_quitte_la_touche_entre_deux_appuis():
    """Indispensable : sans cela le second appui ne pourrait pas se declencher."""
    sc = make_scene(seed=3)
    chemin = finger_path(sc, ["1", "1"], fps=20, dwell_s=0.5)
    centre = np.array(sc.key_center("1"))
    d = np.linalg.norm(np.array(chemin) - centre, axis=1)
    proche = d < 100
    # il doit exister un moment ou le doigt est loin, entre deux passages
    premier = int(np.argmax(proche))
    dernier = len(proche) - 1 - int(np.argmax(proche[::-1]))
    assert (~proche[premier:dernier]).any()


def test_finger_path_symbole_absent():
    with pytest.raises(KeyError):
        finger_path(make_scene(seed=3), ["@"])


def test_draw_finger_modifie_limage():
    sc = make_scene(seed=4)
    avec = draw_finger(sc.frame, (640.0, 360.0))
    assert avec.shape == sc.frame.shape
    assert not np.array_equal(avec, sc.frame)


def test_render_video(tmp_out):
    sc = make_scene(seed=8)
    chemin = os.path.join(tmp_out, "mini.avi")
    path, info = render_video(chemin, sc, ["0"], fps=10, dwell_s=0.4,
                              lead_in_s=0.5)
    assert os.path.exists(path) and os.path.getsize(path) > 1000
    assert info["lead_frames"] == 5
    assert info["frame"][:5] == [None] * 5
    assert len(info["frame"]) == len(info["sheet"])

    import cv2
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == len(info["frame"])
