"""Tests du suivi de main (MediaPipe).

Attention : on ne peut pas tester la detection d'une VRAIE main sans camera.
On verifie donc l'integration (chargement, contrat de sortie, robustesse),
pas la qualite de la detection. Celle-ci se mesure avec tools/live_eval.py.
"""
import os

import numpy as np
import pytest

from magicpaper.config import HAND_TASK_PATH
from magicpaper.hands import HandResult, HandTracker, Smoother

modele_present = os.path.exists(HAND_TASK_PATH)


def test_hand_result_par_defaut():
    r = HandResult(found=False)
    assert r.tip_px is None and r.landmarks_px is None


@pytest.mark.skipif(not modele_present, reason="hand_landmarker.task absent")
def test_tracker_se_charge():
    t = HandTracker(download=False)
    try:
        assert t.available, t.reason
    finally:
        t.close()


@pytest.mark.skipif(not modele_present, reason="hand_landmarker.task absent")
def test_aucune_main_sur_image_unie():
    t = HandTracker(download=False)
    try:
        r = t.detect(np.full((480, 640, 3), 200, np.uint8), 0)
        assert isinstance(r, HandResult)
        assert not r.found
    finally:
        t.close()


@pytest.mark.skipif(not modele_present, reason="hand_landmarker.task absent")
def test_horodatages_strictement_croissants():
    """MediaPipe en mode VIDEO refuse un horodatage qui recule."""
    t = HandTracker(download=False)
    img = np.full((240, 320, 3), 180, np.uint8)
    try:
        for ts in (100, 100, 50, 10):
            assert not t.detect(img, ts).found      # ne doit pas lever
    finally:
        t.close()


def test_tracker_sans_modele_ne_plante_pas(tmp_out):
    t = HandTracker(model_path=os.path.join(tmp_out, "absent.task"),
                    download=False)
    assert not t.available and t.reason
    assert not t.detect(np.zeros((10, 10, 3), np.uint8)).found
    t.close()


def test_detect_image_none():
    t = HandTracker(download=False)
    try:
        assert not t.detect(None).found
    finally:
        t.close()


def test_smoother_premiere_valeur():
    s = Smoother(alpha=0.5)
    assert s.update((3.0, 4.0)) == (3.0, 4.0)
