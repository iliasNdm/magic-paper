"""Tests des outils (capture d'ecriture, evaluation en direct)."""
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import capture_handwriting as ch           # noqa: E402
from live_eval import EvalResult, LiveEvaluator, Trial, save  # noqa: E402

from magicpaper.boxes import find_boxes, sort_boxes_grid       # noqa: E402
from magicpaper.config import CLASSES                          # noqa: E402
from magicpaper.press import PressEvent                        # noqa: E402
from magicpaper.sheet import (detect_sheet, homography_from_corners,
                              warp_sheet)                      # noqa: E402

from conftest import needs_model                               # noqa: E402


# ------------------------------------------------- capture de l'ecriture
def test_disposition_a_plat_couvre_les_16_classes():
    assert sorted(ch.flat_layout()) == sorted(CLASSES)


def test_save_batch_cree_un_dossier_par_classe(tmp_out, scene):
    dossier = os.path.join(tmp_out, "hw_test")
    shutil.rmtree(dossier, ignore_errors=True)
    warped = warp_sheet(scene.frame,
                        homography_from_corners(detect_sheet(scene.frame)))
    cases = sort_boxes_grid(find_boxes(warped))
    ecrits = ch.save_batch(warped, cases, ch.flat_layout(), dossier)
    assert len(ecrits) == 16
    c = ch.counts(dossier)
    assert all(n == 1 for n in c.values()), c


def test_deux_captures_ne_secrasent_pas(tmp_out, scene):
    dossier = os.path.join(tmp_out, "hw_test2")
    shutil.rmtree(dossier, ignore_errors=True)
    warped = warp_sheet(scene.frame,
                        homography_from_corners(detect_sheet(scene.frame)))
    cases = sort_boxes_grid(find_boxes(warped))
    for _ in range(3):
        ch.save_batch(warped, cases, ch.flat_layout(), dossier)
    assert all(n == 3 for n in ch.counts(dossier).values())


def test_images_capturees_sont_relisibles(tmp_out, scene):
    import cv2
    dossier = os.path.join(tmp_out, "hw_test3")
    shutil.rmtree(dossier, ignore_errors=True)
    warped = warp_sheet(scene.frame,
                        homography_from_corners(detect_sheet(scene.frame)))
    cases = sort_boxes_grid(find_boxes(warped))
    ecrits = ch.save_batch(warped, cases, ch.flat_layout(), dossier)
    for p in ecrits:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        assert img is not None and img.shape == (28, 28)


def test_donnees_capturees_utilisables_pour_reentrainer(tmp_out, scene):
    from magicpaper.datasets import build_dataset
    dossier = os.path.join(tmp_out, "hw_test4")
    shutil.rmtree(dossier, ignore_errors=True)
    warped = warp_sheet(scene.frame,
                        homography_from_corners(detect_sheet(scene.frame)))
    cases = sort_boxes_grid(find_boxes(warped))
    for _ in range(2):
        ch.save_batch(warped, cases, ch.flat_layout(), dossier)
    b = build_dataset(per_class=6, use_hasy=False, use_mnist=False,
                      extra_dir=dossier, verbose=False)
    assert b.sources["5"].get("perso") == 2


# -------------------------------------------------- evaluation en direct
def evaluateur(trials=5):
    e = LiveEvaluator(["1", "2", "3", "+"], trials=trials, timeout=5.0, seed=1)
    e.next_trial(0.0)
    return e


def test_consigne_tiree_parmi_les_touches():
    e = evaluateur()
    assert e.current in ["1", "2", "3", "+"]


def test_appui_juste():
    e = evaluateur()
    t = e.on_press(PressEvent(e.current, 0, 1.0, 0.5), 1.0)
    assert t.correct and t.delay == pytest.approx(1.0)


def test_appui_faux():
    e = evaluateur()
    faux = "9"
    t = e.on_press(PressEvent(faux, 0, 2.0, 0.5), 2.0)
    assert not t.correct and t.pressed == faux


def test_abandon_apres_le_delai():
    e = evaluateur()
    assert e.check_timeout(1.0) is None
    t = e.check_timeout(6.0)
    assert t is not None and t.timeout and not t.correct


def test_le_nombre_dessais_est_respecte():
    e = evaluateur(trials=7)
    for i in range(20):
        if e.finished:
            break
        e.on_press(PressEvent(e.current, 0, float(i), 0.5), float(i))
    assert e.finished and len(e.result.trials) == 7


def test_pas_deux_fois_la_meme_consigne_de_suite():
    e = LiveEvaluator(["1", "2", "3", "+"], trials=40, timeout=5.0, seed=3)
    e.next_trial(0.0)
    consignes = []
    t = 0.0
    while not e.finished:
        consignes.append(e.current)
        t += 1.0
        e.on_press(PressEvent(e.current, 0, t, 0.5), t)
    assert all(a != b for a, b in zip(consignes, consignes[1:]))


def test_statistiques():
    r = EvalResult()
    r.trials = [Trial(1, "1", "1", True, 1.0),
                Trial(2, "2", "3", False, 2.0),
                Trial(3, "3", "", False, 5.0, timeout=True)]
    s = r.summary()
    assert s["essais"] == 3 and s["justes"] == 1
    assert s["faux"] == 1 and s["abandons"] == 1
    assert s["taux_de_reussite"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["delai_moyen_s"] == pytest.approx(1.5)


def test_sauvegarde_json_et_graphique(tmp_out):
    r = EvalResult(mode="test")
    r.trials = [Trial(i, "1", "1", True, 1.0 + i * 0.1) for i in range(6)]
    chemins = save(r, os.path.join(tmp_out, "eval"))
    assert os.path.exists(chemins["json"])
    assert os.path.getsize(chemins["png"]) > 5000


def test_graphique_avec_delais_identiques(tmp_out):
    """Cas limite : tous les delais egaux (histogramme degenere)."""
    r = EvalResult(mode="test")
    r.trials = [Trial(i, "1", "1", True, 1.2) for i in range(5)]
    chemins = save(r, os.path.join(tmp_out, "eval2"))
    assert os.path.exists(chemins["png"])


def test_resultat_vide():
    r = EvalResult()
    s = r.summary()
    assert s["essais"] == 0 and s["delai_moyen_s"] is None


@needs_model
@pytest.mark.slow
def test_simulation_courte():
    """Le protocole complet sur 4 appuis simules."""
    from live_eval import simulate
    res = simulate(trials=4, seed=2, verbose=False)
    assert len(res.trials) == 4
    assert res.n_correct == 4, [t.__dict__ for t in res.trials]
    assert all(0.5 < t.delay < 5.0 for t in res.trials)


# ------------------------------------------------- outils reproductibles
def test_les_outils_sont_importables():
    """Chaque outil doit s'importer sans effet de bord (pas de camera ouverte)."""
    import importlib
    for nom in ("live_eval", "capture_handwriting", "eval_pipeline",
                "make_demo", "robustness", "reproduce_all"):
        mod = importlib.import_module(nom)
        assert mod.__doc__, f"{nom} doit avoir une docstring"


def test_robustness_une_condition():
    """Le balayage de robustesse tourne et renvoie des chiffres coherents."""
    from conftest import needs_model
    import os
    from magicpaper.config import MODEL_PATH
    if not os.path.exists(MODEL_PATH):
        pytest.skip("modele non entraine")
    from robustness import one_condition
    from magicpaper.classify import Classifier
    r = one_condition(Classifier(), n_scenes=3, seed0=9000,
                      blur=0.8, noise=4.0, tilt=1.0)
    assert r["scenes"] == 3
    assert r["feuilles_trouvees"] <= 3
    assert r["exactitude"] is None or 0.0 <= r["exactitude"] <= 1.0
