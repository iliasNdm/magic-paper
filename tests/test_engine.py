"""Tests du moteur complet, et LE test de bout en bout : 12 + 7 = 19."""
import numpy as np
import pytest

from magicpaper.classify import Classifier
from magicpaper.engine import MagicPaperEngine
from magicpaper.headless import run_video
from magicpaper.pointer import PointerState, ScriptedPointer
from magicpaper.sound import SoundPlayer
from magicpaper.synth import make_scene

from conftest import needs_model


def moteur(dwell=0.5):
    return MagicPaperEngine(classifier=Classifier(),
                            sound=SoundPlayer(enabled=False),
                            dwell_seconds=dwell)


# ----------------------------------------------------------- bout en bout
@needs_model
def test_bout_en_bout_12_plus_7_egale_19(demo_video):
    """Le test de reference : une video, un doigt, le resultat 19.

    Parcours complet : lecture video -> detection de la feuille ->
    homographie -> detection des cases -> CNN -> verrouillage -> suivi du
    point -> appui par maintien -> calcul sans eval().
    """
    rapport, moteur_ = run_video(demo_video["path"], demo_video["frame"],
                                 dwell_seconds=0.5)

    assert rapport.locked, "la grille n'a jamais ete verrouillee"
    assert rapport.locked_at_frame < demo_video["lead_frames"], \
        "le verrouillage doit avoir lieu avant que la main entre"
    assert len(rapport.keys) == 16
    assert rapport.pressed_symbols == ["1", "2", "+", "7", "="]
    assert rapport.expression == "12+7"
    assert rapport.result == "19"
    assert rapport.error == ""


@needs_model
def test_bout_en_bout_toutes_les_touches_reconnues(demo_video):
    """Les 16 touches dessinees doivent etre lues correctement."""
    rapport, _ = run_video(demo_video["path"], demo_video["frame"])
    attendu = [s for ligne in demo_video["scene"].layout for s in ligne]
    assert rapport.keys == attendu


@needs_model
@pytest.mark.parametrize("sequence,expression,resultat", [
    (["9", "-", "4", "="], "9-4", "5"),
    (["3", "x", "3", "="], "3x3", "9"),
    (["8", "/", "2", "="], "8/2", "4"),
    (["5", "+", "5", "="], "5+5", "10"),
])
def test_bout_en_bout_autres_calculs(tmp_out, sequence, expression, resultat):
    from magicpaper.synth import render_video
    import os
    sc = make_scene(seed=11)
    path = os.path.join(tmp_out, "calc_" + "".join(
        c for c in expression if c.isalnum()) + ".avi")
    _, info = render_video(path, sc, sequence, fps=20, dwell_s=0.8, seed=3)
    rapport, _ = run_video(path, info["frame"])
    assert rapport.pressed_symbols == sequence
    assert rapport.expression == expression
    assert rapport.result == resultat


@needs_model
def test_bout_en_bout_division_par_zero(tmp_out):
    import os
    from magicpaper.synth import render_video
    sc = make_scene(seed=13)
    path = os.path.join(tmp_out, "div0.avi")
    _, info = render_video(path, sc, ["6", "/", "0", "="], fps=20,
                           dwell_s=0.8, seed=5)
    rapport, _ = run_video(path, info["frame"])
    assert rapport.pressed_symbols == ["6", "/", "0", "="]
    assert rapport.result == ""
    assert "zero" in rapport.error.lower()


@needs_model
def test_bout_en_bout_touche_C_efface(tmp_out):
    import os
    from magicpaper.synth import render_video
    sc = make_scene(seed=17)
    path = os.path.join(tmp_out, "clear.avi")
    _, info = render_video(path, sc, ["7", "+", "C", "4", "="], fps=20,
                           dwell_s=0.8, seed=9)
    rapport, _ = run_video(path, info["frame"])
    assert rapport.pressed_symbols == ["7", "+", "C", "4", "="]
    assert rapport.expression == "4"


# --------------------------------------------------------- moteur unitaire
def test_image_vide():
    e = moteur()
    etat = e.process(np.zeros((0, 0, 3), np.uint8), 0.0)
    assert not etat.ok and "vide" in etat.message


def test_feuille_absente_message_utile():
    e = moteur()
    etat = e.process(np.full((300, 300, 3), 128, np.uint8), 0.0)
    assert not etat.ok
    assert "coins" in etat.message


def test_redressement_produit_la_bonne_taille(scene):
    e = moteur()
    etat = e.process(scene.frame, 0.0)
    assert etat.ok
    assert etat.warped.shape[:2] == (1130, 800)


def test_coins_manuels_remplacent_la_detection(scene):
    e = moteur()
    e.set_manual_corners(scene.corners)
    etat = e.process(scene.frame, 0.0)
    assert etat.ok
    assert np.allclose(etat.corners, scene.corners)


def test_verrouillage_sans_main(scene):
    e = moteur()
    for i in range(20):
        etat = e.process(scene.frame, i * 0.05)
    assert etat.locked
    assert len(etat.keys) == 16


def test_pas_de_verrouillage_avec_une_main(scene):
    e = moteur()
    pointeur = PointerState(found=True, point=(100.0, 100.0),
                            occludes_sheet=True)
    for i in range(30):
        etat = e.process(scene.frame, i * 0.05, pointeur)
    assert not etat.locked


@needs_model
def test_le_doigt_sur_une_touche_la_designe(scene):
    e = moteur()
    for i in range(20):
        e.process(scene.frame, i * 0.05)
    assert e.tracker.locked
    # on vise le centre de la touche '5', exprime en pixels image
    import cv2
    centre = scene.key_center("5")
    pt = cv2.perspectiveTransform(
        np.array([[centre]], np.float32), scene.H_sheet_to_frame)[0][0]
    etat = e.process(scene.frame, 2.0,
                     PointerState(found=True, point=tuple(pt)))
    assert etat.active_index >= 0
    assert e.tracker.keys[etat.active_index].symbol == "5"


def test_reset_all(scene):
    e = moteur()
    for i in range(20):
        e.process(scene.frame, i * 0.05)
    e.expression.press("5")
    e.reset_all()
    assert not e.tracker.locked
    assert e.expression.text == ""


@needs_model
def test_correction_dune_touche(scene):
    e = moteur()
    for i in range(20):
        e.process(scene.frame, i * 0.05)
    centre = scene.key_center("5")
    res = e.correct_key_at(centre[0], centre[1], symbol="9")
    assert res is not None and res[1] == "9"
    index = e.tracker.index_at(*centre)
    assert e.tracker.keys[index].symbol == "9"
    assert e.tracker.keys[index].corrected


def test_son_desactivable(scene):
    e = MagicPaperEngine(classifier=Classifier(),
                         sound=SoundPlayer(enabled=False))
    assert e.sound.click() is False
