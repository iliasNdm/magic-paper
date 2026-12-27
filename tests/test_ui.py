"""Tests de la surcouche graphique : elle ne doit jamais faire planter l'app."""
import numpy as np

from magicpaper import ui
from magicpaper.boxes import Box
from magicpaper.layout import Key


def image():
    return np.zeros((400, 600, 3), np.uint8)


def test_draw_text_et_panel():
    img = image()
    ui.draw_panel(img, 10, 10, 100, 50)
    ui.draw_text(img, "bonjour", (20, 40))
    assert img.max() > 0


def test_panel_hors_cadre_ne_plante_pas():
    img = image()
    ui.draw_panel(img, -500, -500, 100, 100)
    ui.draw_panel(img, 10000, 10000, 100, 100)


def test_draw_keys():
    img = image()
    keys = [Key(box=Box(10, 10, 50, 50), symbol="7", confidence=0.9),
            Key(box=Box(70, 10, 50, 50), symbol="8", confidence=0.2)]
    keys[1].corrected = False
    ui.draw_keys(img, keys, locked=True, active_index=0, selected_index=1)
    assert img.max() > 0


def test_progress_ring_bornes():
    img = image()
    for p in (-1.0, 0.0, 0.5, 1.0, 2.0):
        ui.draw_progress_ring(img, (300, 200), p)


def test_expression_bar():
    img = image()
    ui.draw_expression_bar(img, "12+7", "19")
    ui.draw_expression_bar(img, "8/0", "", "Division par zero")


def test_draw_corners_none():
    ui.draw_corners(image(), None)


def test_draw_hand_none():
    ui.draw_hand(image(), None)


def test_side_by_side():
    frame = np.zeros((360, 640, 3), np.uint8)
    warped = np.zeros((1130, 800, 3), np.uint8)
    canvas, scale, origin = ui.side_by_side(frame, warped)
    assert canvas.shape[0] == 360
    assert canvas.shape[1] == 640 + 420
    assert scale > 0 and origin[0] == 640


def test_status_et_lock():
    img = image()
    ui.draw_status(img, ["ligne 1", "ligne 2"])
    ui.draw_lock_progress(img, 0.5, "STABILISATION 50 %")
