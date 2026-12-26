"""Tests des sources de pointage."""
import numpy as np

from magicpaper.hands import Smoother
from magicpaper.pointer import MousePointer, PointerState, ScriptedPointer

FRAME = np.zeros((10, 10, 3), np.uint8)


def test_scripted_pointer_suit_la_liste():
    p = ScriptedPointer([(1, 2), None, (3, 4)])
    a = p.update(FRAME, 0.0)
    assert a.found and a.point == (1.0, 2.0)
    assert not p.update(FRAME, 0.1).found
    assert p.update(FRAME, 0.2).point == (3.0, 4.0)
    assert p.exhausted
    assert not p.update(FRAME, 0.3).found


def test_mouse_pointer():
    m = MousePointer()
    assert not m.update(FRAME, 0.0).found
    m.set_position(5, 6)
    s = m.update(FRAME, 0.1)
    assert s.found and s.point == (5.0, 6.0)
    assert not s.occludes_sheet, "la souris ne cache pas la feuille"
    m.leave()
    assert not m.update(FRAME, 0.2).found


def test_smoother_lisse_le_bruit():
    s = Smoother(alpha=0.5)
    s.update((0.0, 0.0))
    out = s.update((10.0, 0.0))
    assert out == (5.0, 0.0), "moyenne exponentielle"


def test_smoother_suit_les_grands_sauts():
    s = Smoother(alpha=0.3, reset_distance=50.0)
    s.update((0.0, 0.0))
    out = s.update((500.0, 0.0))
    assert out == (500.0, 0.0), "un grand saut n'est pas lisse"


def test_smoother_reset_si_perdu():
    s = Smoother()
    s.update((1.0, 1.0))
    assert s.update(None) is None
    assert s.value is None


def test_pointer_state_defaut():
    s = PointerState(found=False)
    assert s.point is None and not s.occludes_sheet
