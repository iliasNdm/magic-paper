"""Tests du mode piano."""
from magicpaper.piano import SCALE, PianoMode
from magicpaper.press import PressEvent
from magicpaper.sound import SoundPlayer


def piano():
    return PianoMode(SoundPlayer(enabled=False))


def test_seize_notes_distinctes():
    assert len(SCALE) == 16 and len(set(SCALE)) == 16


def test_association_touche_note():
    p = piano()
    assert p.note_for(0) == "do"
    assert p.note_for(7) == "do2"
    assert p.note_for(-1) == ""
    assert p.note_for(16) == "do", "au-dela on boucle sur la gamme"


def test_frequences_croissantes():
    p = piano()
    freqs = [p.frequency_for(i) for i in range(16)]
    assert freqs == sorted(freqs)


def test_historique_des_notes():
    p = piano()
    for i in (0, 2, 4):
        p.on_press(PressEvent("7", i, 0.0, 0.5))
    assert p.played == ["do", "mi", "sol"]
    assert p.display() == "Do Mi Sol"
    p.clear()
    assert p.display() == "_"


def test_historique_limite():
    p = PianoMode(SoundPlayer(enabled=False), history=3)
    for i in range(10):
        p.on_press(PressEvent("7", i, 0.0, 0.5))
    assert len(p.played) == 3
