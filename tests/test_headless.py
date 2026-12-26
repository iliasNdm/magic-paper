"""Tests de l'execution sans interface."""
import numpy as np

from magicpaper.classify import Classifier
from magicpaper.engine import MagicPaperEngine
from magicpaper.headless import RunReport, run_frames
from magicpaper.sound import SoundPlayer
from magicpaper.synth import make_scene


def test_run_report_vide():
    r = RunReport()
    assert not r.locked and r.pressed_symbols == []


def test_run_frames_sur_images_en_memoire():
    sc = make_scene(seed=21)
    frames = [sc.frame] * 20
    temps = [i * 0.05 for i in range(20)]
    rapport, moteur = run_frames(frames, temps, [None] * 20,
                                 engine=MagicPaperEngine(
                                     classifier=Classifier(),
                                     sound=SoundPlayer(enabled=False)))
    assert rapport.frames == 20
    assert rapport.locked
    assert len(rapport.keys) == 16
    assert rapport.presses == []
