"""Tests de la synthese sonore."""
import os
import wave

import numpy as np

from magicpaper.sound import (NOTE_SEMITONES, SAMPLE_RATE, SoundPlayer,
                              note_frequency, synth_tone, write_wav)


def test_synth_tone_longueur_et_amplitude():
    s = synth_tone(440.0, duration=0.2)
    assert len(s) == int(0.2 * SAMPLE_RATE)
    assert np.abs(s).max() <= 1.0
    assert np.abs(s).max() > 0.1


def test_enveloppe_demarre_et_finit_doucement():
    s = synth_tone(440.0, duration=0.3)
    assert abs(s[0]) < 0.02, "attaque progressive (evite le 'clac')"
    assert abs(s[-1]) < abs(s[len(s) // 4]), "extinction progressive"


def test_frequences_des_notes():
    assert note_frequency("la") == 440.0
    assert abs(note_frequency("do") - 261.63) < 0.1
    # une octave = frequence doublee
    assert abs(note_frequency("la2") - 2 * note_frequency("la")) < 0.01


def test_gamme_montante():
    noms = ["do", "re", "mi", "fa", "sol", "la", "si", "do2"]
    freqs = [note_frequency(n) for n in noms]
    assert freqs == sorted(freqs)


def test_write_wav_lisible(tmp_out):
    path = os.path.join(tmp_out, "test_tone.wav")
    write_wav(path, synth_tone(440.0, 0.1))
    with wave.open(path, "rb") as fh:
        assert fh.getnchannels() == 1
        assert fh.getsampwidth() == 2
        assert fh.getframerate() == SAMPLE_RATE
        assert fh.getnframes() == int(0.1 * SAMPLE_RATE)


def test_player_desactive_ne_plante_pas():
    p = SoundPlayer(enabled=False)
    assert p.click() is False
    assert p.error() is False
    assert p.note("do") is False


def test_fichiers_crees_une_seule_fois(tmp_out):
    p = SoundPlayer(enabled=False, assets_dir=tmp_out)
    a = p.tone_file("essai", 440.0)
    b = p.tone_file("essai", 440.0)
    assert a == b and os.path.exists(a)


def test_prebuild_cree_toutes_les_notes(tmp_out):
    d = os.path.join(tmp_out, "sons")
    p = SoundPlayer(enabled=False, assets_dir=d)
    p.prebuild(["do", "re", "mi"])
    for n in ["do", "re", "mi"]:
        assert os.path.exists(os.path.join(d, f"note_{n}.wav"))
    assert os.path.exists(os.path.join(d, "click.wav"))
