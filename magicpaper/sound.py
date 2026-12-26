"""Petits sons de retour (clic d'appui, note de piano).

On synthetise les ondes avec numpy, on les ecrit en WAV, et on les joue avec
`winsound` (present dans la bibliotheque standard de Python sous Windows :
aucune dependance supplementaire). Sur un autre systeme, le son est
simplement desactive -- l'application continue de fonctionner.
"""
from __future__ import annotations

import os
import struct
import sys
import threading
import wave
from typing import Dict, Optional

import numpy as np

from .config import ASSETS_DIR

try:                                  # Windows uniquement
    import winsound
    HAVE_WINSOUND = True
except Exception:                     # pragma: no cover
    winsound = None
    HAVE_WINSOUND = False

SAMPLE_RATE = 22050


def synth_tone(freq: float, duration: float = 0.12, volume: float = 0.45,
               harmonics: bool = True, sample_rate: int = SAMPLE_RATE
               ) -> np.ndarray:
    """Onde entretenue avec une enveloppe douce (evite les 'clacs')."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    wave_ = np.sin(2 * np.pi * freq * t)
    if harmonics:
        wave_ += 0.33 * np.sin(2 * np.pi * 2 * freq * t)
        wave_ += 0.16 * np.sin(2 * np.pi * 3 * freq * t)
        wave_ /= 1.49
    # enveloppe ADSR simplifiee : attaque 8 ms, extinction exponentielle
    attack = max(1, int(0.008 * sample_rate))
    env = np.ones(n)
    env[:attack] = np.linspace(0, 1, attack)
    env *= np.exp(-3.0 * t / max(duration, 1e-6))
    return np.clip(wave_ * env * volume, -1.0, 1.0)


def write_wav(path: str, samples: np.ndarray,
              sample_rate: int = SAMPLE_RATE) -> str:
    data = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with wave.open(path, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(data.tobytes())
    return path


# notes temperees : la4 = 440 Hz, demi-ton = 2^(1/12)
NOTE_SEMITONES = {"do": -9, "re": -7, "mi": -5, "fa": -4, "sol": -2,
                  "la": 0, "si": 2, "do2": 3, "re2": 5, "mi2": 7,
                  "fa2": 8, "sol2": 10, "la2": 12, "si2": 14,
                  "do3": 15, "re3": 17}


def note_frequency(name: str, a4: float = 440.0) -> float:
    semis = NOTE_SEMITONES.get(name, 0)
    return a4 * (2.0 ** (semis / 12.0))


class SoundPlayer:
    """Joue des sons courts sans bloquer la boucle video."""

    def __init__(self, enabled: bool = True, assets_dir: str = ASSETS_DIR):
        self.enabled = bool(enabled) and HAVE_WINSOUND
        self.assets_dir = assets_dir
        self._cache: Dict[str, str] = {}
        self._lock = threading.Lock()
        os.makedirs(assets_dir, exist_ok=True)

    # ------------------------------------------------------------ fichiers
    def tone_file(self, name: str, freq: float, duration: float = 0.12,
                  volume: float = 0.45) -> str:
        """Cree (une seule fois) le WAV correspondant et renvoie son chemin."""
        if name in self._cache and os.path.exists(self._cache[name]):
            return self._cache[name]
        path = os.path.join(self.assets_dir, f"{name}.wav")
        if not os.path.exists(path):
            write_wav(path, synth_tone(freq, duration, volume))
        self._cache[name] = path
        return path

    def click_file(self) -> str:
        """Le petit 'bip' de validation d'un appui."""
        return self.tone_file("click", 880.0, 0.11, 0.5)

    def error_file(self) -> str:
        return self.tone_file("error", 220.0, 0.22, 0.45)

    # -------------------------------------------------------------- lecture
    def play_file(self, path: str) -> bool:
        if not self.enabled or not os.path.exists(path):
            return False
        try:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC
                               | winsound.SND_NODEFAULT)
            return True
        except Exception:
            return False

    def click(self) -> bool:
        return self.play_file(self.click_file())

    def error(self) -> bool:
        return self.play_file(self.error_file())

    def note(self, name: str, duration: float = 0.45) -> bool:
        path = self.tone_file(f"note_{name}", note_frequency(name),
                              duration, 0.42)
        return self.play_file(path)

    def prebuild(self, notes: Optional[list] = None) -> None:
        """Fabrique tous les WAV a l'avance (evite une latence au 1er appui)."""
        self.click_file()
        self.error_file()
        for n in (notes or list(NOTE_SEMITONES)):
            self.tone_file(f"note_{n}", note_frequency(n), 0.45, 0.42)
