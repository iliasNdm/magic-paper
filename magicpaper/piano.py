"""Mode piano : les memes touches dessinees deviennent des notes.

Toute la chaine vision est inchangee, seule l'action du moteur differe. C'est
ce qui rend ce bonus court.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .press import PressEvent
from .sound import NOTE_SEMITONES, SoundPlayer, note_frequency

# ordre de lecture de la grille -> gamme montante, do majeur sur 2 octaves
SCALE: List[str] = ["do", "re", "mi", "fa", "sol", "la", "si", "do2",
                    "re2", "mi2", "fa2", "sol2", "la2", "si2", "do3", "re3"]

NOTE_LABEL = {"do": "Do", "re": "Re", "mi": "Mi", "fa": "Fa", "sol": "Sol",
              "la": "La", "si": "Si", "do2": "Do'", "re2": "Re'",
              "mi2": "Mi'", "fa2": "Fa'", "sol2": "Sol'", "la2": "La'",
              "si2": "Si'", "do3": "Do''", "re3": "Re''"}


class PianoMode:
    """Associe un indice de touche a une note et joue le son."""

    def __init__(self, player: Optional[SoundPlayer] = None,
                 scale: Optional[Sequence[str]] = None,
                 history: int = 16, duration: float = 0.45):
        self.player = player or SoundPlayer()
        self.scale = list(scale or SCALE)
        self.history = history
        self.duration = duration
        self.played: List[str] = []

    def note_for(self, key_index: int) -> str:
        if key_index < 0:
            return ""
        return self.scale[key_index % len(self.scale)]

    def frequency_for(self, key_index: int) -> float:
        note = self.note_for(key_index)
        return note_frequency(note) if note else 0.0

    def on_press(self, event: PressEvent) -> str:
        """A brancher sur engine.on_press."""
        note = self.note_for(event.key_index)
        if not note:
            return ""
        self.player.note(note, self.duration)
        self.played.append(note)
        if len(self.played) > self.history:
            self.played = self.played[-self.history:]
        return note

    def display(self) -> str:
        return " ".join(NOTE_LABEL.get(n, n) for n in self.played) or "_"

    def clear(self) -> None:
        self.played = []

    def prebuild(self) -> None:
        self.player.prebuild(self.scale)
