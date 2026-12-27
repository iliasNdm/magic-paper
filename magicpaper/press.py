"""Detection de l'appui par maintien (dwell).

Il faut quitter la touche avant de pouvoir re-appuyer, sinon un doigt pose
declencherait en boucle.

Ce n'est pas une detection de contact : la camera ne voit pas si le doigt
touche le papier. Limite assumee, documentee dans RAPPORT.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .config import DWELL_MOVE_TOLERANCE, DWELL_SECONDS, RELEASE_FRAMES


@dataclass
class PressEvent:
    symbol: str
    key_index: int
    timestamp: float
    dwell_seconds: float


class DwellPress:
    def __init__(self, dwell_seconds: float = DWELL_SECONDS,
                 move_tolerance: float = DWELL_MOVE_TOLERANCE,
                 release_frames: int = RELEASE_FRAMES):
        self.dwell_seconds = dwell_seconds
        self.move_tolerance = move_tolerance
        self.release_frames = release_frames
        self.reset()

    def reset(self) -> None:
        self.active_index: int = -1
        self.start_time: float = 0.0
        self.anchor: Optional[Tuple[float, float]] = None
        self.armed: bool = True          # peut-on declencher ?
        self.fired_index: int = -1
        self.away_frames: int = 0
        self.progress: float = 0.0

    def update(self, key_index: int, point: Optional[Tuple[float, float]],
               now: float, symbol: str = "") -> Optional[PressEvent]:
        """`key_index` vaut -1 si le doigt n'est sur aucune touche."""
        if key_index < 0 or point is None:
            self.away_frames += 1
            if self.away_frames >= self.release_frames:
                self.armed = True
                self.fired_index = -1
                self.active_index = -1
                self.anchor = None
                self.progress = 0.0
            return None

        if key_index != self.active_index:
            self.active_index = key_index
            self.start_time = now
            self.anchor = point
            self.progress = 0.0
            self.away_frames = 0
            if key_index != self.fired_index:
                self.armed = True
            return None

        self.away_frames = 0

        if self.anchor is not None:
            dx = point[0] - self.anchor[0]
            dy = point[1] - self.anchor[1]
            if (dx * dx + dy * dy) ** 0.5 > self.move_tolerance:
                self.start_time = now
                self.anchor = point
                self.progress = 0.0
                return None

        elapsed = now - self.start_time
        self.progress = min(1.0, elapsed / self.dwell_seconds) if self.armed else 0.0

        if self.armed and elapsed >= self.dwell_seconds:
            self.armed = False
            self.fired_index = key_index
            self.progress = 1.0
            return PressEvent(symbol=symbol, key_index=key_index,
                              timestamp=now, dwell_seconds=elapsed)
        return None
