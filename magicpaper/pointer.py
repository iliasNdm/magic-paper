"""Sources de pointage interchangeables.

Tout le reste de l'application ne connait qu'une interface :
    update(frame, now) -> PointerState
Cela permet de tester le pipeline complet sans camera ni main reelle,
et d'offrir un mode souris.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .hands import HandTracker, Smoother


@dataclass
class PointerState:
    """Position du pointeur dans l'image camera."""
    found: bool
    point: Optional[Tuple[float, float]] = None
    landmarks: Optional[np.ndarray] = None
    occludes_sheet: bool = False      # faut-il suspendre le verrouillage ?
    label: str = ""


class PointerSource:
    name = "base"

    def update(self, frame: np.ndarray, now: float) -> PointerState:
        raise NotImplementedError

    def close(self) -> None:
        pass


class HandPointer(PointerSource):
    """Bout de l'index suivi par MediaPipe."""
    name = "main"

    def __init__(self, tracker: Optional[HandTracker] = None,
                 smooth_alpha: float = 0.45, **kw):
        self.tracker = tracker if tracker is not None else HandTracker(**kw)
        self.smoother = Smoother(alpha=smooth_alpha)
        self.available = self.tracker.available
        self.reason = self.tracker.reason

    def update(self, frame: np.ndarray, now: float) -> PointerState:
        res = self.tracker.detect(frame, int(now * 1000))
        if not res.found:
            self.smoother.reset()
            return PointerState(found=False)
        point = self.smoother.update(res.tip_px)
        return PointerState(found=True, point=point,
                            landmarks=res.landmarks_px,
                            occludes_sheet=True,
                            label=res.handedness)

    def close(self) -> None:
        self.tracker.close()


class MousePointer(PointerSource):
    """Mode souris : la souris remplace le doigt (test sans main)."""
    name = "souris"

    def __init__(self) -> None:
        self.position: Optional[Tuple[float, float]] = None
        self.inside = False

    def set_position(self, x: float, y: float) -> None:
        self.position = (float(x), float(y))
        self.inside = True

    def leave(self) -> None:
        self.inside = False

    def update(self, frame: np.ndarray, now: float) -> PointerState:
        if not self.inside or self.position is None:
            return PointerState(found=False)
        # la souris ne cache pas la feuille : le verrouillage peut continuer
        return PointerState(found=True, point=self.position,
                            occludes_sheet=False, label="souris")


class ScriptedPointer(PointerSource):
    """Trajectoire connue d'avance : sert aux tests automatiques."""
    name = "script"

    def __init__(self, points: Sequence[Optional[Tuple[float, float]]],
                 occludes_sheet: bool = True):
        self.points: List[Optional[Tuple[float, float]]] = list(points)
        self.index = 0
        self.occludes_sheet = occludes_sheet

    def update(self, frame: np.ndarray, now: float) -> PointerState:
        if self.index >= len(self.points):
            return PointerState(found=False)
        p = self.points[self.index]
        self.index += 1
        if p is None:
            return PointerState(found=False)
        return PointerState(found=True, point=(float(p[0]), float(p[1])),
                            occludes_sheet=self.occludes_sheet,
                            label="script")

    @property
    def exhausted(self) -> bool:
        return self.index >= len(self.points)
