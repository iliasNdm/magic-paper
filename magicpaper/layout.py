"""Suivi, vote et verrouillage de la disposition du clavier dessine.

Idee : tant que la feuille bouge ou qu'une main cache des cases, la detection
est instable. On attend donc plusieurs images consecutives ou :
  * le nombre de cases est constant,
  * les centres bougent de moins de LOCK_TOLERANCE pixels,
  * aucune main n'est visible.
Pendant cette phase on accumule les votes du classifieur pour chaque case :
le symbole retenu est celui qui a la plus grande somme de confiances. Cela
corrige les erreurs ponctuelles d'une seule image.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .boxes import Box
from .config import CLASSES, CONF_LOW, LOCK_FRAMES, LOCK_TOLERANCE


@dataclass
class Key:
    """Une touche : sa case, son symbole reconnu, sa confiance."""
    box: Box
    symbol: str = "?"
    confidence: float = 0.0
    votes: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    corrected: bool = False

    @property
    def center(self) -> Tuple[float, float]:
        return self.box.center

    @property
    def uncertain(self) -> bool:
        return (not self.corrected) and self.confidence < CONF_LOW

    def add_vote(self, symbol: str, confidence: float) -> None:
        """Ajoute le vote d'une image.

        Le symbole retenu est celui dont la SOMME des confiances est la plus
        grande (un symbole vu souvent l'emporte sur une erreur isolee).
        La confiance affichee combine deux choses :
            confiance moyenne du gagnant  x  taux d'accord entre les images.
        Elle reste donc basse si le modele hesite, meme apres plusieurs votes.
        """
        if self.corrected:
            return
        self.votes[symbol] = self.votes.get(symbol, 0.0) + float(confidence)
        self.counts[symbol] = self.counts.get(symbol, 0) + 1
        best = max(self.votes.items(), key=lambda kv: kv[1])[0]
        n_best = max(1, self.counts.get(best, 1))
        n_total = max(1, sum(self.counts.values()))
        moyenne = self.votes[best] / n_best
        accord = n_best / n_total
        self.symbol = best
        self.confidence = float(moyenne * accord)

    def force(self, symbol: str) -> None:
        """Correction manuelle de l'utilisateur : elle gagne toujours."""
        self.symbol = symbol
        self.confidence = 1.0
        self.corrected = True
        self.votes = {symbol: 1.0}
        self.counts = {symbol: 1}


def _match(prev: Sequence[Box], cur: Sequence[Box],
           tol: float = LOCK_TOLERANCE) -> bool:
    """Les deux ensembles de cases decrivent-ils la meme disposition ?"""
    if len(prev) != len(cur) or not cur:
        return False
    pc = np.array([b.center for b in prev], dtype=np.float32)
    cc = np.array([b.center for b in cur], dtype=np.float32)
    for c in cc:
        d = np.linalg.norm(pc - c, axis=1).min()
        if d > tol:
            return False
    return True


class LayoutTracker:
    """Machine a etats : INSTABLE -> STABILISATION -> VERROUILLE."""

    def __init__(self, lock_frames: int = LOCK_FRAMES,
                 tolerance: float = LOCK_TOLERANCE):
        self.lock_frames = lock_frames
        self.tolerance = tolerance
        self.keys: List[Key] = []
        self.locked = False
        self.stable_count = 0
        self._prev_boxes: List[Box] = []

    # ------------------------------------------------------------ etat
    @property
    def progress(self) -> float:
        """Avancement du verrouillage, entre 0 et 1."""
        if self.locked:
            return 1.0
        return min(1.0, self.stable_count / float(self.lock_frames))

    def status(self) -> str:
        if self.locked:
            return "VERROUILLE"
        if self.stable_count > 0:
            return f"STABILISATION {int(self.progress * 100)} %"
        return "RECHERCHE"

    def unlock(self) -> None:
        self.locked = False
        self.stable_count = 0
        self.keys = []
        self._prev_boxes = []

    # ----------------------------------------------------------- update
    def update(self, boxes: Sequence[Box],
               predictions: Optional[Sequence[Tuple[str, float]]] = None,
               hand_visible: bool = False) -> bool:
        """Une image de plus. Renvoie True si la disposition vient de se verrouiller."""
        if self.locked:
            return False
        if hand_visible or not boxes:
            # une main cache la feuille : on ne compte pas cette image
            self.stable_count = max(0, self.stable_count - 1)
            self._prev_boxes = list(boxes)
            return False

        if _match(self._prev_boxes, boxes, self.tolerance):
            self.stable_count += 1
        else:
            self.stable_count = 1
            self.keys = [Key(box=b) for b in boxes]
        self._prev_boxes = list(boxes)

        if len(self.keys) != len(boxes):
            self.keys = [Key(box=b) for b in boxes]

        # on met a jour les cases (position moyenne) et on vote
        for key, box in zip(self.keys, boxes):
            key.box = box
        if predictions:
            for key, (sym, conf) in zip(self.keys, predictions):
                key.add_vote(sym, conf)

        if self.stable_count >= self.lock_frames:
            self.locked = True
            return True
        return False

    # ------------------------------------------------------------ usage
    def key_at(self, x: float, y: float, margin: float = 0.0) -> Optional[Key]:
        """Touche contenant le point (coordonnees feuille), ou None."""
        for key in self.keys:
            if key.box.contains(x, y, margin):
                return key
        return None

    def index_at(self, x: float, y: float) -> int:
        for i, key in enumerate(self.keys):
            if key.box.contains(x, y):
                return i
        return -1

    def correct(self, index: int, symbol: str) -> bool:
        """Corrige manuellement le symbole d'une touche."""
        if not (0 <= index < len(self.keys)) or symbol not in CLASSES:
            return False
        self.keys[index].force(symbol)
        return True

    def cycle_symbol(self, index: int, step: int = 1) -> Optional[str]:
        """Passe au symbole suivant/precedent (correction au clavier)."""
        if not (0 <= index < len(self.keys)):
            return None
        key = self.keys[index]
        cur = CLASSES.index(key.symbol) if key.symbol in CLASSES else -1
        key.force(CLASSES[(cur + step) % len(CLASSES)])
        return key.symbol

    def symbols(self) -> List[str]:
        return [k.symbol for k in self.keys]

    def to_dict(self) -> dict:
        return {"locked": self.locked,
                "keys": [{"box": k.box.as_tuple(), "symbol": k.symbol,
                          "confidence": round(k.confidence, 4),
                          "corrected": k.corrected} for k in self.keys]}
