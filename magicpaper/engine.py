"""Coeur de Magic Paper, sans interface graphique.

Separer le moteur de l'affichage permet de tester TOUT le pipeline
(redressement, cases, reconnaissance, verrouillage, appui, calcul) sans
camera et sans fenetre : c'est ce que font les tests automatiques.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .boxes import Box, find_boxes, sort_boxes_grid
from .calculator import Expression
from .classify import Classifier
from .config import (CLASSES, DWELL_SECONDS, LOCK_FRAMES, MAX_EXPR_LEN,
                     MODEL_PATH, WARP_H, WARP_W)
from .layout import Key, LayoutTracker
from .pointer import PointerState
from .press import DwellPress, PressEvent
from .sheet import (detect_sheet, homography_from_corners, transform_points,
                    warp_sheet)
from .sound import SoundPlayer


@dataclass
class FrameState:
    """Tout ce que l'image courante a produit (pour l'affichage et les tests)."""
    ok: bool = False
    corners: Optional[np.ndarray] = None
    warped: Optional[np.ndarray] = None
    keys: List[Key] = field(default_factory=list)
    locked: bool = False
    lock_progress: float = 0.0
    lock_status: str = ""
    pointer_frame: Optional[Tuple[float, float]] = None
    pointer_sheet: Optional[Tuple[float, float]] = None
    active_index: int = -1
    dwell_progress: float = 0.0
    event: Optional[PressEvent] = None
    expression: str = ""
    result: str = ""
    error: str = ""
    message: str = ""


class MagicPaperEngine:
    """Enchaine les etapes du pipeline sur chaque image."""

    def __init__(self,
                 classifier: Optional[Classifier] = None,
                 model_path: str = MODEL_PATH,
                 dwell_seconds: float = DWELL_SECONDS,
                 lock_frames: int = LOCK_FRAMES,
                 sound: Optional[SoundPlayer] = None,
                 enable_sound: bool = True,
                 warp_size: Tuple[int, int] = (WARP_W, WARP_H),
                 detect_every: int = 1,
                 classify_every: int = 2):
        self.classifier = classifier or Classifier(model_path)
        self.tracker = LayoutTracker(lock_frames=lock_frames)
        self.press = DwellPress(dwell_seconds=dwell_seconds)
        self.expression = Expression(max_len=MAX_EXPR_LEN)
        self.sound = sound if sound is not None else SoundPlayer(enable_sound)
        self.warp_size = warp_size
        self.detect_every = max(1, detect_every)
        self.classify_every = max(1, classify_every)

        self.manual_corners: Optional[np.ndarray] = None
        self.corners: Optional[np.ndarray] = None
        self.H: Optional[np.ndarray] = None
        self.frame_index = 0
        self.press_log: List[PressEvent] = []
        self.on_press = None          # callback optionnel (evaluation, piano)
        self.play_default_sound = True

    # --------------------------------------------------------------- outils
    def set_manual_corners(self, corners: Optional[np.ndarray]) -> None:
        """Repli : 4 coins cliques par l'utilisateur."""
        self.manual_corners = (None if corners is None
                               else np.asarray(corners, dtype=np.float32))
        self.corners = None
        self.H = None
        self.tracker.unlock()

    def reset_layout(self) -> None:
        self.tracker.unlock()
        self.press.reset()

    def reset_all(self) -> None:
        self.reset_layout()
        self.expression.clear()
        self.press_log.clear()

    # ------------------------------------------------------------ geometrie
    def _update_homography(self, frame: np.ndarray,
                           hand_visible: bool = False) -> bool:
        """Met a jour l'homographie feuille -> image.

        Point important, decouvert par le test de bout en bout : quand la main
        passe au-dessus de la feuille, elle coupe un bord ou un coin, et la
        detection renvoie un quadrilatere FAUX. Toute la grille se decale
        alors et le doigt appuie sur la mauvaise touche.

        On fige donc la geometrie des qu'une main est visible : la feuille ne
        bouge pas pendant qu'on s'en sert. Elle est re-mesuree uniquement
        quand le champ est degage.
        """
        if self.manual_corners is not None:
            self.corners = self.manual_corners
            self.H = homography_from_corners(self.corners, self.warp_size)
            return True
        if hand_visible and self.H is not None:
            return True                      # geometrie gelee
        need = (self.H is None
                or self.frame_index % self.detect_every == 0)
        if need:
            found = detect_sheet(frame)
            if found is not None:
                if self.corners is not None:
                    # lissage : evite que la grille "saute" d'une image a l'autre
                    self.corners = 0.6 * self.corners + 0.4 * found
                else:
                    self.corners = found
                self.H = homography_from_corners(self.corners, self.warp_size)
        return self.H is not None

    # ---------------------------------------------------------------- frame
    def process(self, frame: np.ndarray, now: float,
                pointer: Optional[PointerState] = None) -> FrameState:
        """Traite une image. `now` est en secondes (horloge de la source)."""
        self.frame_index += 1
        state = FrameState()
        pointer = pointer or PointerState(found=False)
        state.pointer_frame = pointer.point

        if frame is None or frame.size == 0:
            state.message = "image vide"
            return state

        hand_visible = bool(pointer.found and pointer.occludes_sheet)
        if not self._update_homography(frame, hand_visible):
            state.message = "feuille non trouvee - appuyez sur 'm' pour cliquer les 4 coins"
            return state

        state.ok = True
        state.corners = self.corners
        warped = warp_sheet(frame, self.H, self.warp_size)
        state.warped = warped

        # --- point du doigt dans le repere de la feuille
        sheet_pt: Optional[Tuple[float, float]] = None
        if pointer.found and pointer.point is not None:
            p = transform_points(self.H, np.array([pointer.point]))[0]
            sheet_pt = (float(p[0]), float(p[1]))
        state.pointer_sheet = sheet_pt

        # --- phase 1 : trouver et reconnaitre les touches, puis verrouiller
        if not self.tracker.locked:
            boxes = sort_boxes_grid(find_boxes(warped))
            preds = None
            if boxes and self.frame_index % self.classify_every == 0:
                preds = self.classifier.classify_boxes(warped, boxes)
            self.tracker.update(boxes, preds, hand_visible=hand_visible)

        state.keys = self.tracker.keys
        state.locked = self.tracker.locked
        state.lock_progress = self.tracker.progress
        state.lock_status = self.tracker.status()

        # --- phase 2 : appui par maintien
        if self.tracker.locked and sheet_pt is not None:
            index = self.tracker.index_at(*sheet_pt)
            symbol = (self.tracker.keys[index].symbol if index >= 0 else "")
            event = self.press.update(index, sheet_pt, now, symbol)
            state.active_index = index
            state.dwell_progress = self.press.progress
            # un symbole non reconnu ('?') ne declenche aucune action
            if event is not None and event.symbol in CLASSES:
                self._apply(event)
                state.event = event
        elif self.tracker.locked:
            self.press.update(-1, None, now)
            state.dwell_progress = 0.0

        state.expression = self.expression.display()
        state.result = self.expression.display_result()
        state.error = self.expression.error
        return state

    def _apply(self, event: PressEvent) -> None:
        self.expression.press(event.symbol)
        self.press_log.append(event)
        if self.play_default_sound:
            if self.expression.error:
                self.sound.error()
            else:
                self.sound.click()
        if self.on_press is not None:
            try:
                self.on_press(event)
            except Exception:
                pass

    # ------------------------------------------------------------ correction
    def correct_key_at(self, sheet_x: float, sheet_y: float,
                       symbol: Optional[str] = None, step: int = 1
                       ) -> Optional[Tuple[int, str]]:
        """Clic sur une touche mal reconnue : change son symbole."""
        index = self.tracker.index_at(sheet_x, sheet_y)
        if index < 0:
            return None
        if symbol is not None:
            self.tracker.correct(index, symbol)
            return index, symbol
        new = self.tracker.cycle_symbol(index, step)
        return (index, new) if new else None
