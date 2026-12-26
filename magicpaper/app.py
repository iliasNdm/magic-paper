"""Application Magic Paper (fenetre OpenCV).

    python -m magicpaper.app --source 0
    python -m magicpaper.app --source data/videos/demo.mp4 --loop
    python -m magicpaper.app --mouse          (test sans main)
    python -m magicpaper.app --piano          (mode piano)

Raccourcis clavier :
    q / Echap  quitter            r  oublier la grille (re-verrouiller)
    c          effacer le calcul  m  mode "4 clics" pour les coins
    a          revenir a la detection automatique des coins
    s          capture d'ecran    h  afficher / masquer l'aide
    p          basculer piano / calculatrice
    souris     clic gauche : selectionner une touche
               puis 0-9 + - x / = C au clavier pour corriger son symbole
               clic droit : symbole suivant
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import ui
from .capture import VideoSource, parse_source
from .classify import Classifier
from .config import CLASSES, MODEL_PATH, REPORTS_DIR, pretty
from .engine import MagicPaperEngine
from .piano import PianoMode
from .pointer import HandPointer, MousePointer, PointerState
from .sheet import ManualCorners
from .sound import SoundPlayer

WINDOW = "Magic Paper"

HELP_LINES = [
    "q quitter | r re-verrouiller | c effacer | m coins manuels | a coins auto",
    "s capture | h aide | p piano/calculatrice",
    "clic gauche : choisir une touche, puis tapez son symbole (0-9 + - x / = C)",
    "clic droit : symbole suivant",
]

# touches clavier -> symbole de classe
KEY_TO_SYMBOL = {ord(str(d)): str(d) for d in range(10)}
KEY_TO_SYMBOL.update({ord("+"): "+", ord("-"): "-", ord("*"): "x",
                      ord("x"): "x", ord("/"): "/", ord("="): "=",
                      ord("C"): "C"})


class AppWindow:
    """Fenetre, souris, clavier. Le calcul est fait par MagicPaperEngine."""

    def __init__(self, engine: MagicPaperEngine, mouse_mode: bool = False,
                 show_hand: bool = True, piano: Optional[PianoMode] = None):
        self.engine = engine
        self.mouse_mode = mouse_mode
        self.show_hand = show_hand
        self.piano = piano
        self.piano_on = False
        self.show_help = True
        self.manual = ManualCorners()
        self.manual_mode = False
        self.selected_index = -1
        self.mouse_pointer = MousePointer() if mouse_mode else None
        self.frame_w = 0
        self._warp_scale = 1.0
        self._warp_origin = (0, 0)
        self.quit = False
        self.message = ""
        self.message_until = 0.0

    # ----------------------------------------------------------- utilitaires
    def notify(self, text: str, seconds: float = 2.5) -> None:
        self.message = text
        self.message_until = time.time() + seconds

    def _to_sheet(self, x: int, y: int) -> Optional[Tuple[float, float]]:
        """Coordonnees fenetre -> coordonnees feuille redressee."""
        if x >= self.frame_w:          # panneau de droite (feuille a plat)
            if self._warp_scale <= 0:
                return None
            sx = (x - self._warp_origin[0]) / self._warp_scale
            sy = (y - self._warp_origin[1]) / self._warp_scale
            return (float(sx), float(sy))
        if self.engine.H is None:      # vue camera -> feuille
            return None
        from .sheet import transform_points
        p = transform_points(self.engine.H, np.array([[x, y]], np.float32))[0]
        return (float(p[0]), float(p[1]))

    # --------------------------------------------------------------- souris
    def on_mouse(self, event: int, x: int, y: int, flags: int, _p) -> None:
        if self.manual_mode and event == cv2.EVENT_LBUTTONDOWN \
                and x < self.frame_w:
            self.manual.add(x, y)
            if self.manual.complete:
                self.engine.set_manual_corners(self.manual.corners())
                self.manual_mode = False
                self.notify("coins fixes manuellement")
            else:
                self.notify(f"coin {len(self.manual.points)}/4")
            return

        if event == cv2.EVENT_MOUSEMOVE and self.mouse_pointer is not None:
            if x < self.frame_w:
                self.mouse_pointer.set_position(x, y)
            else:                      # la souris est sur le panneau feuille
                sheet = self._to_sheet(x, y)
                if sheet is not None and self.engine.H is not None:
                    inv = np.linalg.inv(self.engine.H)
                    from .sheet import transform_points
                    p = transform_points(inv, np.array([sheet], np.float32))[0]
                    self.mouse_pointer.set_position(float(p[0]), float(p[1]))
            return

        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            sheet = self._to_sheet(x, y)
            if sheet is None:
                return
            index = self.engine.tracker.index_at(*sheet)
            if index < 0:
                self.selected_index = -1
                return
            self.selected_index = index
            if event == cv2.EVENT_RBUTTONDOWN:
                res = self.engine.correct_key_at(*sheet)
                if res:
                    self.notify(f"touche {res[0] + 1} -> {pretty(res[1])}")
            else:
                sym = self.engine.tracker.keys[index].symbol
                self.notify(f"touche {index + 1} ({pretty(sym)}) : "
                            f"tapez le bon symbole")

    # -------------------------------------------------------------- clavier
    def on_key(self, key: int) -> None:
        if key in (ord("q"), 27):
            self.quit = True
        elif key == ord("r"):
            self.engine.reset_layout()
            self.selected_index = -1
            self.notify("grille oubliee : re-verrouillage en cours")
        elif key == ord("c"):
            self.engine.expression.clear()
            self.notify("calcul efface")
        elif key == ord("m"):
            self.manual_mode = True
            self.manual.reset()
            self.notify("cliquez les 4 coins de la feuille")
        elif key == ord("a"):
            self.engine.set_manual_corners(None)
            self.manual_mode = False
            self.notify("detection automatique des coins")
        elif key == ord("h"):
            self.show_help = not self.show_help
        elif key == ord("p") and self.piano is not None:
            self.piano_on = not self.piano_on
            self.engine.expression.clear()
            self.notify("mode piano" if self.piano_on else "mode calculatrice")
        elif key == ord("s"):
            self.notify(self.save_screenshot())
        elif key in KEY_TO_SYMBOL and self.selected_index >= 0:
            symbol = KEY_TO_SYMBOL[key]
            if self.engine.tracker.correct(self.selected_index, symbol):
                self.notify(f"touche {self.selected_index + 1} corrigee "
                            f"-> {pretty(symbol)}")
                self.selected_index = -1

    def save_screenshot(self, image: Optional[np.ndarray] = None) -> str:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        path = os.path.join(REPORTS_DIR,
                            f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png")
        if image is not None:
            cv2.imwrite(path, image)
        self._pending_screenshot = path
        return f"capture : {os.path.basename(path)}"

    # ---------------------------------------------------------------- rendu
    def render(self, frame: np.ndarray, state, pointer: PointerState,
               fps: float, extra: Optional[List[str]] = None) -> np.ndarray:
        view = frame.copy()
        self.frame_w = view.shape[1]

        ui.draw_corners(view, state.corners)
        if self.show_hand and pointer.landmarks is not None:
            ui.draw_hand(view, pointer.landmarks)
        if pointer.point is not None:
            ui.draw_pointer(view, pointer.point, state.dwell_progress)
        if self.manual_mode:
            for i, p in enumerate(self.manual.points):
                cv2.circle(view, (int(p[0]), int(p[1])), 7, ui.BLUE, -1)
                ui.draw_text(view, str(i + 1), (int(p[0]) + 9, int(p[1]) - 9),
                             0.6, ui.BLUE, 2)

        warped = state.warped
        if warped is None:
            warped = np.full((self.engine.warp_size[1],
                              self.engine.warp_size[0], 3), 30, np.uint8)
        warped_view = warped.copy()
        ui.draw_keys(warped_view, state.keys, state.locked,
                     active_index=state.active_index,
                     selected_index=self.selected_index)
        if state.pointer_sheet is not None:
            ui.draw_pointer(warped_view, state.pointer_sheet,
                            state.dwell_progress)

        canvas, scale, origin = ui.side_by_side(view, warped_view)
        self._warp_scale = scale
        self._warp_origin = origin

        if self.piano_on and self.piano is not None:
            ui.draw_expression_bar(canvas, self.piano.display(), "", "")
        else:
            ui.draw_expression_bar(canvas, state.expression, state.result,
                                   state.error)

        lines = [
            f"mode : {'PIANO' if self.piano_on else 'CALCULATRICE'}"
            f"  |  pointeur : {'souris' if self.mouse_mode else 'doigt'}",
            f"grille : {state.lock_status}  |  touches : {len(state.keys)}",
            f"{fps:.1f} images/s",
        ]
        if self.engine.classifier.val_accuracy:
            lines.append("modele : exactitude validation "
                         f"{self.engine.classifier.val_accuracy*100:.1f} %")
        elif not self.engine.classifier.trained:
            lines.append("ATTENTION : modele non entraine "
                         "(lancez python -m magicpaper.train)")
        if state.message:
            lines.append(state.message)
        if extra:
            lines.extend(extra)
        if time.time() < self.message_until and self.message:
            lines.append(self.message)
        if self.manual_mode:
            lines.append(f"CLIQUEZ LES 4 COINS ({len(self.manual.points)}/4)")
        ui.draw_status(canvas, lines)
        if self.show_help:
            h = canvas.shape[0]
            ui.draw_panel(canvas, 8, h - 22 * len(HELP_LINES) - 16,
                          canvas.shape[1] - 16, 22 * len(HELP_LINES) + 10, 0.5)
            for i, text in enumerate(HELP_LINES):
                ui.draw_text(canvas, text,
                             (18, h - 22 * (len(HELP_LINES) - i) + 2),
                             0.45, ui.WHITE, 1)
        ui.draw_lock_progress(canvas, state.lock_progress, state.lock_status)
        return canvas


def run(source: str | int = 0, mouse: bool = False, model: str = MODEL_PATH,
        sound: bool = True, loop: bool = False, piano: bool = False,
        dwell: float = 0.5, width: int = 1280, height: int = 720) -> int:
    try:
        video = VideoSource(parse_source(source), width=width, height=height,
                            loop=loop)
    except Exception as exc:
        print(f"[erreur] {exc}")
        print("Astuce : essayez --source 1, ou --source chemin/video.mp4")
        return 2

    player = SoundPlayer(sound)
    player.prebuild()
    engine = MagicPaperEngine(classifier=Classifier(model), sound=player,
                              dwell_seconds=dwell)
    piano_mode = PianoMode(player)
    window = AppWindow(engine, mouse_mode=mouse, piano=piano_mode)
    window.piano_on = bool(piano)

    hand: Optional[HandPointer] = None
    if not mouse:
        hand = HandPointer()
        if not hand.available:
            print(f"[main] {hand.reason}")
            print("[main] bascule automatique en mode souris")
            window.mouse_mode = True
            window.mouse_pointer = MousePointer()
            hand = None

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(1700, width + 420), height)
    cv2.setMouseCallback(WINDOW, window.on_mouse)

    fps = 0.0
    last = time.time()
    print("[main] demarre. 'q' pour quitter, 'h' pour l'aide.")
    try:
        while not window.quit:
            ok, frame = video.read()
            if not ok:
                print("[main] fin du flux video")
                break
            now = video.timestamp()

            if window.mouse_pointer is not None:
                pointer = window.mouse_pointer.update(frame, now)
            elif hand is not None:
                pointer = hand.update(frame, now)
            else:
                pointer = PointerState(found=False)

            if window.piano_on and piano_mode is not None:
                engine.on_press = piano_mode.on_press
                engine.play_default_sound = False
            else:
                engine.on_press = None
                engine.play_default_sound = True

            state = engine.process(frame, now, pointer)

            dt = time.time() - last
            last = time.time()
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            canvas = window.render(frame, state, pointer, fps)
            pending = getattr(window, "_pending_screenshot", None)
            if pending:
                cv2.imwrite(pending, canvas)
                window._pending_screenshot = None
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                window.on_key(key)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        video.release()
        if hand is not None:
            hand.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Magic Paper")
    ap.add_argument("--source", default="0",
                    help="indice de camera (0, 1, ...) ou fichier video")
    ap.add_argument("--mouse", action="store_true",
                    help="mode souris : la souris remplace le doigt")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--loop", action="store_true",
                    help="rejouer la video en boucle")
    ap.add_argument("--piano", action="store_true",
                    help="demarrer en mode piano")
    ap.add_argument("--dwell", type=float, default=0.5,
                    help="duree de maintien pour un appui (secondes)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args(argv)
    return run(source=args.source, mouse=args.mouse, model=args.model,
               sound=not args.no_sound, loop=args.loop, piano=args.piano,
               dwell=args.dwell, width=args.width, height=args.height)


if __name__ == "__main__":
    sys.exit(main())
