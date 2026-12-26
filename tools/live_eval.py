"""Evaluation en direct : 50 appuis guides, justes / faux, et delai.

L'outil tire une touche au hasard, l'affiche en grand, et attend que vous
appuyiez. Il note :
  * appui JUSTE  : la touche appuyee est celle demandee ;
  * appui FAUX   : vous avez appuye ailleurs ;
  * delai        : temps entre l'affichage de la consigne et l'appui ;
  * abandons     : consigne non realisee dans le temps imparti.

    python tools/live_eval.py                 (camera + doigt)
    python tools/live_eval.py --mouse         (souris, pour verifier l'outil)
    python tools/live_eval.py --trials 50

Les resultats sont ecrits dans reports/live_eval.json et un graphique est
genere dans reports/live_eval.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from magicpaper import ui
from magicpaper.capture import VideoSource, parse_source
from magicpaper.classify import Classifier
from magicpaper.config import MODEL_PATH, REPORTS_DIR, pretty
from magicpaper.engine import MagicPaperEngine
from magicpaper.pointer import HandPointer, MousePointer, PointerState
from magicpaper.press import PressEvent
from magicpaper.sound import SoundPlayer

WINDOW = "Magic Paper - evaluation en direct"


@dataclass
class Trial:
    index: int
    asked: str
    pressed: str = ""
    correct: bool = False
    delay: float = 0.0
    timeout: bool = False


@dataclass
class EvalResult:
    trials: List[Trial] = field(default_factory=list)
    started: str = ""
    mode: str = ""

    # ----------------------------------------------------------- statistiques
    @property
    def done(self) -> List[Trial]:
        return [t for t in self.trials if not t.timeout]

    @property
    def n_correct(self) -> int:
        return sum(t.correct for t in self.trials)

    @property
    def n_wrong(self) -> int:
        return sum((not t.correct) and not t.timeout for t in self.trials)

    @property
    def n_timeout(self) -> int:
        return sum(t.timeout for t in self.trials)

    @property
    def accuracy(self) -> float:
        n = len(self.trials)
        return self.n_correct / n if n else 0.0

    def delays(self) -> List[float]:
        return [t.delay for t in self.done]

    def summary(self) -> Dict:
        d = self.delays()
        return {
            "mode": self.mode,
            "debut": self.started,
            "essais": len(self.trials),
            "justes": self.n_correct,
            "faux": self.n_wrong,
            "abandons": self.n_timeout,
            "taux_de_reussite": round(self.accuracy, 4),
            "delai_moyen_s": round(float(np.mean(d)), 3) if d else None,
            "delai_median_s": round(float(np.median(d)), 3) if d else None,
            "delai_min_s": round(float(np.min(d)), 3) if d else None,
            "delai_max_s": round(float(np.max(d)), 3) if d else None,
            "essais_detail": [asdict(t) for t in self.trials],
        }


def plot(result: EvalResult, path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = result.delays()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), dpi=130)
    ax = axes[0]
    valeurs = [result.n_correct, result.n_wrong, result.n_timeout]
    ax.bar(["justes", "faux", "abandons"], valeurs,
           color=["#2f6fb0", "#d8762a", "#9aa1a9"])
    for i, v in enumerate(valeurs):
        ax.text(i, v + 0.4, str(v), ha="center", fontsize=10)
    ax.set_ylabel("nombre d'appuis")
    ax.set_title(f"Resultat ({result.accuracy*100:.0f} % justes)")
    ax.grid(True, axis="y", color="#d9dde2")
    ax.set_axisbelow(True)

    ax = axes[1]
    if d:
        etendue = float(np.max(d) - np.min(d))
        if etendue < 1e-6:          # tous les delais identiques
            ax.hist(d, bins=1, range=(float(d[0]) - 0.05, float(d[0]) + 0.05),
                    color="#2f6fb0")
        else:
            ax.hist(d, bins=min(15, max(4, len(d) // 3)), color="#2f6fb0")
        ax.axvline(float(np.mean(d)), color="#d8762a", lw=2,
                   label=f"moyenne {np.mean(d):.2f} s")
        ax.legend(frameon=False)
    ax.set_xlabel("delai consigne -> appui (s)")
    ax.set_ylabel("nombre d'appuis")
    ax.set_title("Delai d'appui")
    ax.grid(True, color="#d9dde2")
    ax.set_axisbelow(True)
    for a in axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Magic Paper - evaluation en direct")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


class LiveEvaluator:
    """Logique de l'evaluation, independante de l'affichage (donc testable)."""

    def __init__(self, symbols: List[str], trials: int = 50,
                 timeout: float = 12.0, seed: int = 0):
        self.symbols = list(symbols)
        self.n_trials = trials
        self.timeout = timeout
        self.rng = np.random.default_rng(seed)
        self.result = EvalResult(started=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.current: Optional[str] = None
        self.asked_at = 0.0
        self.finished = False
        self._last: Optional[Trial] = None

    def next_trial(self, now: float) -> Optional[str]:
        if len(self.result.trials) >= self.n_trials:
            self.finished = True
            self.current = None
            return None
        choix = self.symbols[int(self.rng.integers(len(self.symbols)))]
        # on evite de redemander deux fois de suite la meme touche
        while self.current is not None and choix == self.current \
                and len(self.symbols) > 1:
            choix = self.symbols[int(self.rng.integers(len(self.symbols)))]
        self.current = choix
        self.asked_at = now
        return choix

    def on_press(self, event: PressEvent, now: float) -> Optional[Trial]:
        if self.current is None or self.finished:
            return None
        t = Trial(index=len(self.result.trials) + 1, asked=self.current,
                  pressed=event.symbol,
                  correct=event.symbol == self.current,
                  delay=max(0.0, now - self.asked_at))
        self.result.trials.append(t)
        self._last = t
        self.next_trial(now)
        return t

    def check_timeout(self, now: float) -> Optional[Trial]:
        if self.current is None or self.finished:
            return None
        if now - self.asked_at < self.timeout:
            return None
        t = Trial(index=len(self.result.trials) + 1, asked=self.current,
                  pressed="", correct=False, delay=self.timeout, timeout=True)
        self.result.trials.append(t)
        self._last = t
        self.next_trial(now)
        return t

    @property
    def remaining(self) -> int:
        return max(0, self.n_trials - len(self.result.trials))

    @property
    def last(self) -> Optional[Trial]:
        return self._last


def save(result: EvalResult, out_dir: str = REPORTS_DIR) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    j = os.path.join(out_dir, "live_eval.json")
    with open(j, "w", encoding="utf-8") as fh:
        json.dump(result.summary(), fh, indent=2, ensure_ascii=False)
    p = plot(result, os.path.join(out_dir, "live_eval.png"))
    return {"json": j, "png": p}


def run(source="0", trials: int = 50, mouse: bool = False,
        model: str = MODEL_PATH, timeout: float = 12.0,
        dwell: float = 0.5, seed: int = 0) -> int:
    try:
        video = VideoSource(parse_source(source))
    except Exception as exc:
        print(f"[erreur] {exc}")
        return 2

    player = SoundPlayer(True)
    engine = MagicPaperEngine(classifier=Classifier(model), sound=player,
                              dwell_seconds=dwell)
    pointer_src = None
    if mouse:
        pointer_src = MousePointer()
    else:
        hand = HandPointer()
        if not hand.available:
            print(f"[eval] {hand.reason} -> mode souris")
            pointer_src = MousePointer()
            mouse = True
        else:
            pointer_src = hand

    evaluator: Optional[LiveEvaluator] = None
    frame_w = 0

    def on_mouse(event, x, y, flags, _p):
        if mouse and event == cv2.EVENT_MOUSEMOVE and x < frame_w:
            pointer_src.set_position(x, y)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"[eval] {trials} appuis guides. q pour abandonner.")

    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frame_w = frame.shape[1]
            now = video.timestamp()
            pstate = pointer_src.update(frame, now)
            state = engine.process(frame, now, pstate)

            if evaluator is None and state.locked and state.keys:
                symboles = sorted({k.symbol for k in state.keys})
                evaluator = LiveEvaluator(symboles, trials, timeout, seed)
                evaluator.next_trial(now)
                print(f"[eval] grille verrouillee : {len(state.keys)} touches")

            if evaluator is not None and not evaluator.finished:
                if state.event is not None:
                    t = evaluator.on_press(state.event, now)
                    if t:
                        print(f"  {t.index:3d}/{trials}  demande {t.asked!r} "
                              f"-> {t.pressed!r}  "
                              f"{'JUSTE' if t.correct else 'FAUX '}  "
                              f"{t.delay:.2f} s")
                else:
                    t = evaluator.check_timeout(now)
                    if t:
                        print(f"  {t.index:3d}/{trials}  demande {t.asked!r} "
                              f"-> ABANDON")

            canvas = _render(frame, state, pstate, evaluator, engine, mouse)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                engine.reset_layout()
                evaluator = None
            if evaluator is not None and evaluator.finished:
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        video.release()
        if not mouse and hasattr(pointer_src, "close"):
            pointer_src.close()
        cv2.destroyAllWindows()

    if evaluator is None or not evaluator.result.trials:
        print("[eval] aucun appui enregistre")
        return 1
    res = evaluator.result
    res.mode = "souris" if mouse else "doigt (MediaPipe)"
    s = res.summary()
    print("\n===== RESULTAT =====")
    print(f"essais        : {s['essais']}")
    print(f"justes        : {s['justes']}  ({s['taux_de_reussite']*100:.1f} %)")
    print(f"faux          : {s['faux']}")
    print(f"abandons      : {s['abandons']}")
    print(f"delai moyen   : {s['delai_moyen_s']} s")
    print(f"delai median  : {s['delai_median_s']} s")
    chemins = save(res)
    print(f"ecrit : {chemins['json']}")
    print(f"ecrit : {chemins['png']}")
    return 0


def _render(frame, state, pstate, evaluator, engine, mouse):
    view = frame.copy()
    ui.draw_corners(view, state.corners)
    if pstate.landmarks is not None:
        ui.draw_hand(view, pstate.landmarks)
    if pstate.point is not None:
        ui.draw_pointer(view, pstate.point, state.dwell_progress)
    warped = state.warped
    if warped is None:
        warped = np.full((engine.warp_size[1], engine.warp_size[0], 3), 30,
                         np.uint8)
    wv = warped.copy()
    ui.draw_keys(wv, state.keys, state.locked, active_index=state.active_index)
    if state.pointer_sheet is not None:
        ui.draw_pointer(wv, state.pointer_sheet, state.dwell_progress)
    canvas, _, _ = ui.side_by_side(view, wv)

    h, w = canvas.shape[:2]
    if evaluator is None:
        ui.draw_expression_bar(canvas, "preparation...", "", "")
        ui.draw_status(canvas, [f"grille : {state.lock_status}",
                                "posez la feuille bien a plat, sans la main"])
    else:
        consigne = (pretty(evaluator.current) if evaluator.current else "")
        ui.draw_panel(canvas, 0, 0, w, 110, alpha=0.65)
        ui.draw_text(canvas, "APPUYEZ SUR :", (16, 42), 0.8, ui.WHITE, 2)
        ui.draw_text(canvas, consigne, (255, 60), 2.4, ui.GREEN, 4)
        r = evaluator.result
        ui.draw_text(canvas,
                     f"{len(r.trials)}/{evaluator.n_trials}   justes {r.n_correct}"
                     f"   faux {r.n_wrong}   abandons {r.n_timeout}",
                     (w - 520, 42), 0.68, ui.WHITE, 2)
        d = r.delays()
        if d:
            ui.draw_text(canvas, f"delai moyen {np.mean(d):.2f} s",
                         (w - 520, 76), 0.6, ui.AMBER, 2)
        last = evaluator.last
        if last is not None:
            ui.draw_text(canvas,
                         f"dernier : {pretty(last.asked)} -> "
                         f"{pretty(last.pressed) or '-'} "
                         f"{'JUSTE' if last.correct else 'FAUX'}",
                         (16, 96), 0.6,
                         ui.GREEN if last.correct else ui.RED, 2)
    ui.draw_lock_progress(canvas, state.lock_progress, state.lock_status)
    return canvas


# ---------------------------------------------------------------- simulation
def simulate(trials: int = 50, model: str = MODEL_PATH, seed: int = 0,
             fps: int = 20, dwell: float = 0.5, verbose: bool = True
             ) -> EvalResult:
    """Meme protocole, mais sur des images de synthese et un doigt simule.

    Cela mesure la chaine geometrie -> touche -> maintien -> symbole SANS
    camera ni main reelle. Le suivi MediaPipe n'est donc PAS evalue ici :
    pour cela il faut lancer l'outil avec une vraie camera.
    """
    from magicpaper.synth import draw_finger, make_scene
    from magicpaper.pointer import PointerState

    rng = np.random.default_rng(seed)
    scene = make_scene(seed=10_000 + seed)
    engine = MagicPaperEngine(classifier=Classifier(model),
                              sound=SoundPlayer(enabled=False),
                              dwell_seconds=dwell)
    now = 0.0
    dt = 1.0 / fps
    # 1) verrouillage, sans main
    for _ in range(40):
        state = engine.process(scene.frame, now)
        now += dt
        if state.locked:
            break
    if not engine.tracker.locked:
        raise RuntimeError("la grille ne s'est pas verrouillee")

    symboles = sorted({k.symbol for k in engine.tracker.keys})
    ev = LiveEvaluator(symboles, trials=trials, timeout=8.0, seed=seed)
    ev.next_trial(now)
    repos = (scene.sheet.shape[1] * 0.5, scene.sheet.shape[0] * 0.035)

    while not ev.finished:
        cible = scene.key_center(ev.current)
        if cible is None:                     # touche absente de la feuille
            ev.on_press(PressEvent("", -1, now, 0.0), now)
            continue
        chemin = []
        n_travel = max(1, int(0.5 * fps))
        for i in range(1, n_travel + 1):
            t = i / n_travel
            t = t * t * (3 - 2 * t)
            chemin.append((repos[0] + (cible[0] - repos[0]) * t,
                           repos[1] + (cible[1] - repos[1]) * t))
        chemin += [cible] * int(1.0 * fps)
        n_back = max(1, int(0.35 * fps))
        for i in range(1, n_back + 1):
            t = i / n_back
            t = t * t * (3 - 2 * t)
            chemin.append((cible[0] + (repos[0] - cible[0]) * t,
                           cible[1] + (repos[1] - cible[1]) * t))

        pts_frame = cv2.perspectiveTransform(
            np.array(chemin, np.float32).reshape(-1, 1, 2),
            scene.H_sheet_to_frame).reshape(-1, 2)

        attendu = ev.current
        presse = False
        for p in pts_frame:
            jitter = rng.normal(0, 1.5, 2)
            pt = (float(p[0] + jitter[0]), float(p[1] + jitter[1]))
            frame = draw_finger(scene.frame, pt, angle_deg=float(
                rng.normal(112, 3)))
            state = engine.process(frame, now,
                                   PointerState(found=True, point=pt,
                                                occludes_sheet=True))
            if state.event is not None and not presse:
                t = ev.on_press(state.event, now)
                presse = True
                if verbose and t:
                    print(f"  {t.index:3d}/{trials}  demande {t.asked!r} -> "
                          f"{t.pressed!r}  "
                          f"{'JUSTE' if t.correct else 'FAUX '}  "
                          f"{t.delay:.2f} s")
            now += dt
            if presse and ev.finished:
                break
        if not presse:
            t = ev.check_timeout(now) or ev.on_press(
                PressEvent("", -1, now, 0.0), now)
            if verbose and t:
                print(f"  {t.index:3d}/{trials}  demande {attendu!r} -> ABANDON")

    ev.result.mode = "simulation (images de synthese, doigt simule)"
    return ev.result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--mouse", action="store_true")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--dwell", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--simulate", action="store_true",
                    help="sans camera : images de synthese et doigt simule")
    a = ap.parse_args()
    if a.simulate:
        res = simulate(a.trials, a.model, a.seed, dwell=a.dwell)
        s = res.summary()
        print("\n===== RESULTAT (simulation) =====")
        print(f"essais        : {s['essais']}")
        print(f"justes        : {s['justes']}  "
              f"({s['taux_de_reussite']*100:.1f} %)")
        print(f"faux          : {s['faux']}")
        print(f"abandons      : {s['abandons']}")
        print(f"delai moyen   : {s['delai_moyen_s']} s")
        print(f"delai median  : {s['delai_median_s']} s")
        print(f"delai min/max : {s['delai_min_s']} / {s['delai_max_s']} s")
        chemins = save(res, os.path.join(REPORTS_DIR))
        os.replace(chemins["json"], os.path.join(REPORTS_DIR,
                                                 "sim_eval.json"))
        os.replace(chemins["png"], os.path.join(REPORTS_DIR, "sim_eval.png"))
        print(f"ecrit : {os.path.join(REPORTS_DIR, 'sim_eval.json')}")
        print(f"ecrit : {os.path.join(REPORTS_DIR, 'sim_eval.png')}")
        return 0
    return run(a.source, a.trials, a.mouse, a.model, a.timeout, a.dwell,
               a.seed)


if __name__ == "__main__":
    sys.exit(main())
