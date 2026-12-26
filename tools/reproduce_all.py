"""Regenere TOUTES les mesures et tous les graphiques du rapport.

Une seule commande pour reproduire chaque chiffre de RAPPORT.md (sauf ceux
qui demandent une vraie camera, voir TEST_ME.md).

    python tools/reproduce_all.py              (sans reentrainer)
    python tools/reproduce_all.py --train      (reentraine aussi, ~8 min)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from magicpaper.config import MODEL_PATH, REPORTS_DIR

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(label: str, args: list) -> None:
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    code = subprocess.call([PY] + args, cwd=ROOT)
    if code != 0:
        print(f"[!] {label} a echoue (code {code})")


def mesures_geometrie_et_vitesse() -> dict:
    """Precision des coins et temps par etape (section 4.4 et 4.5)."""
    import cv2

    from magicpaper.boxes import find_boxes, sort_boxes_grid
    from magicpaper.classify import Classifier
    from magicpaper.engine import MagicPaperEngine
    from magicpaper.pointer import PointerState
    from magicpaper.sheet import (detect_sheet, homography_from_corners,
                                  warp_sheet)
    from magicpaper.sound import SoundPlayer
    from magicpaper.synth import draw_finger, make_scene

    print(f"\n{'=' * 70}\nGEOMETRIE ET VITESSE\n{'=' * 70}")
    errs = []
    for s in range(40):
        sc = make_scene(seed=500 + s)
        c = detect_sheet(sc.frame)
        errs.append(np.nan if c is None else float(np.abs(c - sc.corners).max()))
    errs = np.array(errs)
    trouvees = int(np.isfinite(errs).sum())
    print(f"feuille detectee        : {trouvees}/40")
    print(f"erreur max moyenne      : {np.nanmean(errs):.2f} px")
    print(f"pire cas                : {np.nanmax(errs):.2f} px")

    sc = make_scene(seed=7)
    clf = Classifier()

    def chrono(f, n=25):
        f()
        t = time.perf_counter()
        for _ in range(n):
            f()
        return (time.perf_counter() - t) / n * 1000

    H = homography_from_corners(detect_sheet(sc.frame))
    w = warp_sheet(sc.frame, H)
    bs = sort_boxes_grid(find_boxes(w))
    t_sheet = chrono(lambda: detect_sheet(sc.frame))
    t_warp = chrono(lambda: warp_sheet(sc.frame, H))
    t_boxes = chrono(lambda: find_boxes(w))
    t_cnn = chrono(lambda: clf.classify_boxes(w, bs))
    print(f"detection feuille       : {t_sheet:.1f} ms")
    print(f"redressement            : {t_warp:.1f} ms")
    print(f"detection des cases     : {t_boxes:.1f} ms")
    print(f"CNN sur 16 imagettes    : {t_cnn:.1f} ms")

    eng = MagicPaperEngine(classifier=clf, sound=SoundPlayer(enabled=False))
    t0 = time.perf_counter()
    n_lock = 0
    while not eng.tracker.locked and n_lock < 60:
        eng.process(sc.frame, n_lock * 0.05)
        n_lock += 1
    t_recherche = (time.perf_counter() - t0) / max(1, n_lock) * 1000
    print(f"phase de recherche      : {t_recherche:.1f} ms/image, "
          f"verrouillee en {n_lock} images")

    pt = (640.0, 400.0)
    frame = draw_finger(sc.frame, pt)
    ps = PointerState(found=True, point=pt, occludes_sheet=True)
    t0 = time.perf_counter()
    for i in range(60):
        eng.process(frame, 2.0 + i * 0.05, ps)
    t_verrouille = (time.perf_counter() - t0) / 60 * 1000
    print(f"grille verrouillee      : {t_verrouille:.1f} ms/image")

    t_hand = None
    try:
        from magicpaper.hands import HandTracker
        ht = HandTracker()
        if ht.available:
            ht.detect(frame, 0)
            t0 = time.perf_counter()
            for i in range(30):
                ht.detect(frame, 1000 + i * 50)
            t_hand = (time.perf_counter() - t0) / 30 * 1000
            print(f"MediaPipe HandLandmarker: {t_hand:.1f} ms")
        ht.close()
    except Exception as exc:
        print(f"MediaPipe indisponible  : {exc}")

    res = {
        "feuilles_detectees_sur_40": trouvees,
        "erreur_coins_moyenne_px": round(float(np.nanmean(errs)), 2),
        "erreur_coins_pire_px": round(float(np.nanmax(errs)), 2),
        "ms_detection_feuille": round(t_sheet, 1),
        "ms_redressement": round(t_warp, 1),
        "ms_detection_cases": round(t_boxes, 1),
        "ms_cnn_16": round(t_cnn, 1),
        "ms_mediapipe": round(t_hand, 1) if t_hand else None,
        "ms_phase_recherche": round(t_recherche, 1),
        "ms_grille_verrouillee": round(t_verrouille, 1),
        "images_avant_verrouillage": n_lock,
        "machine": platform.processor(),
    }
    with open(os.path.join(REPORTS_DIR, "performance.json"), "w",
              encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true",
                    help="reentrainer le modele (~8 minutes)")
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--quick", action="store_true",
                    help="moins de scenes, pour une verification rapide")
    args = ap.parse_args()
    if args.quick:
        args.scenes = 15

    t0 = time.time()
    if args.train:
        run("ENTRAINEMENT (15 epoques, 1400 exemples/classe)",
            ["-m", "magicpaper.train", "--epochs", "15", "--per-class", "1400"])
    elif not os.path.exists(MODEL_PATH):
        print("[!] modele absent : lancez avec --train")
        return 1

    run("IMAGES ET VIDEOS DE DEMONSTRATION", ["tools/make_demo.py"])
    run(f"PIPELINE - glyphes synthetiques ({args.scenes} scenes)",
        ["tools/eval_pipeline.py", "--scenes", str(args.scenes)])
    run(f"PIPELINE - images de validation ({args.scenes} scenes)",
        ["tools/eval_pipeline.py", "--scenes", str(args.scenes), "--holdout"])
    run("50 APPUIS GUIDES (simulation)",
        ["tools/live_eval.py", "--simulate", "--trials", "50"])
    run("ROBUSTESSE (flou, bruit, perspective)",
        ["tools/robustness.py", "--scenes", "15" if args.quick else "25"])
    mesures_geometrie_et_vitesse()
    run("TESTS AUTOMATIQUES", ["-m", "pytest", "tests", "-q"])

    print(f"\n{'=' * 70}")
    print(f"Termine en {time.time() - t0:.0f} s.")
    print(f"Tous les resultats sont dans : {REPORTS_DIR}")
    print("Les chiffres qui demandent une vraie camera restent a mesurer :")
    print("   voir TEST_ME.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
