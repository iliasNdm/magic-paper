"""Capture de VOTRE ecriture, puis reentrainement en une commande.

Principe : vous dessinez une feuille avec la disposition connue (4 x 4) :

        7  8  9  div
        4  5  6  x
        1  2  3  -
        C  0  =  +

L'outil detecte les 16 cases, decoupe les 16 symboles et les enregistre avec
leur etiquette. Un seul appui sur ESPACE = 16 exemples etiquetes.
Recommencez avec plusieurs feuilles, plusieurs angles et plusieurs eclairages.

    python tools/capture_handwriting.py                 (capture)
    python tools/capture_handwriting.py --train         (capture puis entraine)
    python tools/capture_handwriting.py --train-only    (entraine seulement)

Touches : ESPACE capturer | m coins manuels | a coins auto | u annuler
          la derniere capture | q quitter (et entrainer si --train)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magicpaper import ui
from magicpaper.boxes import extract_symbol, find_boxes, sort_boxes_grid
from magicpaper.capture import VideoSource, parse_source
from magicpaper.config import CLASSES, DATA_DIR, pretty
from magicpaper.datasets import SAFE_NAMES
from magicpaper.sheet import ManualCorners, detect_sheet, homography_from_corners, warp_sheet
from magicpaper.synth import DEFAULT_LAYOUT

DEFAULT_DIR = os.path.join(DATA_DIR, "handwriting")
WINDOW = "Magic Paper - capture de votre ecriture"


def flat_layout(layout=None) -> List[str]:
    return [s for ligne in (layout or DEFAULT_LAYOUT) for s in ligne]


def counts(out_dir: str) -> Dict[str, int]:
    res = {}
    for cls in CLASSES:
        folder = os.path.join(out_dir, SAFE_NAMES[cls])
        res[cls] = (len([f for f in os.listdir(folder) if f.endswith(".png")])
                    if os.path.isdir(folder) else 0)
    return res


def save_batch(warped: np.ndarray, boxes, labels: List[str],
               out_dir: str) -> List[str]:
    """Enregistre les 16 imagettes etiquetees. Renvoie les fichiers ecrits."""
    written: List[str] = []
    # horodatage a la milliseconde : deux captures dans la meme seconde ne
    # doivent pas ecraser leurs fichiers
    stamp = (time.strftime("%Y%m%d_%H%M%S")
             + f"_{int(time.time() * 1000) % 1000:03d}")
    for i, (box, label) in enumerate(zip(boxes, labels)):
        img = extract_symbol(warped, box)
        if img is None:
            continue
        folder = os.path.join(out_dir, SAFE_NAMES[label])
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{stamp}_{i:02d}.png")
        cv2.imwrite(path, img)
        written.append(path)
    return written


def capture(source="0", out_dir: str = DEFAULT_DIR, layout=None,
            width: int = 1280, height: int = 720) -> Dict[str, int]:
    labels = flat_layout(layout)
    os.makedirs(out_dir, exist_ok=True)
    try:
        video = VideoSource(parse_source(source), width=width, height=height)
    except Exception as exc:
        print(f"[erreur] {exc}")
        return counts(out_dir)

    manual = ManualCorners()
    manual_mode = False
    fixed: Optional[np.ndarray] = None
    last_batch: List[str] = []
    message = ""
    message_until = 0.0
    total = 0

    def on_mouse(event, x, y, flags, _p):
        nonlocal manual_mode, fixed
        if manual_mode and event == cv2.EVENT_LBUTTONDOWN:
            manual.add(x, y)
            if manual.complete:
                fixed = manual.corners()
                manual_mode = False

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"[capture] dossier : {out_dir}")
    print("[capture] ESPACE = enregistrer les 16 symboles | q = terminer")

    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            coins = fixed if fixed is not None else detect_sheet(frame)
            view = frame.copy()
            warped = None
            boxes = []
            if coins is not None:
                H = homography_from_corners(coins)
                warped = warp_sheet(frame, H)
                boxes = sort_boxes_grid(find_boxes(warped))
                ui.draw_corners(view, coins)

            pret = warped is not None and len(boxes) == len(labels)
            vue_feuille = (warped.copy() if warped is not None
                           else np.full((1130, 800, 3), 30, np.uint8))
            for i, b in enumerate(boxes):
                couleur = ui.GREEN if pret else ui.RED
                cv2.rectangle(vue_feuille, (b.x, b.y), (b.x + b.w, b.y + b.h),
                              couleur, 3)
                if pret:
                    ui.draw_text(vue_feuille, pretty(labels[i]),
                                 (b.x + 6, b.y + 30), 0.9, couleur, 2)

            canvas, _, _ = ui.side_by_side(view, vue_feuille)
            c = counts(out_dir)
            total_img = sum(c.values())
            lignes = [
                f"cases detectees : {len(boxes)} / {len(labels)}"
                + ("   PRET" if pret else "   ajustez la feuille"),
                f"exemples enregistres : {total_img} "
                f"(min par classe : {min(c.values()) if c else 0})",
                "ESPACE capturer | u annuler | m coins manuels | "
                "a coins auto | q terminer",
            ]
            if manual_mode:
                lignes.append(f"CLIQUEZ LES 4 COINS ({len(manual.points)}/4)")
            if time.time() < message_until:
                lignes.append(message)
            ui.draw_status(canvas, lignes, top=24)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and pret:
                last_batch = save_batch(warped, boxes, labels, out_dir)
                total += len(last_batch)
                message = f"+{len(last_batch)} exemples"
                message_until = time.time() + 1.5
                print(f"[capture] {message} (total {total})")
            elif key == ord(" "):
                message = "les 16 cases ne sont pas toutes visibles"
                message_until = time.time() + 1.5
            elif key == ord("u") and last_batch:
                for p in last_batch:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                total -= len(last_batch)
                message = f"-{len(last_batch)} annules"
                message_until = time.time() + 1.5
                last_batch = []
            elif key == ord("m"):
                manual_mode = True
                manual.reset()
                fixed = None
            elif key == ord("a"):
                fixed = None
                manual_mode = False
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        video.release()
        cv2.destroyAllWindows()
    return counts(out_dir)


def retrain(out_dir: str = DEFAULT_DIR, epochs: int = 15,
            per_class: int = 1400) -> dict:
    from magicpaper.train import train
    print(f"[entrainement] avec vos donnees : {out_dir}")
    return train(epochs=epochs, per_class=per_class, extra_dir=out_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0")
    ap.add_argument("--out", default=DEFAULT_DIR)
    ap.add_argument("--train", action="store_true",
                    help="reentrainer juste apres la capture")
    ap.add_argument("--train-only", action="store_true",
                    help="reentrainer sans capturer")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--per-class", type=int, default=1400)
    ap.add_argument("--clear", action="store_true",
                    help="effacer les captures precedentes")
    args = ap.parse_args()

    if args.clear and os.path.isdir(args.out):
        shutil.rmtree(args.out)
        print(f"[capture] {args.out} efface")

    if not args.train_only:
        c = capture(args.source, args.out)
        print("[capture] exemples par classe :")
        for cls, n in c.items():
            print(f"   {cls!r:5s} {n}")
        if sum(c.values()) == 0:
            print("[capture] rien de capture : pas de reentrainement")
            return 1

    if args.train or args.train_only:
        meta = retrain(args.out, args.epochs, args.per_class)
        print(f"[entrainement] exactitude validation : "
              f"{meta['val_accuracy']*100:.2f} %")
    else:
        print("\nPour reentrainer avec ces donnees :")
        print(f"   python -m magicpaper.train --extra {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
