"""Genere les images et videos de demonstration (aucune camera requise).

    python tools/make_demo.py
"""
from __future__ import annotations

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magicpaper.config import DATA_DIR, REPORTS_DIR
from magicpaper.synth import make_scene, render_video

VIDEO_DIR = os.path.join(DATA_DIR, "videos")
IMAGE_DIR = os.path.join(DATA_DIR, "images")


def main() -> int:
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    # quelques photos de feuilles, conditions variees
    for i in range(6):
        sc = make_scene(seed=100 + i)
        p = os.path.join(IMAGE_DIR, f"feuille_{i:02d}.png")
        cv2.imwrite(p, sc.frame)
        print("image :", p)

    sc = make_scene(seed=7)
    cv2.imwrite(os.path.join(REPORTS_DIR, "exemple_feuille.png"), sc.frame)

    videos = [
        ("demo_12plus7.avi", ["1", "2", "+", "7", "="]),
        ("demo_9moins4.avi", ["9", "-", "4", "="]),
        ("demo_division_zero.avi", ["6", "/", "0", "="]),
    ]
    for nom, sequence in videos:
        chemin = os.path.join(VIDEO_DIR, nom)
        render_video(chemin, sc, sequence, fps=20, dwell_s=0.8, seed=7)
        taille = os.path.getsize(chemin) // 1024
        print(f"video : {chemin}  ({taille} ko, sequence {''.join(sequence)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
