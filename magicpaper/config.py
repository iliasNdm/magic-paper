"""Constantes partagees du projet Magic Paper."""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")
ASSETS_DIR = os.path.join(ROOT, "assets")
MODEL_PATH = os.path.join(MODELS_DIR, "cnn16.pt")
HAND_TASK_PATH = os.path.join(ASSETS_DIR, "hand_landmarker.task")

CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
           "+", "-", "x", "/", "=", "C"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# le modele travaille avec 'x' et '/', on n'embellit qu'a l'affichage
DISPLAY = {"x": "×", "/": "÷"}


def pretty(symbol: str) -> str:
    return DISPLAY.get(symbol, symbol)


IMG_SIZE = 28
INNER_SIZE = 20        # glyphe centre dans le 28x28, comme MNIST

# ratio A4 portrait (1:1.414)
WARP_W = 800
WARP_H = 1130
WARP_SIZE = (WARP_W, WARP_H)

BOX_MIN_AREA_RATIO = 0.0025   # fraction de l'aire de la feuille redressee
BOX_MAX_AREA_RATIO = 0.12
BOX_MIN_ASPECT = 0.45         # largeur/hauteur
BOX_MAX_ASPECT = 2.2
BOX_INSET = 0.18              # rogne le trait dessine, sinon il compte comme de l'encre

LOCK_FRAMES = 12
LOCK_TOLERANCE = 12.0         # px d'ecart tolere entre les centres de 2 images

DWELL_SECONDS = 0.5
DWELL_MOVE_TOLERANCE = 28.0   # px : au-dela, le doigt est considere en mouvement
RELEASE_FRAMES = 2            # images hors de la touche avant de pouvoir re-appuyer

CONF_LOW = 0.55               # sous ce seuil la touche est marquee incertaine
MAX_EXPR_LEN = 32

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR):
    os.makedirs(_d, exist_ok=True)
