"""Constantes partagees du projet Magic Paper."""
from __future__ import annotations

import os

# --- Chemins -----------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")
ASSETS_DIR = os.path.join(ROOT, "assets")
MODEL_PATH = os.path.join(MODELS_DIR, "cnn16.pt")
HAND_TASK_PATH = os.path.join(ASSETS_DIR, "hand_landmarker.task")

# --- Classes -----------------------------------------------------------
# 16 classes : 0-9 puis les 6 symboles.
CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
           "+", "-", "x", "/", "=", "C"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Affichage joli (le modele travaille avec 'x' et '/')
DISPLAY = {"x": "×", "/": "÷"}


def pretty(symbol: str) -> str:
    """Symbole tel qu'on l'affiche a l'ecran."""
    return DISPLAY.get(symbol, symbol)


# --- Image -------------------------------------------------------------
IMG_SIZE = 28          # entree du CNN
INNER_SIZE = 20        # taille du glyphe centre dans l'image 28x28 (style MNIST)

# Feuille redressee (ratio A4 portrait ~1:1.414)
WARP_W = 800
WARP_H = 1130
WARP_SIZE = (WARP_W, WARP_H)

# --- Detection des cases ----------------------------------------------
BOX_MIN_AREA_RATIO = 0.0025   # par rapport a l'aire de la feuille redressee
BOX_MAX_AREA_RATIO = 0.12
BOX_MIN_ASPECT = 0.45         # largeur/hauteur
BOX_MAX_ASPECT = 2.2
BOX_INSET = 0.18              # fraction du cote rognee pour enlever le trait

# --- Verrouillage de la grille ----------------------------------------
LOCK_FRAMES = 12              # images consecutives stables avant verrouillage
LOCK_TOLERANCE = 12.0         # px de tolerance sur les centres entre 2 images

# --- Appui (dwell) -----------------------------------------------------
DWELL_SECONDS = 0.5           # temps d'immobilite sur une touche
DWELL_MOVE_TOLERANCE = 28.0   # px : au-dela, on considere que le doigt bouge
RELEASE_FRAMES = 2            # images hors de la touche avant de re-armer

# --- Divers ------------------------------------------------------------
CONF_LOW = 0.55               # sous ce seuil, la touche est marquee "incertaine"
MAX_EXPR_LEN = 32

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR):
    os.makedirs(_d, exist_ok=True)
