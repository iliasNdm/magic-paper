"""Detection de la feuille et redressement par homographie.

Theorie : une feuille plane vue par une camera subit une homographie (8 ddl).
Quatre correspondances de points suffisent a la determiner. On cherche donc le
plus grand quadrilatere clair de l'image, on ordonne ses coins, et on calcule
la matrice 3x3 qui l'envoie sur un rectangle (la feuille "a plat").
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import WARP_H, WARP_W


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points en (haut-gauche, haut-droit, bas-droit, bas-gauche).

    Astuce classique : la somme x+y est minimale en haut-gauche et maximale en
    bas-droit ; la difference x-y separe les deux autres.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()      # x - y ... en fait y - x
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    peri = cv2.arcLength(contour, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(contour, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    # sinon : rectangle oriente minimal
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    return box.astype(np.float32)


def detect_sheet(frame: np.ndarray,
                 min_area_ratio: float = 0.12,
                 max_area_ratio: float = 0.96) -> Optional[np.ndarray]:
    """Renvoie les 4 coins de la feuille, ou None.

    Deux strategies successives :
      1. seuillage d'Otsu sur le canal de luminance (la feuille est claire) ;
      2. contours de Canny + fermeture morphologique.
    """
    if frame is None or frame.size == 0:
        return None
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    frame_area = float(h * w)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    candidates = []

    # --- strategie 1 : la feuille est la grande zone claire
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              np.ones((9, 9), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              np.ones((9, 9), np.uint8))
    candidates.append(bright)

    # --- strategie 2 : les bords
    edges = cv2.Canny(blur, 40, 140)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    candidates.append(edges)

    best: Optional[np.ndarray] = None
    best_area = min_area_ratio * frame_area
    area_cap = max_area_ratio * frame_area   # une "feuille" qui remplit toute
                                             # l'image n'en est pas une : on
                                             # doit voir ses 4 coins.
    for mask in candidates:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            area = cv2.contourArea(cnt)
            if area < best_area:
                continue
            quad = _quad_from_contour(cnt)
            if quad is None:
                continue
            quad_area = cv2.contourArea(quad.astype(np.float32))
            if quad_area < best_area or quad_area > area_cap:
                continue
            # le quadrilatere doit bien remplir son contour (pas une forme folle)
            if quad_area > 0 and area / quad_area < 0.6:
                continue
            best = order_corners(quad)
            best_area = quad_area
    return best


def homography_from_corners(corners: np.ndarray,
                            size: Tuple[int, int] = (WARP_W, WARP_H)
                            ) -> np.ndarray:
    """Matrice 3x3 envoyant les 4 coins sur le rectangle (0,0)-(W,H)."""
    w, h = size
    src = order_corners(corners)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                   dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def warp_sheet(frame: np.ndarray, H: np.ndarray,
               size: Tuple[int, int] = (WARP_W, WARP_H)) -> np.ndarray:
    """Applique l'homographie : image camera -> feuille a plat."""
    return cv2.warpPerspective(frame, H, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def transform_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transporte des points (N,2) par l'homographie H (coordonnees homogenes)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H.astype(np.float32))
    return out.reshape(-1, 2)


class ManualCorners:
    """Repli : l'utilisateur clique les 4 coins (haut-gauche puis sens horaire)."""

    def __init__(self) -> None:
        self.points: list = []

    def add(self, x: int, y: int) -> bool:
        if len(self.points) < 4:
            self.points.append((float(x), float(y)))
        return self.complete

    @property
    def complete(self) -> bool:
        return len(self.points) == 4

    def reset(self) -> None:
        self.points = []

    def corners(self) -> Optional[np.ndarray]:
        if not self.complete:
            return None
        return order_corners(np.array(self.points, dtype=np.float32))
