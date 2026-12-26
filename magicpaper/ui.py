"""Dessin des surcouches : touches, anneau de progression, bandeau du calcul."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import pretty
from .layout import Key

# couleurs BGR
GREEN = (90, 200, 90)
AMBER = (40, 170, 240)
RED = (70, 70, 230)
BLUE = (210, 150, 60)
WHITE = (255, 255, 255)
DARK = (40, 40, 45)
GREY = (160, 160, 165)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_text(img: np.ndarray, text: str, org: Tuple[int, int],
              scale: float = 0.6, color=WHITE, thickness: int = 1,
              shadow: bool = True) -> None:
    """Texte avec un contour noir, pour rester lisible sur n'importe quel fond.

    Attention : dans OpenCV, l'avance entre deux caracteres des polices
    Hershey depend de l'epaisseur du trait. Dessiner le contour plus epais
    que le texte produit donc une chaine PLUS LONGUE, dont la fin depasse et
    apparait comme un texte fantome. On garde la MEME epaisseur et on decale
    le contour dans les quatre directions.
    """
    if shadow:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cv2.putText(img, text, (org[0] + dx, org[1] + dy), FONT, scale,
                        (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_panel(img: np.ndarray, x: int, y: int, w: int, h: int,
               alpha: float = 0.55, color=(25, 25, 30)) -> None:
    """Rectangle semi-transparent (pour que le texte reste lisible)."""
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def draw_keys(img: np.ndarray, keys: Sequence[Key], locked: bool,
              active_index: int = -1, selected_index: int = -1,
              scale: float = 1.0, offset: Tuple[int, int] = (0, 0)) -> None:
    """Trace les touches reconnues sur la feuille redressee."""
    ox, oy = offset
    for i, key in enumerate(keys):
        b = key.box
        x0 = int(b.x * scale) + ox
        y0 = int(b.y * scale) + oy
        x1 = int((b.x + b.w) * scale) + ox
        y1 = int((b.y + b.h) * scale) + oy
        if i == selected_index:
            color, thick = BLUE, 3
        elif i == active_index:
            color, thick = GREEN, 3
        elif key.uncertain:
            color, thick = RED, 2
        elif locked:
            color, thick = GREEN, 2
        else:
            color, thick = AMBER, 2
        cv2.rectangle(img, (x0, y0), (x1, y1), color, thick)
        label = pretty(key.symbol)
        draw_text(img, label, (x0 + 5, y0 + 24), 0.8, color, 2)
        if key.corrected:
            draw_text(img, "corr.", (x0 + 5, y1 - 8), 0.4, BLUE, 1)
        elif key.confidence > 0:
            draw_text(img, f"{key.confidence*100:.0f}%", (x0 + 5, y1 - 8),
                      0.42, GREY, 1)


def draw_progress_ring(img: np.ndarray, center: Tuple[float, float],
                       progress: float, radius: int = 34,
                       color=GREEN, bg=(70, 70, 75), thickness: int = 6) -> None:
    """Anneau qui se remplit pendant le maintien du doigt."""
    c = (int(round(center[0])), int(round(center[1])))
    cv2.circle(img, c, radius, bg, thickness, cv2.LINE_AA)
    p = float(np.clip(progress, 0.0, 1.0))
    if p > 0:
        end = -90 + int(360 * p)
        cv2.ellipse(img, c, (radius, radius), 0, -90, end, color,
                    thickness, cv2.LINE_AA)
    if p >= 1.0:
        cv2.circle(img, c, max(2, radius - thickness - 3), color, -1,
                   cv2.LINE_AA)


def draw_pointer(img: np.ndarray, point: Tuple[float, float],
                 progress: float = 0.0, color=GREEN) -> None:
    c = (int(round(point[0])), int(round(point[1])))
    cv2.circle(img, c, 7, WHITE, -1, cv2.LINE_AA)
    cv2.circle(img, c, 7, DARK, 2, cv2.LINE_AA)
    if progress > 0:
        draw_progress_ring(img, point, progress, radius=28, color=color)


def draw_expression_bar(img: np.ndarray, expression: str, result: str,
                        error: str = "", height: int = 96) -> None:
    """Bandeau du haut : l'expression en cours et le resultat."""
    h, w = img.shape[:2]
    draw_panel(img, 0, 0, w, height, alpha=0.62)
    draw_text(img, expression or "_", (16, 46), 1.25, WHITE, 2)
    if error:
        draw_text(img, error, (16, height - 18), 0.66, RED, 2)
    elif result:
        text = f"= {result}"
        size = cv2.getTextSize(text, FONT, 1.25, 3)[0]
        draw_text(img, text, (w - size[0] - 20, 46), 1.25, GREEN, 3)


def draw_status(img: np.ndarray, lines: Sequence[str],
                origin: Tuple[int, int] = (16, 0), top: int = 110) -> None:
    h, w = img.shape[:2]
    pad = 10
    widths = [cv2.getTextSize(t, FONT, 0.52, 1)[0][0] for t in lines] or [0]
    box_w = min(img.shape[1] - origin[0], max(widths) + 3 * pad)
    box_h = len(lines) * 22 + pad
    draw_panel(img, origin[0] - pad, top - pad, box_w, box_h, alpha=0.5)
    for i, text in enumerate(lines):
        draw_text(img, text, (origin[0], top + 16 + i * 22), 0.52, WHITE, 1)


def draw_lock_progress(img: np.ndarray, progress: float, status: str) -> None:
    """Barre d'avancement du verrouillage de la grille."""
    h, w = img.shape[:2]
    bar_w = int(w * 0.3)
    x = w - bar_w - 20
    y = h - 36
    draw_panel(img, x - 10, y - 24, bar_w + 20, 50, alpha=0.5)
    draw_text(img, status, (x, y - 6), 0.5, WHITE, 1)
    cv2.rectangle(img, (x, y), (x + bar_w, y + 12), (90, 90, 95), -1)
    cv2.rectangle(img, (x, y), (x + int(bar_w * progress), y + 12),
                  GREEN if progress >= 1 else AMBER, -1)
    cv2.rectangle(img, (x, y), (x + bar_w, y + 12), (200, 200, 205), 1)


def draw_corners(img: np.ndarray, corners: Optional[np.ndarray],
                 color=AMBER) -> None:
    if corners is None:
        return
    pts = np.asarray(corners, dtype=np.int32).reshape(-1, 2)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, tuple(p), 6, color, -1, cv2.LINE_AA)
        draw_text(img, str(i + 1), (p[0] + 8, p[1] - 8), 0.5, color, 1)


def draw_hand(img: np.ndarray, landmarks: Optional[np.ndarray]) -> None:
    """Squelette de la main (pour verifier le suivi a l'oeil)."""
    if landmarks is None:
        return
    links = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
             (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
    pts = np.asarray(landmarks, dtype=np.int32)
    for a, b in links:
        if a < len(pts) and b < len(pts):
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), (200, 200, 90), 2,
                     cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 3, (60, 220, 240), -1, cv2.LINE_AA)


def side_by_side(frame: np.ndarray, warped: np.ndarray,
                 warped_width: int = 420) -> np.ndarray:
    """Assemble la vue camera et la vue feuille redressee."""
    h = frame.shape[0]
    wh, ww = warped.shape[:2]
    scale = min(warped_width / ww, h / wh)
    small = cv2.resize(warped, (max(1, int(ww * scale)), max(1, int(wh * scale))))
    panel = np.full((h, warped_width, 3), 22, dtype=np.uint8)
    y0 = (h - small.shape[0]) // 2
    panel[y0:y0 + small.shape[0], :small.shape[1]] = small
    return np.hstack([frame, panel]), scale, (frame.shape[1], y0)
