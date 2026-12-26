"""Generateur de glyphes "ecrits a la main" a partir de traces vectoriels.

Sert deux buts :
  * fabriquer des donnees synthetiques quand une classe manque dans les jeux
    de donnees reels (HASYv2 / MNIST) ;
  * dessiner les feuilles de test synthetiques (test sans camera).

Chaque symbole est decrit par une liste de traits ; un trait est une liste de
points de controle dans le carre unite [0,1]x[0,1] (y vers le bas).
On ajoute du bruit sur les points, on interpole (Catmull-Rom) puis on trace
avec une epaisseur variable : cela imite un feutre tenu a la main.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

Point = Sequence[float]
Stroke = List[Point]


# --------------------------------------------------------------- helpers
def _arc(cx: float, cy: float, rx: float, ry: float,
         a0: float, a1: float, n: int = 14) -> Stroke:
    """Points sur un arc d'ellipse, angles en degres."""
    angles = np.linspace(math.radians(a0), math.radians(a1), n)
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]


def _line(x0: float, y0: float, x1: float, y1: float, n: int = 5) -> Stroke:
    ts = np.linspace(0.0, 1.0, n)
    return [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in ts]


def _dot(cx: float, cy: float, r: float = 0.045) -> Stroke:
    return _arc(cx, cy, r, r, 0, 350, 9)


# ------------------------------------------------------------ dictionnaire
def _glyph_variants() -> Dict[str, List[List[Stroke]]]:
    g: Dict[str, List[List[Stroke]]] = {}

    g["0"] = [
        [_arc(0.5, 0.5, 0.30, 0.42, 0, 359, 22)],
        [_arc(0.5, 0.5, 0.24, 0.44, -95, 265, 22)],
    ]
    g["1"] = [
        [_line(0.5, 0.08, 0.5, 0.92, 7)],
        [_line(0.32, 0.26, 0.5, 0.08, 4) + _line(0.5, 0.08, 0.5, 0.92, 7)[1:]],
        [_line(0.34, 0.24, 0.52, 0.08, 4) + _line(0.52, 0.08, 0.52, 0.90, 7)[1:],
         _line(0.30, 0.92, 0.74, 0.92, 4)],
    ]
    g["2"] = [
        [_arc(0.5, 0.28, 0.26, 0.20, 190, 370, 14)
         + _line(0.72, 0.36, 0.24, 0.88, 7)[1:]
         + _line(0.24, 0.88, 0.80, 0.88, 5)[1:]],
        [_arc(0.48, 0.30, 0.24, 0.22, 180, 360, 13)
         + _line(0.70, 0.40, 0.22, 0.86, 7)[1:]
         + _line(0.22, 0.86, 0.78, 0.84, 5)[1:]],
    ]
    g["3"] = [
        [_arc(0.48, 0.28, 0.24, 0.19, 185, 390, 14)
         + _arc(0.46, 0.68, 0.27, 0.23, -75, 150, 16)[1:]],
        [_line(0.22, 0.12, 0.74, 0.12, 5)
         + _line(0.74, 0.12, 0.44, 0.44, 4)[1:]
         + _arc(0.44, 0.67, 0.26, 0.25, -70, 160, 15)[1:]],
    ]
    g["4"] = [
        [_line(0.62, 0.10, 0.20, 0.64, 7), _line(0.20, 0.64, 0.82, 0.64, 6),
         _line(0.62, 0.10, 0.62, 0.92, 7)],
        [_line(0.66, 0.12, 0.18, 0.66, 7), _line(0.16, 0.66, 0.84, 0.62, 6),
         _line(0.60, 0.26, 0.64, 0.90, 7)],
    ]
    g["5"] = [
        [_line(0.74, 0.12, 0.30, 0.12, 5)
         + _line(0.30, 0.12, 0.26, 0.46, 4)[1:],
         _arc(0.48, 0.66, 0.27, 0.25, -110, 120, 16)],
        [_line(0.76, 0.10, 0.28, 0.14, 5)
         + _line(0.28, 0.14, 0.24, 0.48, 4)[1:],
         _arc(0.46, 0.68, 0.28, 0.24, -105, 130, 16)],
    ]
    g["6"] = [
        [_arc(0.52, 0.30, 0.26, 0.26, -60, -170, 10)
         + _arc(0.48, 0.66, 0.26, 0.25, 180, 540, 22)[1:]],
        [_line(0.72, 0.10, 0.30, 0.52, 7)
         + _arc(0.48, 0.68, 0.24, 0.23, 190, 540, 20)[1:]],
    ]
    g["7"] = [
        [_line(0.18, 0.12, 0.80, 0.12, 6) + _line(0.80, 0.12, 0.38, 0.92, 8)[1:]],
        [_line(0.16, 0.14, 0.82, 0.10, 6) + _line(0.82, 0.10, 0.40, 0.90, 8)[1:],
         _line(0.32, 0.52, 0.66, 0.50, 4)],
    ]
    g["8"] = [
        [_arc(0.5, 0.30, 0.22, 0.20, 0, 359, 18),
         _arc(0.5, 0.70, 0.26, 0.22, 0, 359, 18)],
        [_arc(0.5, 0.31, 0.21, 0.21, 90, 449, 20)
         + _arc(0.5, 0.71, 0.25, 0.21, -90, 270, 20)[1:]],
    ]
    g["9"] = [
        [_arc(0.52, 0.32, 0.25, 0.23, 0, 359, 20),
         _line(0.77, 0.32, 0.62, 0.92, 7)],
        [_arc(0.50, 0.30, 0.24, 0.22, 30, 390, 20)
         + _line(0.71, 0.41, 0.56, 0.90, 6)[1:]],
    ]
    g["+"] = [
        [_line(0.5, 0.14, 0.5, 0.86, 6), _line(0.14, 0.5, 0.86, 0.5, 6)],
        [_line(0.52, 0.12, 0.48, 0.88, 6), _line(0.12, 0.46, 0.88, 0.52, 6)],
    ]
    g["-"] = [
        [_line(0.10, 0.5, 0.90, 0.5, 7)],
        [_line(0.12, 0.47, 0.88, 0.53, 7)],
    ]
    g["x"] = [
        [_line(0.16, 0.16, 0.84, 0.84, 7), _line(0.84, 0.16, 0.16, 0.84, 7)],
        [_line(0.18, 0.14, 0.86, 0.88, 7), _line(0.82, 0.16, 0.14, 0.82, 7)],
    ]
    # obelus : barre + deux points
    g["/"] = [
        [_line(0.12, 0.5, 0.88, 0.5, 7), _dot(0.5, 0.24), _dot(0.5, 0.76)],
        [_line(0.10, 0.52, 0.90, 0.48, 7), _dot(0.48, 0.22, 0.05),
         _dot(0.52, 0.78, 0.05)],
    ]
    g["="] = [
        [_line(0.12, 0.36, 0.88, 0.36, 6), _line(0.12, 0.64, 0.88, 0.64, 6)],
        [_line(0.14, 0.34, 0.86, 0.38, 6), _line(0.12, 0.66, 0.88, 0.62, 6)],
    ]
    g["C"] = [
        [_arc(0.56, 0.5, 0.32, 0.40, 55, 305, 20)],
        [_arc(0.58, 0.5, 0.30, 0.42, 45, 315, 20)],
    ]
    return g


GLYPHS = _glyph_variants()


# -------------------------------------------------------------- rendering
def _catmull_rom(points: np.ndarray, samples: int = 8) -> np.ndarray:
    """Interpolation douce passant par tous les points de controle."""
    if len(points) < 3:
        return points
    pts = np.vstack([points[0], points, points[-1]])
    out = []
    for i in range(len(pts) - 3):
        p0, p1, p2, p3 = pts[i], pts[i + 1], pts[i + 2], pts[i + 3]
        for t in np.linspace(0, 1, samples, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1)
                              + (-p0 + p2) * t
                              + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-2])
    return np.asarray(out, dtype=np.float32)


def render_glyph(symbol: str,
                 size: int = 28,
                 rng: Optional[np.random.Generator] = None,
                 variant: Optional[int] = None,
                 jitter: float = 0.022,
                 thickness: Optional[float] = None,
                 rotate_deg: Optional[float] = None,
                 slant: Optional[float] = None,
                 ink: int = 255,
                 background: int = 0) -> np.ndarray:
    """Dessine un symbole "a la main" dans une image carree `size`x`size`.

    Par defaut : encre blanche sur fond noir (convention MNIST).
    """
    if rng is None:
        rng = np.random.default_rng()
    if symbol not in GLYPHS:
        raise KeyError(f"glyphe inconnu : {symbol!r}")
    variants = GLYPHS[symbol]
    if variant is None:
        variant = int(rng.integers(len(variants)))
    strokes = variants[variant % len(variants)]

    hi = max(96, size * 4)          # on dessine en haute resolution
    canvas = np.zeros((hi, hi), dtype=np.uint8)

    if thickness is None:
        thickness = rng.uniform(0.055, 0.105)
    if rotate_deg is None:
        rotate_deg = rng.normal(0.0, 5.0)
    if slant is None:
        slant = rng.normal(0.0, 0.08)

    margin = 0.12
    scale = (1.0 - 2 * margin) * hi
    theta = math.radians(rotate_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    # petit etirement anisotrope, comme une ecriture un peu etroite ou large
    sx = rng.uniform(0.88, 1.12)
    sy = rng.uniform(0.88, 1.12)

    def to_px(p: np.ndarray) -> np.ndarray:
        q = p - 0.5
        q = np.stack([q[:, 0] * sx + q[:, 1] * slant, q[:, 1] * sy], axis=1)
        r = np.stack([q[:, 0] * cos_t - q[:, 1] * sin_t,
                      q[:, 0] * sin_t + q[:, 1] * cos_t], axis=1)
        return (r + 0.5) * scale + margin * hi

    base_px = max(2, int(round(thickness * hi)))
    for stroke in strokes:
        pts = np.asarray(stroke, dtype=np.float32)
        pts = pts + rng.normal(0.0, jitter, pts.shape)
        smooth = _catmull_rom(pts, samples=6)
        px = to_px(smooth)
        px = np.clip(px, 0, hi - 1).astype(np.int32)
        # epaisseur legerement variable le long du trait
        n = len(px) - 1
        for k in range(n):
            w = base_px * (1.0 + 0.22 * math.sin(k / max(1, n) * math.pi * 1.7))
            cv2.line(canvas, tuple(px[k]), tuple(px[k + 1]),
                     255, max(1, int(round(w))), lineType=cv2.LINE_AA)

    if size != hi:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    if ink != 255 or background != 0:
        out = np.full_like(canvas, background, dtype=np.uint8)
        alpha = canvas.astype(np.float32) / 255.0
        out = (background * (1 - alpha) + ink * alpha).astype(np.uint8)
        return out
    return canvas


def render_glyph_mask(symbol: str, size: int, rng=None, **kw) -> np.ndarray:
    """Masque de l'encre (0..255), utile pour dessiner sur une feuille."""
    return render_glyph(symbol, size=size, rng=rng, **kw)
