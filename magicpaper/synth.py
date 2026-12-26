"""Generateur de scenes synthetiques : feuilles et videos "comme une camera".

Permet de developper et de tester tout le pipeline sans camera :
  * une feuille blanche avec une calculatrice dessinee au feutre ;
  * une deformation perspective (la camera n'est jamais parfaitement au-dessus) ;
  * un fond de bureau, une ombre portee, un gradient d'eclairage, du bruit,
    un leger flou ;
  * un doigt simule qui se deplace de touche en touche.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .boxes import Box
from .sheet import order_corners
from .strokes import render_glyph

# Disposition par defaut : 4x4, les 16 classes exactement une fois.
DEFAULT_LAYOUT: List[List[str]] = [
    ["7", "8", "9", "/"],
    ["4", "5", "6", "x"],
    ["1", "2", "3", "-"],
    ["C", "0", "=", "+"],
]

SHEET_W, SHEET_H = 800, 1130


@dataclass
class Scene:
    """Une image de camera synthetique et sa verite terrain."""
    frame: np.ndarray                       # image BGR "vue par la camera"
    sheet: np.ndarray                       # feuille a plat (sans perspective)
    corners: np.ndarray                     # 4 coins de la feuille dans frame
    boxes: List[Box]                        # cases en coordonnees feuille
    labels: List[str]                       # symbole de chaque case
    H_sheet_to_frame: np.ndarray            # homographie feuille -> camera
    layout: List[List[str]] = field(default_factory=list)

    def key_center(self, symbol: str) -> Optional[Tuple[float, float]]:
        for box, lab in zip(self.boxes, self.labels):
            if lab == symbol:
                return box.center
        return None


# --------------------------------------------------------------- dessin
def _hand_line(img: np.ndarray, p0, p1, rng, color=(40, 40, 45),
               thickness: int = 3, wobble: float = 2.2) -> None:
    """Un trait "a main levee" : legerement ondule, epaisseur variable."""
    p0 = np.array(p0, dtype=np.float32)
    p1 = np.array(p1, dtype=np.float32)
    n = max(4, int(np.linalg.norm(p1 - p0) / 22))
    ts = np.linspace(0, 1, n + 1)
    normal = np.array([-(p1 - p0)[1], (p1 - p0)[0]], dtype=np.float32)
    norm = np.linalg.norm(normal)
    normal = normal / norm if norm > 1e-6 else normal
    offs = rng.normal(0, wobble, n + 1)
    offs[0] *= 0.3
    offs[-1] *= 0.3
    pts = [(p0 + (p1 - p0) * t + normal * o) for t, o in zip(ts, offs)]
    pts = np.array(pts, dtype=np.int32)
    for i in range(len(pts) - 1):
        t = max(1, int(round(thickness + rng.normal(0, 0.45))))
        cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, t,
                 lineType=cv2.LINE_AA)


def draw_hand_rect(img: np.ndarray, x: int, y: int, w: int, h: int, rng,
                   color=(40, 40, 45), thickness: int = 3) -> None:
    """Un rectangle trace a la main (coins imparfaits)."""
    j = lambda: rng.normal(0, 2.5)
    tl = (x + j(), y + j())
    tr = (x + w + j(), y + j())
    br = (x + w + j(), y + h + j())
    bl = (x + j(), y + h + j())
    for a, b in ((tl, tr), (tr, br), (br, bl), (bl, tl)):
        _hand_line(img, a, b, rng, color, thickness)


def draw_symbol(img: np.ndarray, symbol: str, cx: float, cy: float,
                size: int, rng, color=(35, 35, 40)) -> None:
    """Compose un glyphe manuscrit (encre sombre) sur la feuille."""
    mask = render_glyph(symbol, size=max(16, int(size)), rng=rng,
                        thickness=float(rng.uniform(0.07, 0.11)),
                        jitter=float(rng.uniform(0.015, 0.03)))
    mh, mw = mask.shape
    x0 = int(round(cx - mw / 2))
    y0 = int(round(cy - mh / 2))
    x1, y1 = x0 + mw, y0 + mh
    H, W = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    patch = img[y0:y1, x0:x1].astype(np.float32)
    ink = np.array(color, dtype=np.float32)
    img[y0:y1, x0:x1] = (patch * (1 - alpha) + ink * alpha).astype(np.uint8)


def make_sheet(layout: Sequence[Sequence[str]] = None,
               width: int = SHEET_W, height: int = SHEET_H,
               rng: Optional[np.random.Generator] = None,
               title: bool = True
               ) -> Tuple[np.ndarray, List[Box], List[str]]:
    """Dessine la feuille a plat : cases + symboles. Renvoie la verite terrain."""
    if rng is None:
        rng = np.random.default_rng()
    layout = [list(r) for r in (layout or DEFAULT_LAYOUT)]
    rows = len(layout)
    cols = max(len(r) for r in layout)

    paper = np.full((height, width, 3), 247, dtype=np.uint8)
    # grain du papier
    grain = rng.normal(0, 3.0, (height, width, 1))
    paper = np.clip(paper.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    margin_x = int(width * 0.09)
    top = int(height * (0.20 if title else 0.10))
    bottom = int(height * 0.94)
    gap_x = int(width * 0.022)
    gap_y = int(height * 0.018)
    cell_w = (width - 2 * margin_x - (cols - 1) * gap_x) // cols
    cell_h = (bottom - top - (rows - 1) * gap_y) // rows

    if title:
        cv2.putText(paper, "MAGIC PAPER", (margin_x, int(height * 0.11)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (60, 60, 70), 3,
                    cv2.LINE_AA)

    boxes: List[Box] = []
    labels: List[str] = []
    ink = (int(rng.integers(25, 60)), int(rng.integers(25, 60)),
           int(rng.integers(30, 70)))
    thickness = int(rng.integers(3, 5))
    for r, row in enumerate(layout):
        for c, sym in enumerate(row):
            if sym is None or sym == "":
                continue
            x = margin_x + c * (cell_w + gap_x)
            y = top + r * (cell_h + gap_y)
            draw_hand_rect(paper, x, y, cell_w, cell_h, rng, ink, thickness)
            glyph_size = int(min(cell_w, cell_h) * rng.uniform(0.52, 0.66))
            cx = x + cell_w / 2 + rng.normal(0, cell_w * 0.03)
            cy = y + cell_h / 2 + rng.normal(0, cell_h * 0.03)
            draw_symbol(paper, sym, cx, cy, glyph_size, rng, ink)
            boxes.append(Box(x, y, cell_w, cell_h))
            labels.append(sym)
    return paper, boxes, labels


# ------------------------------------------------------- scene / camera
def _desk_background(w: int, h: int, rng) -> np.ndarray:
    base = np.array([int(rng.integers(70, 130)), int(rng.integers(75, 135)),
                     int(rng.integers(80, 145))], dtype=np.float32)
    bg = np.ones((h, w, 3), dtype=np.float32) * base
    # quelques veines de bois / texture
    for _ in range(int(rng.integers(6, 16))):
        y = int(rng.integers(0, h))
        cv2.line(bg, (0, y), (w, y + int(rng.integers(-20, 20))),
                 tuple((base + rng.normal(0, 14, 3)).tolist()),
                 int(rng.integers(2, 9)))
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    return np.clip(bg, 0, 255).astype(np.uint8)


def random_corners(frame_w: int, frame_h: int, rng,
                   strength: float = 1.0) -> np.ndarray:
    """4 coins plausibles pour une feuille vue de biais."""
    mx = frame_w * 0.08
    my = frame_h * 0.05
    w = frame_w - 2 * mx
    h = frame_h - 2 * my
    base = np.array([[mx, my], [mx + w, my], [mx + w, my + h], [mx, my + h]],
                    dtype=np.float32)
    jitter = rng.normal(0, 0.035 * min(frame_w, frame_h) * strength, (4, 2))
    # inclinaison globale : on rapproche/eloigne un bord
    tilt = rng.normal(0, 0.05 * strength)
    base[0, 0] += w * abs(tilt) * (1 if tilt > 0 else 0)
    base[3, 0] += w * abs(tilt) * (1 if tilt > 0 else 0)
    base[1, 0] -= w * abs(tilt) * (0 if tilt > 0 else 1)
    base[2, 0] -= w * abs(tilt) * (0 if tilt > 0 else 1)
    pts = base + jitter
    pts[:, 0] = np.clip(pts[:, 0], 2, frame_w - 3)
    pts[:, 1] = np.clip(pts[:, 1], 2, frame_h - 3)
    return order_corners(pts.astype(np.float32))


def compose_scene(sheet: np.ndarray, boxes: List[Box], labels: List[str],
                  frame_w: int = 1280, frame_h: int = 720,
                  rng: Optional[np.random.Generator] = None,
                  corners: Optional[np.ndarray] = None,
                  shadow: bool = True, noise: float = 4.0,
                  blur: float = 0.8, layout=None) -> Scene:
    """Place la feuille dans une scene de camera (perspective + defauts)."""
    if rng is None:
        rng = np.random.default_rng()
    h, w = sheet.shape[:2]
    if corners is None:
        corners = random_corners(frame_w, frame_h, rng)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                   dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, corners.astype(np.float32))

    bg = _desk_background(frame_w, frame_h, rng)
    warped = cv2.warpPerspective(sheet, H, (frame_w, frame_h))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H,
                               (frame_w, frame_h))

    frame = bg.copy()
    if shadow:
        # ombre portee : masque decale, floute, assombrissant le fond
        off = (int(rng.integers(6, 22)), int(rng.integers(6, 22)))
        M = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
        sh = cv2.warpAffine(mask, M, (frame_w, frame_h))
        sh = cv2.GaussianBlur(sh, (0, 0), float(rng.uniform(8, 20)))
        factor = 1.0 - 0.45 * (sh.astype(np.float32) / 255.0)[..., None]
        frame = np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    m3 = (mask.astype(np.float32) / 255.0)[..., None]
    frame = (frame.astype(np.float32) * (1 - m3)
             + warped.astype(np.float32) * m3)

    # eclairage non uniforme (lampe sur un cote) + vignettage
    gx, gy = np.meshgrid(np.linspace(-1, 1, frame_w), np.linspace(-1, 1, frame_h))
    light = 1.0 + rng.uniform(-0.30, 0.30) * gx + rng.uniform(-0.30, 0.30) * gy
    radius = np.sqrt(gx ** 2 + gy ** 2)
    vign = 1.0 - 0.28 * np.clip(radius / 1.4, 0, 1) ** 2
    frame = frame * (light * vign)[..., None]

    if noise > 0:
        frame = frame + rng.normal(0, noise, frame.shape)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    if blur > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), float(blur))

    return Scene(frame=frame, sheet=sheet, corners=order_corners(corners),
                 boxes=boxes, labels=labels, H_sheet_to_frame=H,
                 layout=layout or DEFAULT_LAYOUT)


def make_scene(seed: int = 0, frame_w: int = 1280, frame_h: int = 720,
               layout: Optional[Sequence[Sequence[str]]] = None,
               **kw) -> Scene:
    """Raccourci : feuille + scene en une fois."""
    rng = np.random.default_rng(seed)
    layout = layout or DEFAULT_LAYOUT
    sheet, boxes, labels = make_sheet(layout, rng=rng)
    return compose_scene(sheet, boxes, labels, frame_w, frame_h, rng=rng,
                         layout=[list(r) for r in layout], **kw)


# ------------------------------------------------------------- le doigt
def draw_finger(frame: np.ndarray, tip_xy: Tuple[float, float],
                angle_deg: float = 115.0, scale: float = 1.0,
                rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Dessine une main stylisee dont le bout de l'index est en `tip_xy`.

    Suffisant pour fabriquer des videos de test : le suivi du vrai doigt
    (MediaPipe) n'est evidemment pas teste par cette image de synthese.
    """
    out = frame.copy()
    h, w = out.shape[:2]
    tip = np.array(tip_xy, dtype=np.float32)
    theta = math.radians(angle_deg)
    direction = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    skin = (150, 175, 205)
    skin_dark = (110, 135, 170)

    finger_len = 150 * scale
    knuckle = tip + direction * finger_len
    palm = knuckle + direction * 95 * scale

    cv2.circle(out, tuple(palm.astype(int)), int(72 * scale), skin, -1,
               cv2.LINE_AA)
    cv2.line(out, tuple(knuckle.astype(int)), tuple(palm.astype(int)),
             skin, int(58 * scale), cv2.LINE_AA)
    cv2.line(out, tuple(tip.astype(int)), tuple(knuckle.astype(int)),
             skin, int(30 * scale), cv2.LINE_AA)
    cv2.circle(out, tuple(tip.astype(int)), int(15 * scale), skin, -1,
               cv2.LINE_AA)
    cv2.circle(out, tuple(tip.astype(int)), int(15 * scale), skin_dark, 2,
               cv2.LINE_AA)
    # ongle
    cv2.circle(out, tuple((tip + direction * 4).astype(int)),
               int(7 * scale), (195, 205, 225), -1, cv2.LINE_AA)
    return out


def finger_path(scene: Scene, sequence: Sequence[str],
                fps: int = 20, dwell_s: float = 0.8,
                travel_s: float = 0.5,
                rest_s: float = 0.35) -> List[Tuple[float, float]]:
    """Trajectoire du bout du doigt (coordonnees feuille) pour une sequence.

    Entre deux touches le doigt passe par un point de repos hors des cases,
    ce qui garantit qu'il QUITTE la touche avant l'appui suivant.
    """
    pts: List[Tuple[float, float]] = []
    h, w = scene.sheet.shape[:2]
    rest = (w * 0.5, h * 0.035)      # en haut, hors de la grille
    current = rest
    for sym in sequence:
        target = scene.key_center(sym)
        if target is None:
            raise KeyError(f"symbole absent de la disposition : {sym!r}")
        n_travel = max(1, int(travel_s * fps))
        for i in range(1, n_travel + 1):
            t = i / n_travel
            # interpolation douce (ease-in-out)
            t = t * t * (3 - 2 * t)
            pts.append((current[0] + (target[0] - current[0]) * t,
                        current[1] + (target[1] - current[1]) * t))
        for _ in range(max(1, int(dwell_s * fps))):
            pts.append((target[0], target[1]))
        n_back = max(1, int(rest_s * fps))
        for i in range(1, n_back + 1):
            t = i / n_back
            t = t * t * (3 - 2 * t)
            pts.append((target[0] + (rest[0] - target[0]) * t,
                        target[1] + (rest[1] - target[1]) * t))
        current = rest
    return pts


def render_video(path: str, scene: Scene, sequence: Sequence[str],
                 fps: int = 20, dwell_s: float = 0.8,
                 jitter_px: float = 1.5, lead_in_s: float = 1.2,
                 seed: int = 0) -> Tuple[str, List]:
    """Ecrit une video MP4/AVI : la feuille fixe, un doigt qui appuie.

    `lead_in_s` secondes sans aucune main au debut : c'est pendant ce temps
    que l'application verrouille la grille (elle refuse de le faire si une
    main cache la feuille). La liste renvoyee contient None pour ces images.
    """
    rng = np.random.default_rng(seed)
    n_lead = max(0, int(lead_in_s * fps))
    sheet_pts = finger_path(scene, sequence, fps=fps, dwell_s=dwell_s)
    frame_pts = cv2.perspectiveTransform(
        np.array(sheet_pts, dtype=np.float32).reshape(-1, 1, 2),
        scene.H_sheet_to_frame).reshape(-1, 2)

    h, w = scene.frame.shape[:2]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ext == ".mp4" else "MJPG"))
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"impossible d'ecrire la video : {path}")
    for _ in range(n_lead):
        writer.write(scene.frame)
    for p in frame_pts:
        jx, jy = rng.normal(0, jitter_px, 2)
        img = draw_finger(scene.frame, (float(p[0] + jx), float(p[1] + jy)),
                          angle_deg=float(rng.normal(112, 3)))
        writer.write(img)
    writer.release()
    all_sheet = [None] * n_lead + list(sheet_pts)
    all_frame = [None] * n_lead + [(float(p[0]), float(p[1]))
                                   for p in frame_pts]
    return path, {"sheet": all_sheet, "frame": all_frame,
                  "fps": fps, "lead_frames": n_lead}


# ------------------------------------------- feuilles a partir d'imagettes
def draw_symbol_bitmap(img: np.ndarray, bitmap: np.ndarray,
                       cx: float, cy: float, size: int,
                       color=(35, 35, 40)) -> None:
    """Compose une imagette (encre blanche sur fond noir) comme de l'encre.

    Sert a fabriquer des feuilles de test avec de VRAIES ecritures (MNIST,
    HASYv2) au lieu des traces generes : l'evaluation est alors independante
    du generateur de glyphes.
    """
    bm = bitmap
    if bm.ndim == 3:
        bm = cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY)
    h0, w0 = bm.shape[:2]
    scale = float(size) / max(h0, w0)
    bm = cv2.resize(bm, (max(1, int(round(w0 * scale))),
                         max(1, int(round(h0 * scale)))),
                    interpolation=cv2.INTER_CUBIC)
    mh, mw = bm.shape[:2]
    x0 = int(round(cx - mw / 2))
    y0 = int(round(cy - mh / 2))
    H, W = img.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + mw > W or y0 + mh > H:
        return
    alpha = np.clip(bm.astype(np.float32) / 255.0, 0, 1)[..., None]
    patch = img[y0:y0 + mh, x0:x0 + mw].astype(np.float32)
    ink = np.array(color, dtype=np.float32)
    img[y0:y0 + mh, x0:x0 + mw] = (patch * (1 - alpha)
                                   + ink * alpha).astype(np.uint8)


def make_sheet_from_bitmaps(layout: Sequence[Sequence[str]],
                            pool: Dict[str, List[np.ndarray]],
                            width: int = SHEET_W, height: int = SHEET_H,
                            rng: Optional[np.random.Generator] = None,
                            title: bool = True
                            ) -> Tuple[np.ndarray, List[Box], List[str]]:
    """Comme make_sheet, mais les symboles viennent d'images fournies."""
    if rng is None:
        rng = np.random.default_rng()
    layout = [list(r) for r in layout]
    rows = len(layout)
    cols = max(len(r) for r in layout)

    paper = np.full((height, width, 3), 247, dtype=np.uint8)
    paper = np.clip(paper.astype(np.float32)
                    + rng.normal(0, 3.0, (height, width, 1)),
                    0, 255).astype(np.uint8)
    margin_x = int(width * 0.09)
    top = int(height * (0.20 if title else 0.10))
    bottom = int(height * 0.94)
    gap_x = int(width * 0.022)
    gap_y = int(height * 0.018)
    cell_w = (width - 2 * margin_x - (cols - 1) * gap_x) // cols
    cell_h = (bottom - top - (rows - 1) * gap_y) // rows
    if title:
        cv2.putText(paper, "MAGIC PAPER", (margin_x, int(height * 0.11)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (60, 60, 70), 3, cv2.LINE_AA)

    boxes: List[Box] = []
    labels: List[str] = []
    ink = (int(rng.integers(25, 60)), int(rng.integers(25, 60)),
           int(rng.integers(30, 70)))
    thickness = int(rng.integers(3, 5))
    for r, row in enumerate(layout):
        for c, sym in enumerate(row):
            if not sym or sym not in pool or not pool[sym]:
                continue
            x = margin_x + c * (cell_w + gap_x)
            y = top + r * (cell_h + gap_y)
            draw_hand_rect(paper, x, y, cell_w, cell_h, rng, ink, thickness)
            bitmap = pool[sym][int(rng.integers(len(pool[sym])))]
            size = int(min(cell_w, cell_h) * rng.uniform(0.52, 0.66))
            cx = x + cell_w / 2 + rng.normal(0, cell_w * 0.03)
            cy = y + cell_h / 2 + rng.normal(0, cell_h * 0.03)
            draw_symbol_bitmap(paper, bitmap, cx, cy, size, ink)
            boxes.append(Box(x, y, cell_w, cell_h))
            labels.append(sym)
    return paper, boxes, labels


def make_scene_from_bitmaps(pool: Dict[str, List[np.ndarray]], seed: int = 0,
                            frame_w: int = 1280, frame_h: int = 720,
                            layout: Optional[Sequence[Sequence[str]]] = None,
                            **kw) -> Scene:
    rng = np.random.default_rng(seed)
    layout = layout or DEFAULT_LAYOUT
    sheet, boxes, labels = make_sheet_from_bitmaps(layout, pool, rng=rng)
    return compose_scene(sheet, boxes, labels, frame_w, frame_h, rng=rng,
                         layout=[list(r) for r in layout], **kw)
