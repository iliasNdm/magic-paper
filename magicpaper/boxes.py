"""Detection des cases dessinees et extraction du symbole contenu.

Le seuil est calcule localement, sinon une ombre sur la feuille casse les
contours. La hierarchie des contours sert a reconnaitre une case : c'est un
contour qui en contient un autre, le symbole.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import (BOX_INSET, BOX_MAX_AREA_RATIO, BOX_MAX_ASPECT,
                     BOX_MIN_AREA_RATIO, BOX_MIN_ASPECT, IMG_SIZE, INNER_SIZE)


@dataclass
class Box:
    """Une case dessinee, en coordonnees de la feuille redressee."""
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> int:
        return self.w * self.h

    def contains(self, px: float, py: float, margin: float = 0.0) -> bool:
        return (self.x - margin <= px <= self.x + self.w + margin
                and self.y - margin <= py <= self.y + self.h + margin)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


def binarize(gray: np.ndarray, block: int = 35, c: int = 10) -> np.ndarray:
    """Encre -> 255, papier -> 0 (attention au sens)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    block = block if block % 2 == 1 else block + 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, c)


def _iou(a: Box, b: Box) -> float:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a.area + b.area - inter)


def find_boxes(warped: np.ndarray,
               min_area_ratio: float = BOX_MIN_AREA_RATIO,
               max_area_ratio: float = BOX_MAX_AREA_RATIO) -> List[Box]:
    """Attend la feuille deja redressee, pas l'image camera."""
    gray = warped if warped.ndim == 2 else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    sheet_area = float(h * w)
    binary = binarize(gray)
    # ferme les trous du trait, sinon le cadre n'est pas un contour continu
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Box] = []
    if hierarchy is None:
        return boxes
    hierarchy = hierarchy[0]

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area_ratio * sheet_area or area > max_area_ratio * sheet_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 12 or bh < 12:
            continue
        aspect = bw / float(bh)
        if not (BOX_MIN_ASPECT <= aspect <= BOX_MAX_ASPECT):
            continue
        rect_area = float(bw * bh)
        # une case est quasi rectangulaire : son contour remplit sa boite
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        extent = area / rect_area
        if len(approx) > 8:
            continue
        if extent < 0.55:
            continue
        # une case vide ne nous interesse pas : il lui faut un enfant
        has_child = hierarchy[i][2] != -1
        if not has_child:
            continue
        boxes.append(Box(x, y, bw, bh))

    # le trait a deux contours, interieur et exterieur : on n'en garde qu'un
    boxes.sort(key=lambda b: b.area, reverse=True)
    kept: List[Box] = []
    for b in boxes:
        if all(_iou(b, k) < 0.55 for k in kept):
            kept.append(b)

    kept = _drop_merged(kept)
    kept = _filter_by_median_size(kept)
    kept.sort(key=lambda b: (b.center[1], b.center[0]))
    return kept


def _covers(outer: Box, inner: Box, ratio: float = 0.85) -> bool:
    """`outer` contient-il l'essentiel de `inner` ?"""
    x1 = max(outer.x, inner.x)
    y1 = max(outer.y, inner.y)
    x2 = min(outer.x + outer.w, inner.x + inner.w)
    y2 = min(outer.y + outer.h, inner.y + inner.h)
    if x2 <= x1 or y2 <= y1:
        return False
    return (x2 - x1) * (y2 - y1) >= ratio * inner.area


def _drop_merged(boxes: List[Box]) -> List[Box]:
    """Deux touches dont les traits se touchent donnent un grand rectangle qui
    en contient deux petits : on jette le grand."""
    out: List[Box] = []
    for b in boxes:
        contained = [o for o in boxes
                     if o is not b and o.area < 0.7 * b.area and _covers(b, o)]
        if len(contained) >= 2:
            continue
        out.append(b)
    return out


def _filter_by_median_size(boxes: List[Box],
                           low: float = 0.40, high: float = 1.85) -> List[Box]:
    """Les touches ont des tailles comparables : on rejette ce qui s'eloigne
    trop de la mediane (trou d'un '0', poussiere, cases fusionnees)."""
    if len(boxes) < 5:
        return boxes
    areas = np.array([b.area for b in boxes], dtype=np.float64)
    med = float(np.median(areas))
    if med <= 0:
        return boxes
    keep = [b for b in boxes if low * med <= b.area <= high * med]
    return keep if len(keep) >= 4 else boxes


def sort_boxes_grid(boxes: List[Box], row_tol: float = 0.6) -> List[Box]:
    """Trie en lignes puis en colonnes, dans l'ordre de lecture."""
    if not boxes:
        return []
    median_h = float(np.median([b.h for b in boxes]))
    rows: List[List[Box]] = []
    for b in sorted(boxes, key=lambda b: b.center[1]):
        placed = False
        for row in rows:
            if abs(row[0].center[1] - b.center[1]) <= row_tol * median_h:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    out: List[Box] = []
    for row in rows:
        out.extend(sorted(row, key=lambda b: b.center[0]))
    return out


def extract_symbol(warped: np.ndarray, box: Box,
                   size: int = IMG_SIZE,
                   inner: int = INNER_SIZE,
                   inset: float = BOX_INSET) -> Optional[np.ndarray]:
    """Decoupe l'interieur d'une case et renvoie une image `size`x`size`.

    Les proportions sont conservees : un '1' reste fin, un '0' reste rond. Si
    on etirait le symbole pour remplir le carre, les classes se confondraient.
    """
    gray = warped if warped.ndim == 2 else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    dx = int(round(box.w * inset))
    dy = int(round(box.h * inset))
    x0 = max(0, box.x + dx)
    y0 = max(0, box.y + dy)
    x1 = min(W, box.x + box.w - dx)
    y1 = min(H, box.y + box.h - dy)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    crop = gray[y0:y1, x0:x1]
    binary = binarize(crop, block=max(11, (min(crop.shape[:2]) // 2) | 1), c=8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return normalize_symbol(binary, size=size, inner=inner)


def normalize_symbol(binary: np.ndarray, size: int = IMG_SIZE,
                     inner: int = INNER_SIZE) -> Optional[np.ndarray]:
    """Recadre l'encre, redimensionne sans deformer, puis centre."""
    ys, xs = np.nonzero(binary)
    if len(xs) < 8:
        return None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    glyph = binary[y0:y1, x0:x1]
    gh, gw = glyph.shape[:2]
    scale = float(inner) / max(gh, gw)
    nw = max(1, int(round(gw * scale)))
    nh = max(1, int(round(gh * scale)))
    glyph = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = glyph

    # centre de masse et non centre de la boite : c'est ce que fait MNIST
    m = cv2.moments(canvas, binaryImage=False)
    if m["m00"] > 1e-3:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        shift_x = int(round(size / 2.0 - cx))
        shift_y = int(round(size / 2.0 - cy))
        shift_x = int(np.clip(shift_x, -(size // 4), size // 4))
        shift_y = int(np.clip(shift_y, -(size // 4), size // 4))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (size, size),
                                flags=cv2.INTER_NEAREST, borderValue=0)
    return canvas
