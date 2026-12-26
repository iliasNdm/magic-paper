"""Construction du jeu de donnees des 16 classes.

Sources, par ordre de preference :
  1. MNIST (torchvision) pour les chiffres 0-9 ;
  2. HASYv2 (Zenodo 259444) pour + - x (\\times) / (\\div) = et C ;
  3. traces synthetiques (magicpaper.strokes) pour toute classe absente ou
     trop petite -- et en complement systematique, car la camera voit des
     symboles au feutre, pas des glyphes de jeu de donnees.

Toutes les images passent par la MEME normalisation que le pipeline camera
(magicpaper.boxes.normalize_symbol) : meme cadrage, meme centrage sur le
centre de masse, meme taille 28x28. C'est la cle pour que l'entrainement et
l'inference voient la meme chose.
"""
from __future__ import annotations

import csv
import os
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .boxes import normalize_symbol
from .config import CLASS_TO_IDX, CLASSES, DATA_DIR, IMG_SIZE
from .strokes import render_glyph

HASY_URL = "https://zenodo.org/record/259444/files/HASYv2.tar.bz2"
HASY_DIR = os.path.join(DATA_DIR, "hasy")

# latex HASYv2 -> notre classe
HASY_LATEX_MAP: Dict[str, str] = {
    "+": "+", "\\plus": "+",
    "-": "-", "\\mid": None,            # '\mid' est une barre verticale : non
    "\\times": "x", "\\x": "x",
    "\\div": "/", "\\divide": "/",
    "=": "=",
    "C": "C", "\\mathbb{C}": None, "c": "C",
}
SYMBOL_CLASSES = ["+", "-", "x", "/", "=", "C"]
DIGIT_CLASSES = [str(d) for d in range(10)]


# ------------------------------------------------------------------ utils
def _to_ink_white(img: np.ndarray) -> np.ndarray:
    """Renvoie une image ou l'encre est claire sur fond sombre."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    # si le fond est clair (moyenne elevee), on inverse
    border = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
    if border.mean() > 127:
        img = 255 - img
    return img


def to_binary(img: np.ndarray) -> np.ndarray:
    """Binarise (Otsu) une image dont l'encre est deja claire."""
    _, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b


def canonical(img: np.ndarray) -> Optional[np.ndarray]:
    """Pipeline commun : encre blanche -> binaire -> normalisation 28x28."""
    img = _to_ink_white(img)
    b = to_binary(img)
    return normalize_symbol(b, size=IMG_SIZE)


# ------------------------------------------------------------------ MNIST
def load_mnist(train: bool = True, limit_per_class: int = 1200
               ) -> Tuple[List[np.ndarray], List[int]]:
    """Charge MNIST via torchvision (telechargement automatique)."""
    from torchvision import datasets as tvd
    ds = tvd.MNIST(root=os.path.join(DATA_DIR, "torchvision"),
                   train=train, download=True)
    images: List[np.ndarray] = []
    labels: List[int] = []
    counts = {d: 0 for d in range(10)}
    data = ds.data.numpy()
    targets = ds.targets.numpy()
    order = np.random.default_rng(0 if train else 1).permutation(len(targets))
    for i in order:
        d = int(targets[i])
        if counts[d] >= limit_per_class:
            continue
        img = canonical(data[i])
        if img is None:
            continue
        images.append(img)
        labels.append(CLASS_TO_IDX[str(d)])
        counts[d] += 1
        if all(c >= limit_per_class for c in counts.values()):
            break
    return images, labels


# ----------------------------------------------------------------- HASYv2
def download_hasy(timeout: int = 180) -> bool:
    """Telecharge et decompresse HASYv2. Renvoie False si indisponible."""
    labels_csv = os.path.join(HASY_DIR, "hasy-data-labels.csv")
    if os.path.exists(labels_csv):
        return True
    os.makedirs(HASY_DIR, exist_ok=True)
    archive = os.path.join(HASY_DIR, "HASYv2.tar.bz2")
    try:
        if not os.path.exists(archive):
            req = urllib.request.Request(
                HASY_URL, headers={"User-Agent": "magic-paper-student/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, \
                    open(archive + ".part", "wb") as fh:
                shutil.copyfileobj(resp, fh)
            os.replace(archive + ".part", archive)
        with tarfile.open(archive, "r:bz2") as tar:
            members = [m for m in tar.getmembers()
                       if not (m.name.startswith("/") or ".." in m.name)]
            tar.extractall(HASY_DIR, members=members)
    except Exception as exc:                      # reseau coupe, 404, etc.
        print(f"[hasy] telechargement impossible : {exc}")
        return False
    return os.path.exists(labels_csv)


def load_hasy(limit_per_class: int = 1200
              ) -> Tuple[List[np.ndarray], List[int], Dict[str, int]]:
    """Charge les symboles utiles de HASYv2. Tolere l'absence du jeu."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    counts = {c: 0 for c in SYMBOL_CLASSES}
    labels_csv = os.path.join(HASY_DIR, "hasy-data-labels.csv")
    if not os.path.exists(labels_csv):
        return images, labels, counts
    with open(labels_csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    rng = np.random.default_rng(2)
    rng.shuffle(rows)
    for row in rows:
        latex = (row.get("latex") or "").strip()
        cls = HASY_LATEX_MAP.get(latex)
        if cls is None or cls not in counts:
            continue
        if counts[cls] >= limit_per_class:
            continue
        rel = (row.get("path") or "").lstrip("./").replace("\\", "/")
        path = os.path.join(HASY_DIR, rel)
        if not os.path.exists(path):
            continue
        raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        img = canonical(raw)
        if img is None:
            continue
        images.append(img)
        labels.append(CLASS_TO_IDX[cls])
        counts[cls] += 1
    return images, labels, counts


# -------------------------------------------------------------- synthetic
def make_synthetic(symbol: str, n: int, seed: int = 0) -> List[np.ndarray]:
    """n variantes synthetiques d'un symbole, deja normalisees."""
    rng = np.random.default_rng(seed)
    out: List[np.ndarray] = []
    tries = 0
    while len(out) < n and tries < n * 4:
        tries += 1
        big = render_glyph(symbol, size=56, rng=rng,
                           jitter=float(rng.uniform(0.012, 0.038)),
                           thickness=float(rng.uniform(0.05, 0.12)),
                           rotate_deg=float(rng.normal(0, 7)),
                           slant=float(rng.normal(0, 0.12)))
        img = canonical(big)
        if img is not None:
            out.append(img)
    return out


# ----------------------------------------------------------- augmentation
def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simule feutre, eclairage, flou, inclinaison, bruit de seuillage.

    On termine TOUJOURS par normalize_symbol pour coller au pipeline camera.
    """
    size = img.shape[0]
    work = img.copy()

    # 1. epaisseur du trait (feutre fin / gros marqueur)
    k = int(rng.integers(0, 3))
    if k == 1:
        work = cv2.dilate(work, np.ones((2, 2), np.uint8))
    elif k == 2:
        work = cv2.erode(work, np.ones((2, 2), np.uint8))

    # 2. transformation affine : rotation, echelle, cisaillement, translation
    angle = float(rng.normal(0, 8))
    scale = float(rng.uniform(0.82, 1.12))
    shear = float(rng.normal(0, 0.12))
    tx = float(rng.normal(0, 1.2))
    ty = float(rng.normal(0, 1.2))
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    S = np.array([[1, shear, -shear * size / 2], [0, 1, 0]], dtype=np.float32)
    M = np.vstack([M, [0, 0, 1]]) @ np.vstack([S, [0, 0, 1]])
    M = M[:2]
    M[0, 2] += tx
    M[1, 2] += ty
    work = cv2.warpAffine(work, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderValue=0)

    # 3. flou de mise au point / mouvement
    if rng.random() < 0.45:
        sigma = float(rng.uniform(0.4, 1.3))
        work = cv2.GaussianBlur(work, (3, 3), sigma)

    # 4. eclairage non uniforme + contraste
    if rng.random() < 0.5:
        gx, gy = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
        ramp = 1.0 + float(rng.uniform(-0.35, 0.35)) * gx \
                   + float(rng.uniform(-0.35, 0.35)) * gy
        work = np.clip(work.astype(np.float32) * ramp, 0, 255).astype(np.uint8)

    # 5. bruit (capteur + poussiere du papier)
    if rng.random() < 0.6:
        noise = rng.normal(0, float(rng.uniform(4, 22)), work.shape)
        work = np.clip(work.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 6. petits trous / coupures dans le trait
    if rng.random() < 0.25:
        mask = (rng.random(work.shape) < 0.04).astype(np.uint8) * 255
        work = cv2.subtract(work, mask)

    work = to_binary(work)
    out = normalize_symbol(work, size=size)
    return out if out is not None else img


# -------------------------------------------------------------- assemblage
@dataclass
class DatasetBundle:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    sources: Dict[str, Dict[str, int]]


def build_dataset(per_class: int = 1400,
                  val_ratio: float = 0.15,
                  use_hasy: bool = True,
                  use_mnist: bool = True,
                  synthetic_floor: float = 0.35,
                  extra_dir: Optional[str] = None,
                  seed: int = 0,
                  verbose: bool = True) -> DatasetBundle:
    """Assemble le jeu complet, equilibre a `per_class` images par classe."""
    rng = np.random.default_rng(seed)
    pools: Dict[str, List[np.ndarray]] = {c: [] for c in CLASSES}
    sources: Dict[str, Dict[str, int]] = {c: {} for c in CLASSES}

    def add(cls: str, imgs: List[np.ndarray], tag: str) -> None:
        if not imgs:
            return
        pools[cls].extend(imgs)
        sources[cls][tag] = sources[cls].get(tag, 0) + len(imgs)

    # --- chiffres : MNIST
    if use_mnist:
        try:
            imgs, labs = load_mnist(train=True, limit_per_class=per_class)
            for img, lab in zip(imgs, labs):
                add(CLASSES[lab], [img], "mnist")
        except Exception as exc:
            if verbose:
                print(f"[mnist] indisponible : {exc}")

    # --- symboles : HASYv2
    if use_hasy:
        if download_hasy():
            imgs, labs, counts = load_hasy(limit_per_class=per_class)
            for img, lab in zip(imgs, labs):
                add(CLASSES[lab], [img], "hasy")
            if verbose:
                print(f"[hasy] charge : {counts}")
        elif verbose:
            print("[hasy] absent -> on compense en synthetique")

    # --- donnees personnelles (ecriture de l'utilisateur), prioritaires
    if extra_dir and os.path.isdir(extra_dir):
        for cls in CLASSES:
            folder = os.path.join(extra_dir, _safe_name(cls))
            if not os.path.isdir(folder):
                continue
            got = []
            for fn in sorted(os.listdir(folder)):
                if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                raw = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
                if raw is None:
                    continue
                img = canonical(raw)
                if img is not None:
                    got.append(img)
            add(cls, got, "perso")

    # --- synthetique : comble les manques + plancher systematique
    for i, cls in enumerate(CLASSES):
        have = len(pools[cls])
        need = max(int(per_class * synthetic_floor), per_class - have)
        need = min(need, per_class)
        if need > 0:
            add(cls, make_synthetic(cls, need, seed=1000 + i), "synth")

    # --- equilibrage + augmentation jusqu'a per_class
    train_x: List[np.ndarray] = []
    train_y: List[int] = []
    val_x: List[np.ndarray] = []
    val_y: List[int] = []

    for idx, cls in enumerate(CLASSES):
        pool = pools[cls]
        if not pool:
            raise RuntimeError(f"aucune donnee pour la classe {cls!r}")
        rng.shuffle(pool)
        n_val = max(20, int(len(pool) * val_ratio))
        n_val = min(n_val, len(pool) // 3 if len(pool) >= 3 else 1)
        val_pool = pool[:n_val]
        train_pool = pool[n_val:] or pool

        # validation : donnees brutes (pas d'augmentation) -> mesure honnete
        for img in val_pool:
            val_x.append(img)
            val_y.append(idx)

        target = per_class
        for j in range(target):
            base = train_pool[j % len(train_pool)]
            img = augment(base, rng) if j >= len(train_pool) or rng.random() < 0.85 \
                else base
            train_x.append(img)
            train_y.append(idx)

    tx = np.stack(train_x).astype(np.uint8)
    ty = np.array(train_y, dtype=np.int64)
    vx = np.stack(val_x).astype(np.uint8)
    vy = np.array(val_y, dtype=np.int64)

    perm = rng.permutation(len(ty))
    tx, ty = tx[perm], ty[perm]
    if verbose:
        print(f"[dataset] train={len(ty)} val={len(vy)}")
        for cls in CLASSES:
            print(f"   {cls!r:5s} sources={sources[cls]}")
    return DatasetBundle(tx, ty, vx, vy, sources)


def _safe_name(cls: str) -> str:
    """Nom de dossier utilisable sous Windows pour une classe."""
    return {"+": "plus", "-": "minus", "x": "times", "/": "div",
            "=": "equals", "C": "clear"}.get(cls, cls)


SAFE_NAMES = {c: _safe_name(c) for c in CLASSES}


def save_npz(bundle: DatasetBundle, path: str) -> None:
    np.savez_compressed(path, train_x=bundle.train_x, train_y=bundle.train_y,
                        val_x=bundle.val_x, val_y=bundle.val_y)


def load_npz(path: str) -> DatasetBundle:
    z = np.load(path)
    return DatasetBundle(z["train_x"], z["train_y"], z["val_x"], z["val_y"], {})
