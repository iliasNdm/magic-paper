"""Suivi du bout de l'index avec MediaPipe Tasks (HandLandmarker).

MediaPipe rend 21 points par main. Le point 8 est l'extremite de l'index
(INDEX_FINGER_TIP). On le transporte ensuite dans le repere de la feuille
redressee par la meme homographie que l'image : un point image p devient
p' = H p (en coordonnees homogenes).

Le modele `hand_landmarker.task` est telecharge au premier lancement.
Si MediaPipe ou le modele est indisponible, l'application bascule
automatiquement en mode souris : rien ne plante.
"""
from __future__ import annotations

import os
import shutil
import time
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .config import ASSETS_DIR, HAND_TASK_PATH

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

INDEX_FINGER_TIP = 8
WRIST = 0


@dataclass
class HandResult:
    """Resultat pour une image."""
    found: bool
    tip_px: Optional[Tuple[float, float]] = None     # pixels image camera
    landmarks_px: Optional[np.ndarray] = None        # (21, 2) pixels
    handedness: str = ""
    score: float = 0.0


def download_model(path: str = HAND_TASK_PATH, timeout: int = 120) -> bool:
    """Telecharge hand_landmarker.task si absent."""
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        req = urllib.request.Request(
            MODEL_URL, headers={"User-Agent": "magic-paper-student/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, \
                open(path + ".part", "wb") as fh:
            shutil.copyfileobj(resp, fh)
        os.replace(path + ".part", path)
        return True
    except Exception as exc:
        print(f"[hands] modele indisponible : {exc}")
        try:
            os.remove(path + ".part")
        except OSError:
            pass
        return False


class HandTracker:
    """Enveloppe MediaPipe. `available` dit si le suivi fonctionne vraiment."""

    def __init__(self, model_path: str = HAND_TASK_PATH,
                 num_hands: int = 1, min_confidence: float = 0.4,
                 download: bool = True, running_mode: str = "video"):
        self.available = False
        self.reason = ""
        self.landmarker = None
        self._mp = None
        self._mode = running_mode
        self._t0 = time.time()
        self._last_ts = -1

        if download and not download_model(model_path):
            self.reason = "modele hand_landmarker.task introuvable"
            return
        if not os.path.exists(model_path):
            self.reason = "modele hand_landmarker.task introuvable"
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            self._mp = mp
            self._vision = vision
            base = mp_python.BaseOptions(model_asset_path=model_path)
            mode = (vision.RunningMode.VIDEO if running_mode == "video"
                    else vision.RunningMode.IMAGE)
            options = vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=mode,
                num_hands=num_hands,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence)
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self.available = True
        except Exception as exc:
            self.reason = f"MediaPipe indisponible : {exc}"
            self.available = False

    # --------------------------------------------------------------- usage
    def detect(self, frame_bgr: np.ndarray,
               timestamp_ms: Optional[int] = None) -> HandResult:
        """Cherche une main dans l'image BGR."""
        if not self.available or frame_bgr is None:
            return HandResult(found=False)
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                  data=rgb)
        try:
            if self._mode == "video":
                if timestamp_ms is None:
                    timestamp_ms = int((time.time() - self._t0) * 1000)
                if timestamp_ms <= self._last_ts:
                    timestamp_ms = self._last_ts + 1
                self._last_ts = timestamp_ms
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            else:
                result = self.landmarker.detect(mp_image)
        except Exception:
            return HandResult(found=False)

        if not result.hand_landmarks:
            return HandResult(found=False)

        h, w = frame_bgr.shape[:2]
        lms = result.hand_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
        label, score = "", 0.0
        if getattr(result, "handedness", None):
            cat = result.handedness[0][0]
            label, score = cat.category_name, float(cat.score)
        tip = (float(pts[INDEX_FINGER_TIP][0]), float(pts[INDEX_FINGER_TIP][1]))
        return HandResult(found=True, tip_px=tip, landmarks_px=pts,
                          handedness=label, score=score)

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
            self.available = False


class Smoother:
    """Lissage exponentiel du point suivi : enleve le tremblement du doigt.

    p_lisse(t) = a * p(t) + (1-a) * p_lisse(t-1)
    `a` proche de 1 : reactif mais nerveux ; proche de 0 : doux mais en retard.
    """

    def __init__(self, alpha: float = 0.45, reset_distance: float = 180.0):
        self.alpha = float(alpha)
        self.reset_distance = reset_distance
        self.value: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.value = None

    def update(self, point: Optional[Tuple[float, float]]
               ) -> Optional[Tuple[float, float]]:
        if point is None:
            self.value = None
            return None
        if self.value is None:
            self.value = (float(point[0]), float(point[1]))
            return self.value
        dx = point[0] - self.value[0]
        dy = point[1] - self.value[1]
        if (dx * dx + dy * dy) ** 0.5 > self.reset_distance:
            self.value = (float(point[0]), float(point[1]))   # saut : on suit
            return self.value
        a = self.alpha
        self.value = (a * point[0] + (1 - a) * self.value[0],
                      a * point[1] + (1 - a) * self.value[1])
        return self.value
