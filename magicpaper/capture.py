"""Source d'images : camera (indice) ou fichier video."""
from __future__ import annotations

import os
import time
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


class VideoSource:
    """Enveloppe autour de cv2.VideoCapture, camera ou fichier."""

    def __init__(self, source: str | int = 0, width: int = 1280,
                 height: int = 720, loop: bool = False,
                 realtime: bool = True):
        self.spec = source
        self.is_file = isinstance(source, str) and not str(source).isdigit()
        self.loop = loop and self.is_file
        self.realtime = realtime and not self.is_file
        self.frame_index = 0

        if self.is_file:
            if not os.path.exists(str(source)):
                raise FileNotFoundError(f"video introuvable : {source}")
            self.cap = cv2.VideoCapture(str(source))
        else:
            index = int(source)
            # CAP_DSHOW demarre nettement plus vite sous Windows
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"impossible d'ouvrir la source : {source!r}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        if self.fps <= 1 or self.fps > 240:
            self.fps = 30.0

    @property
    def frame_count(self) -> int:
        if not self.is_file:
            return -1
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if ok:
            self.frame_index += 1
        return ok, frame

    def timestamp(self) -> float:
        """Horloge logique : temps reel pour une camera, temps video sinon.

        Indispensable pour que le maintien de 0,5 s soit mesure correctement
        quand on rejoue un fichier plus vite que le temps reel.
        """
        if self.is_file:
            ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms and ms > 0:
                return ms / 1000.0
            return self.frame_index / self.fps
        return time.time()

    def frames(self) -> Iterator[Tuple[np.ndarray, float]]:
        while True:
            ok, frame = self.read()
            if not ok:
                break
            yield frame, self.timestamp()

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def parse_source(text: str | int) -> str | int:
    """'0' -> 0 (camera), 'video.mp4' -> chemin."""
    if isinstance(text, int):
        return text
    return int(text) if str(text).isdigit() else str(text)
