"""Execution du pipeline complet sans fenetre (tests, mesures, CI)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .capture import VideoSource
from .classify import Classifier
from .config import MODEL_PATH
from .engine import MagicPaperEngine
from .pointer import PointerSource, PointerState, ScriptedPointer
from .press import PressEvent
from .sound import SoundPlayer


@dataclass
class RunReport:
    frames: int = 0
    locked_at_frame: int = -1
    presses: List[PressEvent] = field(default_factory=list)
    expression: str = ""
    result: str = ""
    error: str = ""
    keys: List[str] = field(default_factory=list)
    lock_progress: float = 0.0
    messages: List[str] = field(default_factory=list)

    @property
    def pressed_symbols(self) -> List[str]:
        return [p.symbol for p in self.presses]

    @property
    def locked(self) -> bool:
        return self.locked_at_frame >= 0


def run_video(video_path: str,
              pointer_points: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
              model_path: str = MODEL_PATH,
              engine: Optional[MagicPaperEngine] = None,
              pointer: Optional[PointerSource] = None,
              max_frames: int = 2000,
              dwell_seconds: float = 0.5,
              sound: bool = False) -> Tuple[RunReport, MagicPaperEngine]:
    """Rejoue une video et renvoie ce que l'application aurait fait.

    `pointer_points` : position du bout du doigt dans l'image, par numero
    d'image (None = pas de doigt visible). C'est ce que fournirait MediaPipe
    sur une vraie video ; sur une video de synthese on l'injecte directement.
    """
    if engine is None:
        engine = MagicPaperEngine(classifier=Classifier(model_path),
                                  sound=SoundPlayer(enabled=sound),
                                  dwell_seconds=dwell_seconds)
    if pointer is None:
        pointer = ScriptedPointer(pointer_points or [])

    report = RunReport()
    source = VideoSource(video_path, realtime=False)
    try:
        for i, (frame, now) in enumerate(source.frames()):
            if i >= max_frames:
                break
            pstate = pointer.update(frame, now)
            state = engine.process(frame, now, pstate)
            report.frames += 1
            if state.locked and report.locked_at_frame < 0:
                report.locked_at_frame = i
            if state.event is not None:
                report.presses.append(state.event)
            if state.message and state.message not in report.messages:
                report.messages.append(state.message)
            report.lock_progress = state.lock_progress
    finally:
        source.release()

    report.expression = engine.expression.text
    report.result = engine.expression.result_text
    report.error = engine.expression.error
    report.keys = engine.tracker.symbols()
    return report, engine


def run_frames(frames: Sequence[np.ndarray],
               timestamps: Sequence[float],
               pointer_points: Sequence[Optional[Tuple[float, float]]],
               engine: Optional[MagicPaperEngine] = None,
               model_path: str = MODEL_PATH,
               dwell_seconds: float = 0.5) -> Tuple[RunReport, MagicPaperEngine]:
    """Meme chose a partir d'images deja en memoire."""
    if engine is None:
        engine = MagicPaperEngine(classifier=Classifier(model_path),
                                  sound=SoundPlayer(enabled=False),
                                  dwell_seconds=dwell_seconds)
    pointer = ScriptedPointer(pointer_points)
    report = RunReport()
    for i, (frame, now) in enumerate(zip(frames, timestamps)):
        pstate = pointer.update(frame, now)
        state = engine.process(frame, now, pstate)
        report.frames += 1
        if state.locked and report.locked_at_frame < 0:
            report.locked_at_frame = i
        if state.event is not None:
            report.presses.append(state.event)
    report.expression = engine.expression.text
    report.result = engine.expression.result_text
    report.error = engine.expression.error
    report.keys = engine.tracker.symbols()
    return report, engine
