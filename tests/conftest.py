"""Fixtures communes aux tests."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magicpaper.config import MODEL_PATH          # noqa: E402
from magicpaper.synth import make_scene           # noqa: E402

TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp")
os.makedirs(TMP, exist_ok=True)


@pytest.fixture(scope="session")
def tmp_out():
    return TMP


@pytest.fixture(scope="session")
def scene():
    """Une scene synthetique deterministe (meme image a chaque execution)."""
    return make_scene(seed=42)


@pytest.fixture(scope="session")
def model_available():
    return os.path.exists(MODEL_PATH)


needs_model = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH),
    reason="modele non entraine : lancez python -m magicpaper.train")


@pytest.fixture(scope="session")
def demo_video():
    """Video de synthese : la sequence 1 2 + 7 = tapee au doigt."""
    from magicpaper.synth import render_video
    sc = make_scene(seed=7)
    path = os.path.join(TMP, "demo_12plus7.avi")
    _, info = render_video(path, sc, ["1", "2", "+", "7", "="],
                           fps=20, dwell_s=0.8, lead_in_s=1.2, seed=7)
    return {"path": path, "scene": sc, **info}
