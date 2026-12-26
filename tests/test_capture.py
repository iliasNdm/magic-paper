"""Tests de la source video."""
import os

import pytest

from magicpaper.capture import VideoSource, parse_source


def test_parse_source():
    assert parse_source("0") == 0
    assert parse_source(2) == 2
    assert parse_source("video.mp4") == "video.mp4"


def test_fichier_absent():
    with pytest.raises(FileNotFoundError):
        VideoSource("n_existe_pas_du_tout.avi")


def test_lecture_dune_video(demo_video):
    with VideoSource(demo_video["path"]) as src:
        assert src.is_file
        assert src.frame_count == len(demo_video["frame"])
        images = list(src.frames())
    assert len(images) == len(demo_video["frame"])
    assert images[0][0].shape == (720, 1280, 3)


def test_horloge_video_croissante(demo_video):
    with VideoSource(demo_video["path"]) as src:
        temps = [t for _, t in src.frames()]
    assert temps == sorted(temps)
    # 20 images/s : la video doit durer a peu pres nb_images / 20
    duree = temps[-1] - temps[0]
    attendu = (len(temps) - 1) / 20.0
    assert abs(duree - attendu) < 0.2


def test_boucle(demo_video):
    src = VideoSource(demo_video["path"], loop=True)
    try:
        for _ in range(len(demo_video["frame"]) + 5):
            ok, frame = src.read()
            assert ok, "la lecture en boucle ne doit jamais s'arreter"
    finally:
        src.release()
