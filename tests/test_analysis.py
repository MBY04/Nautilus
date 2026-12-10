"""Analysis engine tests.

Tests that need a real face use local sample images (never committed). Point
NAUTILUS_TEST_FACES at a folder containing at least two photos of the same person
to run them; otherwise they are skipped.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nautilus import analysis, auth, config, storage

_SAMPLES_DIR = Path(os.environ.get("NAUTILUS_TEST_FACES") or config.ROOT / "tests" / "samples")
_SAMPLES = sorted(p for p in _SAMPLES_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
    if _SAMPLES_DIR.is_dir() else []
needs_faces = pytest.mark.skipif(len(_SAMPLES) < 2, reason="no local face samples")


def _blank(size=(640, 480), color=(90, 90, 90)):
    return Image.new("RGB", size, color)


def test_blank_image_has_no_faces():
    assert analysis.detect_faces(analysis.to_bgr(_blank())) == []
    assert analysis.count_faces(_blank()) == 0
    assert analysis.analyze_image(_blank()) == []


def test_verify_without_faces_raises_friendly_error():
    with pytest.raises(analysis.NoFaceError, match="first"):
        analysis.verify_faces(_blank(), _blank())


def test_crop_is_clamped_to_image():
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = analysis.crop_face(bgr, analysis.Detection((80, 80, 20, 20), 0.9))
    assert crop.size > 0 and crop.shape[0] <= 100 and crop.shape[1] <= 100
    crop = analysis.crop_face(bgr, analysis.Detection((0, 0, 30, 30), 0.9, angle=20.0))
    assert crop.size > 0


def test_identify_uses_threshold_and_picks_closest():
    e1, e2 = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[1]
    gallery = analysis.Gallery(person_ids=[1, 2], names=["Ann", "Bob"], matrix=np.vstack([e1, e2]))
    probe = np.array([0.9, 0.1, 0, 0], dtype=np.float32)
    probe /= np.linalg.norm(probe)
    assert analysis.identify(probe, gallery, threshold=0.5)["name"] == "Ann"
    assert analysis.identify(np.eye(4, dtype=np.float32)[3], gallery, threshold=0.5) is None
    assert analysis.identify(probe, analysis.Gallery()) is None
    assert analysis.identify(probe, None) is None


def test_annotate_returns_same_size_image():
    image = _blank()
    out = analysis.annotate(image, [{"box": [10, 10, 100, 100], "emotion": "happy", "name": None},
                                    {"box": [300, 0, 100, 100], "name": "Zoë"}])
    assert out.size == image.size and out is not image


def test_gallery_skips_images_without_a_face():
    user = auth.register("alice", "password-1")
    pid = storage.get_or_create_person(user["id"], "Nobody")
    storage.add_face_image(user["id"], pid, _blank())
    gallery = analysis.build_gallery(user["id"])
    assert len(gallery) == 0 and gallery.skipped == 1 and gallery.matrix is None


@needs_faces
def test_real_face_analysis_and_recognition():
    first, second = (storage.load_image(p) for p in _SAMPLES[:2])
    user = auth.register("alice", "password-1")

    faces = analysis.analyze_image(first, user["id"])
    assert len(faces) >= 1
    face = faces[0]
    assert face["emotion"] in face["emotions"] and 0 < face["age"] < 100
    assert face["gender"] in ("Man", "Woman") and face["name"] is None
    x, y, w, h = face["box"]
    assert x >= 0 and y >= 0 and x + w <= first.width and y + h <= first.height

    # Register the person from the first photo, then recognise them in the second.
    pid = storage.get_or_create_person(user["id"], "Sample Person")
    storage.add_face_image(user["id"], pid, first)
    assert len(analysis.build_gallery(user["id"])) == 1
    assert analysis.analyze_image(second, user["id"])[0]["name"] == "Sample Person"

    result = analysis.verify_faces(first, second)
    assert result["verified"] and 0 <= result["similarity"] <= 1
    assert analysis.verify_faces(first, first)["similarity"] > 0.99
