"""Face analysis engine.

Detection uses MediaPipe BlazeFace (bundled in models/); attributes and identity embeddings use
DeepFace models run directly on the detected crops. The same crop routine feeds still images,
the registered-people gallery and the live camera, so embeddings are comparable everywhere.
"""
import atexit
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from nautilus import config, storage

log = logging.getLogger("nautilus.analysis")

EMBED_MODEL = "VGG-Face"
MIN_DETECTION_CONFIDENCE = 0.6
CROP_MARGIN = 0.15
DEFAULT_ACTIONS = ("emotion", "age", "gender")
ALL_ACTIONS = ("emotion", "age", "gender", "race")
ACCENT_BGR = (166, 184, 20)  # teal, matches the UI accent

_deepface_lock = threading.Lock()   # DeepFace/TensorFlow calls are serialised
_detector_lock = threading.Lock()   # MediaPipe detectors are not thread-safe
_detectors: dict[str, object] = {}
_embedding_cache: dict[tuple[str, float], np.ndarray | None] = {}


class NoFaceError(Exception):
    """Raised when an operation needs a face and the image has none."""


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x, y, w, h clamped to the image
    score: float
    angle: float = 0.0              # in-plane roll of the eye line, degrees


@dataclass
class Gallery:
    """Embeddings of a user's registered people."""
    person_ids: list[int] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    matrix: np.ndarray | None = None
    skipped: int = 0  # registered images in which no face was found

    def __len__(self) -> int:
        return len(self.person_ids)


# --- Conversions -------------------------------------------------------------

def to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


# --- Detection ---------------------------------------------------------------

def detection_from_mediapipe(mp_detection, width: int, height: int) -> Detection | None:
    """Convert a MediaPipe detection to a clamped Detection (None if it lies outside the image)."""
    b = mp_detection.bounding_box
    x0, y0 = max(int(b.origin_x), 0), max(int(b.origin_y), 0)
    x1, y1 = min(int(b.origin_x + b.width), width), min(int(b.origin_y + b.height), height)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    angle = 0.0
    keypoints = mp_detection.keypoints or []
    if len(keypoints) >= 2:  # first two keypoints are the eyes
        a, c = keypoints[0], keypoints[1]
        angle = math.degrees(math.atan2((c.y - a.y) * height, (c.x - a.x) * width))
    score = mp_detection.categories[0].score if mp_detection.categories else 0.0
    return Detection((x0, y0, x1 - x0, y1 - y0), float(score), angle)


def _detector(model_path: Path):
    import mediapipe as mp

    key = str(model_path)
    if key not in _detectors:
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=key),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        )
        _detectors[key] = mp.tasks.vision.FaceDetector.create_from_options(options)
    return _detectors[key]


@atexit.register
def _close_detectors() -> None:
    for detector in _detectors.values():
        try:
            detector.close()
        except Exception:
            pass
    _detectors.clear()


def detect_faces(bgr: np.ndarray) -> list[Detection]:
    """Find faces, left to right. Tries the close-range model first, then the full-range one."""
    import mediapipe as mp

    height, width = bgr.shape[:2]
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with _detector_lock:
        for model in (config.BLAZEFACE_SHORT, config.BLAZEFACE_FULL):
            result = _detector(model).detect(frame)
            faces = [detection_from_mediapipe(d, width, height) for d in result.detections]
            faces = [f for f in faces if f]
            if faces:
                return sorted(faces, key=lambda f: f.box[0])
    return []


def crop_face(bgr: np.ndarray, det: Detection, margin: float = CROP_MARGIN) -> np.ndarray:
    """Square crop around the face, rotated upright, with a small margin."""
    height, width = bgr.shape[:2]
    x, y, w, h = det.box
    cx, cy = x + w / 2, y + h / 2
    if abs(det.angle) > 3:
        rotation = cv2.getRotationMatrix2D((cx, cy), det.angle, 1.0)
        bgr = cv2.warpAffine(bgr, rotation, (width, height))
    half = max(w, h) * (1 + 2 * margin) / 2
    x0, y0 = max(int(round(cx - half)), 0), max(int(round(cy - half)), 0)
    x1, y1 = min(int(round(cx + half)), width), min(int(round(cy + half)), height)
    return bgr[y0:y1, x0:x1]


# --- DeepFace models ---------------------------------------------------------

def _deepface():
    from deepface import DeepFace  # heavy import, deferred until first use

    return DeepFace


def match_threshold() -> float:
    try:
        from deepface.modules import verification

        return float(verification.find_threshold(EMBED_MODEL, "cosine"))
    except Exception:
        return 0.68


def analyze_crop(crop: np.ndarray, actions=DEFAULT_ACTIONS) -> dict:
    """Run the requested attribute models on a face crop. Returns plain JSON-friendly values."""
    actions = [a for a in ALL_ACTIONS if a in actions]
    if not actions or crop.size == 0:
        return {}
    with _deepface_lock:
        raw = _deepface().analyze(
            img_path=crop, actions=actions, detector_backend="skip", enforce_detection=False, silent=True
        )
    raw = raw[0] if isinstance(raw, list) else raw
    out: dict = {}
    if "emotion" in actions:
        out["emotion"] = raw["dominant_emotion"]
        out["emotions"] = {k: round(float(v), 1) for k, v in raw["emotion"].items()}
    if "age" in actions:
        out["age"] = int(round(float(raw["age"])))
    if "gender" in actions:
        out["gender"] = raw["dominant_gender"]
        out["gender_confidence"] = round(float(raw["gender"][raw["dominant_gender"]]), 1)
    if "race" in actions:
        out["race"] = raw["dominant_race"]
    return out


def embed_crop(crop: np.ndarray) -> np.ndarray:
    """L2-normalised identity embedding of a face crop."""
    with _deepface_lock:
        raw = _deepface().represent(
            img_path=crop, model_name=EMBED_MODEL, detector_backend="skip", enforce_detection=False
        )
    vector = np.asarray(raw[0]["embedding"], dtype=np.float32)
    return vector / (np.linalg.norm(vector) + 1e-9)


def warmup(actions=DEFAULT_ACTIONS, embed: bool = False) -> None:
    """Load model weights ahead of time so the first real analysis is fast."""
    dummy = np.full((224, 224, 3), 127, dtype=np.uint8)
    analyze_crop(dummy, actions)
    if embed:
        embed_crop(dummy)


# --- Recognition -------------------------------------------------------------

def _image_embedding(path: Path) -> np.ndarray | None:
    """Embedding of the largest face in a registered image, cached by path and mtime."""
    key = (str(path), path.stat().st_mtime)
    if key not in _embedding_cache:
        try:
            bgr = to_bgr(storage.load_image(path))
            faces = detect_faces(bgr)
            if faces:
                largest = max(faces, key=lambda f: f.box[2] * f.box[3])
                _embedding_cache[key] = embed_crop(crop_face(bgr, largest))
            else:
                _embedding_cache[key] = None
        except Exception:
            log.exception("Could not embed %s", path)
            _embedding_cache[key] = None
    return _embedding_cache[key]


def build_gallery(user_id: int) -> Gallery:
    gallery, vectors = Gallery(), []
    for person in storage.list_people(user_id):
        for path in person["images"]:
            vector = _image_embedding(path)
            if vector is None:
                gallery.skipped += 1
                continue
            gallery.person_ids.append(person["id"])
            gallery.names.append(person["name"])
            vectors.append(vector)
    if vectors:
        gallery.matrix = np.vstack(vectors)
    return gallery


def identify(embedding: np.ndarray, gallery: Gallery | None, threshold: float | None = None) -> dict | None:
    """Best matching registered person, or None if nobody is close enough."""
    if gallery is None or gallery.matrix is None:
        return None
    distances = 1.0 - gallery.matrix @ embedding
    best = int(np.argmin(distances))
    limit = match_threshold() if threshold is None else threshold
    if distances[best] > limit:
        return None
    return {
        "person_id": gallery.person_ids[best],
        "name": gallery.names[best],
        "similarity": round(float(1.0 - distances[best]), 3),
    }


# --- High-level operations ---------------------------------------------------

def count_faces(image: Image.Image) -> int:
    return len(detect_faces(to_bgr(image)))


def analyze_image(image: Image.Image, user_id: int | None = None, actions=DEFAULT_ACTIONS) -> list[dict]:
    """Detect every face in a still image, estimate attributes and identify registered people.

    Returns one record per face (empty list if the image has no face).
    """
    bgr = to_bgr(image)
    detections = detect_faces(bgr)
    if not detections:
        return []
    gallery = build_gallery(user_id) if user_id is not None else None
    faces = []
    for det in detections:
        crop = crop_face(bgr, det)
        record = {"box": list(det.box), "confidence": round(det.score, 2)}
        record.update(analyze_crop(crop, actions))
        match = identify(embed_crop(crop), gallery) if gallery and len(gallery) else None
        record["name"] = match["name"] if match else None
        record["similarity"] = match["similarity"] if match else None
        faces.append(record)
    return faces


def verify_faces(image_a: Image.Image, image_b: Image.Image) -> dict:
    """Compare the most prominent face of two images."""
    crops = []
    for label, image in (("first", image_a), ("second", image_b)):
        bgr = to_bgr(image)
        faces = detect_faces(bgr)
        if not faces:
            raise NoFaceError(f"No face was found in the {label} picture.")
        largest = max(faces, key=lambda f: f.box[2] * f.box[3])
        crops.append(crop_face(bgr, largest))
    distance = float(1.0 - embed_crop(crops[0]) @ embed_crop(crops[1]))
    threshold = match_threshold()
    return {
        "verified": distance <= threshold,
        "distance": round(distance, 3),
        "threshold": threshold,
        "similarity": round(max(0.0, 1.0 - distance), 3),
        "crops": [to_pil(c) for c in crops],
    }


# --- Drawing -----------------------------------------------------------------

def face_label(face: dict) -> str:
    return face.get("name") or (face.get("emotion") or "face").capitalize()


def draw_label(img: np.ndarray, lines: list[str], x: int, y: int, scale: float, thickness: int) -> None:
    """Draw text lines on a filled accent tab whose bottom-left corner sits at (x, y)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [l.encode("ascii", "replace").decode() for l in lines if l]
    if not lines:
        return
    sizes = [cv2.getTextSize(l, font, scale, thickness) for l in lines]
    pad = int(6 * scale) + 3
    text_h = max(size[1] for size, _ in sizes)
    baseline = max(base for _, base in sizes)
    line_h = text_h + baseline + pad
    box_w, box_h = max(size[0] for size, _ in sizes) + 2 * pad, line_h * len(lines) + pad
    top = y - box_h
    if top < 0:  # no room above the face: put the tab just inside the top of the box
        top = y
    x = max(min(x, img.shape[1] - box_w), 0)
    cv2.rectangle(img, (x, top), (x + box_w, top + box_h), ACCENT_BGR, -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x + pad, top + pad + i * line_h + text_h),
                    font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def annotate(image: Image.Image, faces: list[dict]) -> Image.Image:
    """Return a copy of the image with a numbered box and label on every face."""
    bgr = to_bgr(image)
    unit = max(bgr.shape[:2]) / 1000
    scale, thickness = max(0.5, 0.7 * unit), max(1, int(round(2 * unit)))
    for index, face in enumerate(faces, start=1):
        x, y, w, h = face["box"]
        cv2.rectangle(bgr, (x, y), (x + w, y + h), ACCENT_BGR, thickness + 1)
        draw_label(bgr, [f"{index}  {face_label(face)}"], x, y, scale, thickness)
    return to_pil(bgr)
