"""Scans and registered people: database rows plus image files on disk.

Files are stored under numeric ids only (data/scans/<user_id>/, data/faces/<user_id>/<person_id>/),
so user-supplied names never become part of a filesystem path.
"""
import io
import json
import re
import shutil
import sqlite3
import uuid
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from nautilus import config, db

PERSON_NAME_RE = re.compile(r"^[^\W_](?:[\w .'-]{0,38}[\w.])?$", re.UNICODE)
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


class StorageError(Exception):
    """A user-facing storage problem; the message is safe to display."""


# --- Images ------------------------------------------------------------------

def load_image(source) -> Image.Image:
    """Open an upload/camera capture/bytes/path as an upright RGB image, capped in size."""
    try:
        if isinstance(source, (bytes, bytearray)):
            data = bytes(source)
        elif hasattr(source, "getvalue"):
            data = source.getvalue()
        else:
            data = Path(source).read_bytes()
        if len(data) > config.MAX_UPLOAD_BYTES:
            raise StorageError("That image is too large (15 MB maximum).")
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise StorageError("That file could not be read as an image.") from None
    image.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
    return image


def _write_jpeg(image: Image.Image, folder: Path) -> Path:
    """Re-encode to JPEG under a random name (drops metadata and any odd payloads)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.jpg"
    image.convert("RGB").save(path, "JPEG", quality=90)
    return path


# --- Scans -------------------------------------------------------------------

def _scan_dict(row: sqlite3.Row) -> dict:
    scan = dict(row)
    scan["faces"] = json.loads(scan["faces"] or "[]")
    scan["image_path"] = (
        str(config.scans_dir(scan["user_id"]) / scan["image_file"]) if scan["image_file"] else None
    )
    return scan


def add_scan(user_id: int, image: Image.Image, faces: list[dict], source: str = "upload",
             created_at: str | None = None) -> int:
    path = _write_jpeg(image, config.scans_dir(user_id))
    try:
        with db.connect() as conn:
            cur = conn.execute(
                "INSERT INTO scans (user_id, source, image_file, face_count, faces, created_at) "
                "VALUES (?, ?, ?, ?, ?, COALESCE(?, datetime('now', 'localtime')))",
                (user_id, source, path.name, len(faces), json.dumps(faces), created_at),
            )
            return cur.lastrowid
    except Exception:
        path.unlink(missing_ok=True)
        raise


def list_scans(user_id: int) -> list[dict]:
    rows = db.query(
        "SELECT * FROM scans WHERE user_id = ? ORDER BY created_at DESC, id DESC", (user_id,)
    )
    return [_scan_dict(r) for r in rows]


def get_scan(user_id: int, scan_id: int) -> dict | None:
    row = db.query_one("SELECT * FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id))
    return _scan_dict(row) if row else None


def update_scan_faces(user_id: int, scan_id: int, faces: list[dict]) -> None:
    db.execute(
        "UPDATE scans SET faces = ?, face_count = ? WHERE id = ? AND user_id = ?",
        (json.dumps(faces), len(faces), scan_id, user_id),
    )


def delete_scan(user_id: int, scan_id: int) -> bool:
    """Delete one of the user's own scans. Returns False if it is not theirs / not found."""
    scan = get_scan(user_id, scan_id)
    if not scan:
        return False
    db.execute("DELETE FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id))
    if scan["image_path"]:
        Path(scan["image_path"]).unlink(missing_ok=True)
    return True


# --- People ------------------------------------------------------------------

def validate_person_name(name: str) -> str:
    name = " ".join((name or "").split())
    if not PERSON_NAME_RE.match(name):
        raise StorageError(
            "Names can be up to 40 characters: letters, digits, spaces, apostrophes, dots and dashes."
        )
    return name


def _person_dir(user_id: int, person_id: int) -> Path:
    return config.faces_dir(user_id) / str(int(person_id))


def person_images(user_id: int, person_id: int) -> list[Path]:
    folder = _person_dir(user_id, person_id)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)


def list_people(user_id: int) -> list[dict]:
    rows = db.query("SELECT * FROM people WHERE user_id = ? ORDER BY name", (user_id,))
    return [
        {"id": r["id"], "name": r["name"], "created_at": r["created_at"],
         "images": person_images(user_id, r["id"])}
        for r in rows
    ]


def get_or_create_person(user_id: int, name: str) -> int:
    name = validate_person_name(name)
    with db.connect() as conn:
        row = conn.execute(
            "SELECT id FROM people WHERE user_id = ? AND name = ?", (user_id, name)
        ).fetchone()
        if row:
            return row["id"]
        return conn.execute(
            "INSERT INTO people (user_id, name) VALUES (?, ?)", (user_id, name)
        ).lastrowid


def _owned_person(user_id: int, person_id: int) -> sqlite3.Row:
    row = db.query_one("SELECT * FROM people WHERE id = ? AND user_id = ?", (person_id, user_id))
    if not row:
        raise StorageError("That person no longer exists.")
    return row


def add_face_image(user_id: int, person_id: int, image: Image.Image) -> Path:
    _owned_person(user_id, person_id)
    return _write_jpeg(image, _person_dir(user_id, person_id))


def delete_face_image(user_id: int, person_id: int, filename: str) -> None:
    _owned_person(user_id, person_id)
    for path in person_images(user_id, person_id):
        if path.name == filename:
            path.unlink(missing_ok=True)


def delete_person(user_id: int, person_id: int) -> None:
    _owned_person(user_id, person_id)
    db.execute("DELETE FROM people WHERE id = ? AND user_id = ?", (person_id, user_id))
    shutil.rmtree(_person_dir(user_id, person_id), ignore_errors=True)


# --- Account removal ---------------------------------------------------------

def delete_user_files(user_id: int) -> None:
    shutil.rmtree(config.data_dir() / "scans" / str(int(user_id)), ignore_errors=True)
    shutil.rmtree(config.data_dir() / "faces" / str(int(user_id)), ignore_errors=True)
