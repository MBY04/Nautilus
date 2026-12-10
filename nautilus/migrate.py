"""One-off import of the legacy JSON/folder storage into the SQLite database.

Legacy layout: users.json (plaintext passwords), scans.json, scanned_images/<user>/, face_db/<user>/<person>/.
After a successful import users.json is deleted (plaintext passwords) and the remaining legacy
files are moved to data/legacy_backup/.
"""
import json
import logging
import shutil
import sqlite3
from pathlib import Path

from nautilus import auth, config, db, storage

log = logging.getLogger("nautilus.migrate")

def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def legacy_data_present(root: Path = config.ROOT) -> bool:
    return (root / "users.json").exists() or (root / "scans.json").exists()


def migrate_legacy(root: Path = config.ROOT) -> dict:
    """Import legacy data found under `root`. Safe to call repeatedly. Returns a summary."""
    users_file, scans_file = root / "users.json", root / "scans.json"
    scan_dir, face_dir = root / "scanned_images", root / "face_db"
    summary = {"users": 0, "scans": 0, "people": 0, "renamed": {}}
    if not (users_file.exists() or scans_file.exists()):
        return summary

    # Users: legacy name -> new user id. Usernames are now case-insensitive, so a legacy
    # name that only differs by case from another gets a numeric suffix.
    user_ids: dict[str, int] = {}
    for name, password in _read_json(users_file, {}).items():
        candidate, n = str(name), 1
        while True:
            try:
                user_ids[name] = db.execute(
                    "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                    (candidate, auth.hash_password(str(password))),
                )
                summary["users"] += 1
                if candidate != name:
                    summary["renamed"][name] = candidate
                break
            except sqlite3.IntegrityError:
                n += 1
                candidate = f"{name}_{n}"

    # Scans
    for record in _read_json(scans_file, []):
        user_id = user_ids.get(record.get("User"))
        if user_id is None:
            continue
        legacy_path = scan_dir / str(record.get("User")) / str(record.get("File Name"))
        if not legacy_path.is_file():
            continue
        try:
            image = storage.load_image(legacy_path)
        except storage.StorageError:
            continue
        created = record.get("Date")
        storage.add_scan(user_id, image, [], source="legacy",
                         created_at=f"{created}:00" if created else None)
        summary["scans"] += 1

    # Registered faces
    for name, user_id in user_ids.items():
        user_faces = face_dir / name
        if not user_faces.is_dir():
            continue
        for person_dir in (p for p in user_faces.iterdir() if p.is_dir()):
            try:
                person_id = storage.get_or_create_person(user_id, person_dir.name)
            except storage.StorageError:
                continue
            summary["people"] += 1
            for img in person_dir.iterdir():
                try:
                    storage.add_face_image(user_id, person_id, storage.load_image(img))
                except storage.StorageError:
                    continue

    # Plaintext passwords are deleted outright; everything else is parked in a backup folder.
    users_file.unlink(missing_ok=True)
    backup = config.data_dir() / "legacy_backup"
    backup.mkdir(parents=True, exist_ok=True)
    for leftover in (scans_file, scan_dir, face_dir):
        if leftover.exists():
            target = backup / leftover.name
            if target.exists():
                shutil.rmtree(target, ignore_errors=True) if target.is_dir() else target.unlink()
            shutil.move(str(leftover), str(target))
    log.info("Legacy data migrated: %s", summary)
    return summary
