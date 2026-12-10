import json

from PIL import Image

from nautilus import auth, config, db, migrate, storage


def test_legacy_import(tmp_path):
    root = tmp_path / "legacy"
    (root / "scanned_images" / "admin").mkdir(parents=True)
    (root / "face_db" / "admin" / "Jane").mkdir(parents=True)
    Image.new("RGB", (40, 40)).save(root / "scanned_images" / "admin" / "scan_1.jpg")
    Image.new("RGB", (40, 40)).save(root / "face_db" / "admin" / "Jane" / "a.jpg")
    (root / "users.json").write_text(json.dumps({"admin": "1234", "Ozan": "123123", "ozan": "123"}))
    (root / "scans.json").write_text(json.dumps([
        {"Date": "2026-02-07 05:03", "User": "admin", "File Name": "scan_1.jpg"},
        {"Date": "2026-02-07 05:04", "User": "admin", "File Name": "missing.jpg"},
    ]))

    summary = migrate.migrate_legacy(root)

    assert summary["users"] == 3 and summary["scans"] == 1 and summary["people"] == 1
    assert summary["renamed"] == {"ozan": "ozan_2"}
    admin = auth.authenticate("admin", "1234")
    assert auth.authenticate("ozan_2", "123")
    hashes = [r[0] for r in db.query("SELECT password_hash FROM users")]
    assert all(h.startswith("scrypt$") for h in hashes)
    scans = storage.list_scans(admin["id"])
    assert len(scans) == 1 and scans[0]["created_at"].startswith("2026-02-07 05:03")
    assert storage.list_people(admin["id"])[0]["name"] == "Jane"
    # Plaintext passwords are gone; other legacy files are parked in the backup folder.
    assert not (root / "users.json").exists() and not (root / "scanned_images").exists()
    assert (config.data_dir() / "legacy_backup" / "scans.json").exists()
    # Second call is a no-op.
    assert migrate.migrate_legacy(root)["users"] == 0
