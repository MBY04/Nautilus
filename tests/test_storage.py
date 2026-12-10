from pathlib import Path

import pytest
from PIL import Image

from nautilus import auth, config, storage
from nautilus.storage import StorageError


def _img(color=(120, 30, 30), size=(64, 48)):
    return Image.new("RGB", size, color)


@pytest.fixture
def users():
    return auth.register("alice", "password-1"), auth.register("bob", "password-1")


def test_scan_roundtrip(users):
    alice, _ = users
    faces = [{"emotion": "happy", "age": 30}]
    scan_id = storage.add_scan(alice["id"], _img(), faces, source="camera")
    scan = storage.get_scan(alice["id"], scan_id)
    assert scan["faces"] == faces and scan["face_count"] == 1 and scan["source"] == "camera"
    assert Path(scan["image_path"]).is_file()
    assert [s["id"] for s in storage.list_scans(alice["id"])] == [scan_id]


def test_scans_are_isolated_between_users(users):
    alice, bob = users
    a = storage.add_scan(alice["id"], _img(), [])
    b = storage.add_scan(bob["id"], _img(), [])
    assert storage.get_scan(bob["id"], a) is None
    assert storage.delete_scan(bob["id"], a) is False          # cannot delete someone else's scan
    assert storage.get_scan(alice["id"], a) is not None
    assert storage.delete_scan(alice["id"], a) is True
    assert storage.list_scans(alice["id"]) == []
    assert [s["id"] for s in storage.list_scans(bob["id"])] == [b]


def test_delete_scan_removes_file(users):
    alice, _ = users
    scan_id = storage.add_scan(alice["id"], _img(), [])
    path = Path(storage.get_scan(alice["id"], scan_id)["image_path"])
    storage.delete_scan(alice["id"], scan_id)
    assert not path.exists()


@pytest.mark.parametrize("name", ["..", "../x", "a/b", "a\\b", "", ".hidden", "x" * 41, "name:", "CON|"])
def test_person_name_validation_rejects(name):
    with pytest.raises(StorageError):
        storage.validate_person_name(name)


@pytest.mark.parametrize("name", ["Ali", "Jean-Luc", "O'Brien", "Gülşah Öz", "Dr. Who", "J"])
def test_person_name_validation_accepts(name):
    assert storage.validate_person_name(f"  {name} ") == name


def test_people_lifecycle_and_isolation(users):
    alice, bob = users
    pid = storage.get_or_create_person(alice["id"], "Jane")
    assert storage.get_or_create_person(alice["id"], "jane") == pid  # case-insensitive, no duplicate
    img_path = storage.add_face_image(alice["id"], pid, _img())
    # Stored under numeric ids only, inside the data directory.
    assert img_path.parent == config.faces_dir(alice["id"]) / str(pid)
    people = storage.list_people(alice["id"])
    assert len(people) == 1 and people[0]["name"] == "Jane" and len(people[0]["images"]) == 1
    assert storage.list_people(bob["id"]) == []
    with pytest.raises(StorageError):
        storage.delete_person(bob["id"], pid)
    with pytest.raises(StorageError):
        storage.add_face_image(bob["id"], pid, _img())
    storage.delete_face_image(alice["id"], pid, img_path.name)
    assert storage.person_images(alice["id"], pid) == []
    storage.delete_person(alice["id"], pid)
    assert storage.list_people(alice["id"]) == []


def test_load_image_rejects_non_images_and_caps_size():
    with pytest.raises(StorageError):
        storage.load_image(b"this is not an image")
    import io
    buf = io.BytesIO()
    Image.new("RGB", (4000, 2000)).save(buf, "PNG")
    assert max(storage.load_image(buf.getvalue()).size) == config.MAX_IMAGE_SIDE


def test_delete_account_removes_everything(users):
    alice, bob = users
    storage.add_scan(alice["id"], _img(), [])
    pid = storage.get_or_create_person(alice["id"], "Jane")
    storage.add_face_image(alice["id"], pid, _img())
    storage.add_scan(bob["id"], _img(), [])
    with pytest.raises(auth.AuthError):
        auth.delete_account(alice["id"], "wrong")
    auth.delete_account(alice["id"], "password-1")
    assert storage.list_scans(alice["id"]) == [] and storage.list_people(alice["id"]) == []
    assert not (config.data_dir() / "scans" / str(alice["id"])).exists()
    assert not (config.data_dir() / "faces" / str(alice["id"])).exists()
    assert len(storage.list_scans(bob["id"])) == 1
    with pytest.raises(auth.AuthError):
        auth.authenticate("alice", "password-1")
