"""Page-level smoke tests using Streamlit's AppTest harness.

The live camera page needs a browser (WebRTC), so its processor is covered in test_live.py instead.
"""
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from nautilus import auth, storage

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PASSWORD = "view-test-password"


def _view(module: str, func: str, username: str):
    """Runs one page function as a signed-in user."""
    import importlib

    import streamlit as st

    from nautilus import db

    row = db.query_one("SELECT id, username FROM users WHERE username = ?", (username,))
    st.session_state.setdefault("user", {"id": row["id"], "username": row["username"]})
    getattr(importlib.import_module(module), func)()


def run_view(module: str, func: str, username: str = "viewer") -> AppTest:
    at = AppTest.from_function(_view, default_timeout=120, kwargs=dict(module=module, func=func, username=username))
    return at.run()


@pytest.fixture
def user():
    return auth.register("viewer", PASSWORD)


@pytest.fixture
def seeded(user):
    faces = [{"box": [10, 10, 40, 40], "confidence": 0.9, "emotion": "happy", "emotions": {"happy": 90.0},
              "age": 30, "gender": "Woman", "gender_confidence": 99.0, "name": "Jane", "similarity": 0.8}]
    storage.add_scan(user["id"], Image.new("RGB", (120, 90), (40, 60, 80)), faces, source="upload")
    storage.add_scan(user["id"], Image.new("RGB", (120, 90)), [], source="legacy")
    person = storage.get_or_create_person(user["id"], "Jane")
    storage.add_face_image(user["id"], person, Image.new("RGB", (80, 80)))
    return user


def _sign_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input[0].set_value(username)
    at.text_input[1].set_value(password)
    at.button[0].click()
    return at.run()


def test_login_page_and_bad_credentials(user):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at = _sign_in(at, "viewer", "wrong-password")
    assert [e.value for e in at.error] == ["Incorrect username or password."]
    assert "user" not in at.session_state


def test_sign_in_shows_dashboard(seeded):
    at = _sign_in(AppTest.from_file(APP, default_timeout=120).run(), "viewer", PASSWORD)
    assert not at.exception
    assert at.session_state["user"]["username"] == "viewer"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Saved scans"] == "2" and metrics["People registered"] == "1"
    assert metrics["Most common emotion"] == "Happy"


def _sign_out_view(username: str):
    import streamlit as st

    from nautilus import db, session

    if "user" not in st.session_state and not st.session_state.get("_signed_out"):
        row = db.query_one("SELECT id, username FROM users WHERE username = ?", (username,))
        session.sign_in({"id": row["id"], "username": row["username"]})
        st.session_state["token_copy"] = st.session_state["session_token"]
    if st.button("Sign out"):
        token = st.session_state["session_token"]
        session.sign_out()
        st.session_state["old_token"] = token
        st.rerun()
    st.write("signed in" if session.current_user() else "signed out")


def test_sign_out_clears_state_and_revokes_the_session(user):
    at = AppTest.from_function(_sign_out_view, default_timeout=120, kwargs=dict(username="viewer")).run()
    token = at.session_state["token_copy"]
    assert auth.user_from_token(token)["username"] == "viewer"
    at.button[0].click().run()
    assert not at.exception
    assert "user" not in at.session_state and at.markdown[0].value == "signed out"
    assert auth.user_from_token(token) is None  # the cookie can no longer be used


def test_sign_up_validation_and_success():
    at = AppTest.from_file(APP, default_timeout=120).run()
    # text inputs: [login user, login pass, new user, new pass, repeat]
    at.text_input[2].set_value("newbie")
    at.text_input[3].set_value("long-enough-password")
    at.text_input[4].set_value("different-password")
    at.button[1].click().run()
    assert "do not match" in at.error[0].value

    at.text_input[4].set_value("long-enough-password")
    at.button[1].click().run()
    assert "data notice" in at.error[0].value  # consent checkbox not ticked

    at.checkbox[0].check()
    at.button[1].click().run()
    assert not at.exception and at.session_state["user"]["username"] == "newbie"
    assert auth.authenticate("newbie", "long-enough-password")


@pytest.mark.parametrize("module, func", [
    ("nautilus.views.scan", "scan_page"),
    ("nautilus.views.identity_match", "identity_match_page"),
    ("nautilus.views.people", "people_page"),
    ("nautilus.views.history", "history_page"),
    ("nautilus.views.settings", "settings_page"),
])
def test_pages_render_with_data(seeded, module, func):
    at = run_view(module, func)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("module, func", [
    ("nautilus.views.scan", "scan_page"),
    ("nautilus.views.identity_match", "identity_match_page"),
    ("nautilus.views.people", "people_page"),
    ("nautilus.views.settings", "settings_page"),
])
def test_pages_render_for_a_new_account(user, module, func):
    at = run_view(module, func)
    assert not at.exception, [e.value for e in at.exception]


def test_history_lists_only_own_scans(seeded):
    other = auth.register("someone-else", PASSWORD)
    storage.add_scan(other["id"], Image.new("RGB", (50, 50)), [], source="upload")
    at = run_view("nautilus.views.history", "history_page")
    table = at.dataframe[0].value
    assert len(table) == 2 and set(table["Source"]) == {"Upload", "Imported"}
    assert table.iloc[0]["People"] in ("Jane", "—")


def test_people_page_rejects_bad_name_and_missing_photo(user):
    at = run_view("nautilus.views.people", "people_page")
    at.text_input[0].set_value("../../etc")
    at.button[0].click().run()
    assert "Names can be" in at.error[0].value
    at.text_input[0].set_value("Jane")
    at.button[0].click().run()
    assert "at least one photo" in at.error[0].value
    assert storage.list_people(user["id"]) == []


def test_change_password_from_settings(user):
    at = run_view("nautilus.views.settings", "settings_page")
    at.text_input[0].set_value("not-my-password")
    at.text_input[1].set_value("brand-new-password")
    at.text_input[2].set_value("brand-new-password")
    at.button[0].click().run()
    assert "Current password is incorrect" in at.error[0].value

    at.text_input[0].set_value(PASSWORD)
    at.text_input[1].set_value("brand-new-password")
    at.text_input[2].set_value("brand-new-password")
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert auth.authenticate("viewer", "brand-new-password")
