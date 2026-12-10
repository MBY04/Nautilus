import pytest

from nautilus import auth, config, db
from nautilus.auth import AuthError


def test_password_is_hashed_and_verifiable():
    user = auth.register("alice", "correct horse")
    stored = db.query_one("SELECT password_hash FROM users WHERE id = ?", (user["id"],))[0]
    assert "correct horse" not in stored
    assert stored.startswith("scrypt$")
    assert auth.verify_password("correct horse", stored)
    assert not auth.verify_password("wrong", stored)
    assert not auth.verify_password("x", "garbage")


def test_register_rejects_duplicates_case_insensitively():
    auth.register("admin", "password-1")
    with pytest.raises(AuthError):
        auth.register("ADMIN", "another-password")
    # The original password still works: no overwrite / takeover.
    assert auth.authenticate("admin", "password-1")["username"] == "admin"


@pytest.mark.parametrize("name", ["", "ab", "../etc", "a b", "name/with", "..", "x" * 33, "-lead", "a\\b"])
def test_register_rejects_unsafe_usernames(name):
    with pytest.raises(AuthError):
        auth.register(name, "long-enough-pw")


def test_register_rejects_short_password():
    with pytest.raises(AuthError):
        auth.register("bob", "1234")


def test_authenticate_wrong_password_and_unknown_user():
    auth.register("carol", "password-1")
    with pytest.raises(AuthError):
        auth.authenticate("carol", "nope")
    with pytest.raises(AuthError):
        auth.authenticate("nobody", "password-1")


def test_lockout_after_repeated_failures():
    auth.register("dave", "password-1")
    for _ in range(config.MAX_FAILED_LOGINS):
        with pytest.raises(AuthError):
            auth.authenticate("dave", "bad")
    with pytest.raises(AuthError, match="Too many"):
        auth.authenticate("dave", "password-1")


def test_session_roundtrip_and_destroy():
    user = auth.register("erin", "password-1")
    token = auth.create_session(user["id"])
    assert auth.user_from_token(token) == user
    assert auth.user_from_token("not-a-token") is None
    assert auth.user_from_token(None) is None
    # Only a hash of the token is stored.
    assert db.query_one("SELECT COUNT(*) FROM sessions WHERE token_hash = ?", (token,))[0] == 0
    auth.destroy_session(token)
    assert auth.user_from_token(token) is None


def test_expired_session_is_rejected(monkeypatch):
    user = auth.register("frank", "password-1")
    monkeypatch.setattr(config, "SESSION_TTL_SECONDS", -1)
    token = auth.create_session(user["id"])
    assert auth.user_from_token(token) is None


def test_change_password_invalidates_sessions():
    user = auth.register("gina", "password-1")
    token = auth.create_session(user["id"])
    with pytest.raises(AuthError):
        auth.change_password(user["id"], "wrong", "password-2")
    auth.change_password(user["id"], "password-1", "password-2")
    assert auth.user_from_token(token) is None
    assert auth.authenticate("gina", "password-2")
    with pytest.raises(AuthError):
        auth.authenticate("gina", "password-1")
