"""Accounts, password hashing and login sessions."""
import hashlib
import hmac
import re
import secrets
import sqlite3
import time

from nautilus import config, db

USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")
MIN_PASSWORD_LENGTH = 8

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


class AuthError(Exception):
    """A user-facing authentication problem; the message is safe to display."""


# --- Passwords ---------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"), salt=bytes.fromhex(salt_hex), n=int(n), r=int(r), p=int(p)
        )
        return hmac.compare_digest(digest, bytes.fromhex(digest_hex))
    except (ValueError, TypeError):
        return False


# Used to spend the same time on unknown usernames as on known ones.
_DUMMY_HASH = hash_password("nautilus-dummy-password")


def validate_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError(
            "Username must be 3-32 characters: letters, digits, dot, dash or underscore, "
            "starting with a letter or digit."
        )
    return username


def validate_password(password: str) -> str:
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > 256:
        raise AuthError("Password is too long.")
    return password


# --- Accounts ----------------------------------------------------------------

def _user_dict(row) -> dict:
    return {"id": row["id"], "username": row["username"]}


def register(username: str, password: str) -> dict:
    username = validate_username(username)
    validate_password(password)
    try:
        user_id = db.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, hash_password(password)),
        )
    except sqlite3.IntegrityError:
        raise AuthError("That username is already taken.") from None
    return {"id": user_id, "username": username}


def _locked_out(username: str) -> bool:
    since = time.time() - config.LOCKOUT_SECONDS
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM login_failures WHERE username = ? AND failed_at > ?",
        (username, since),
    )
    return row["n"] >= config.MAX_FAILED_LOGINS


def authenticate(username: str, password: str) -> dict:
    """Return the user on success; raise AuthError otherwise."""
    username = (username or "").strip()
    password = password or ""
    if not username or not password:
        raise AuthError("Enter your username and password.")
    if _locked_out(username):
        raise AuthError("Too many failed attempts. Try again in a few minutes.")

    row = db.query_one("SELECT * FROM users WHERE username = ?", (username,))
    ok = verify_password(password, row["password_hash"] if row else _DUMMY_HASH)
    if not row or not ok:
        db.execute(
            "INSERT INTO login_failures (username, failed_at) VALUES (?, ?)", (username, time.time())
        )
        raise AuthError("Incorrect username or password.")

    db.execute("DELETE FROM login_failures WHERE username = ?", (username,))
    return _user_dict(row)


def change_password(user_id: int, current: str, new: str) -> None:
    row = db.query_one("SELECT password_hash FROM users WHERE id = ?", (user_id,))
    if not row or not verify_password(current or "", row["password_hash"]):
        raise AuthError("Current password is incorrect.")
    validate_password(new)
    if hmac.compare_digest(current, new):
        raise AuthError("The new password must be different from the current one.")
    with db.connect() as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new), user_id))
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def delete_account(user_id: int, password: str) -> None:
    """Remove the account, its database rows and every stored image."""
    from nautilus import storage  # local import: storage depends on db only

    row = db.query_one("SELECT password_hash FROM users WHERE id = ?", (user_id,))
    if not row or not verify_password(password or "", row["password_hash"]):
        raise AuthError("Password is incorrect.")
    storage.delete_user_files(user_id)
    db.execute("DELETE FROM users WHERE id = ?", (user_id,))


# --- Sessions ----------------------------------------------------------------

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    with db.connect() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_token_hash(token), user_id, now + config.SESSION_TTL_SECONDS),
        )
    return token


def user_from_token(token: str | None) -> dict | None:
    if not token or not re.fullmatch(r"[A-Za-z0-9_-]{20,100}", token):
        return None
    row = db.query_one(
        "SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = ? AND s.expires_at > ?",
        (_token_hash(token), time.time()),
    )
    return _user_dict(row) if row else None


def destroy_session(token: str | None) -> None:
    if token:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
