"""Streamlit-side login state: session_state plus a cookie so a refresh keeps you signed in."""
import streamlit as st

from nautilus import auth, config

_USER = "user"
_TOKEN = "session_token"
_COOKIE_ACTION = "_cookie_action"  # ("set", token) or ("clear", None), applied on the next render


def _cookie_token() -> str | None:
    try:
        token = st.context.cookies.get(config.SESSION_COOKIE)
    except Exception:  # no browser context (tests, bare mode)
        return None
    return token if isinstance(token, str) else None


def current_user() -> dict | None:
    """Return the signed-in user, restoring the session from the cookie after a page refresh."""
    user = st.session_state.get(_USER)
    if user:
        return user
    if st.session_state.get("_signed_out"):
        return None
    token = _cookie_token()
    user = auth.user_from_token(token)
    if user:
        st.session_state[_USER] = user
        st.session_state[_TOKEN] = token
    return user


def sign_in(user: dict) -> None:
    token = auth.create_session(user["id"])
    st.session_state[_USER] = user
    st.session_state[_TOKEN] = token
    st.session_state[_COOKIE_ACTION] = ("set", token)
    st.session_state.pop("_signed_out", None)


def sign_out() -> None:
    auth.destroy_session(st.session_state.get(_TOKEN) or _cookie_token())
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state["_signed_out"] = True
    st.session_state[_COOKIE_ACTION] = ("clear", None)


def apply_cookie_action() -> None:
    """Write or clear the browser cookie. Call once per run, after the page has rendered."""
    action = st.session_state.pop(_COOKIE_ACTION, None)
    if not action:
        return
    kind, token = action
    if kind == "set":
        cookie = f"{config.SESSION_COOKIE}={token}; path=/; max-age={config.SESSION_TTL_SECONDS}; SameSite=Strict"
    else:
        cookie = f"{config.SESSION_COOKIE}=; path=/; max-age=0; SameSite=Strict"
    st.html(f"<script>document.cookie = {cookie!r};</script>", unsafe_allow_javascript=True)
