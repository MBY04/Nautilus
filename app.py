"""Nautilus - facial recognition and emotion detection.

Run with:  python -m streamlit run app.py
"""
import html
import importlib
import logging

import streamlit as st

from nautilus import migrate, session, ui
from nautilus.config import APP_NAME, LOGO_PATH
from nautilus.nav import PAGES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title=APP_NAME,
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else ":material/familiar_face_and_zone:",
    layout="wide",
)
ui.inject_css()

if migrate.legacy_data_present():
    migrate.migrate_legacy()

user = session.current_user()

if not user:
    from nautilus.views.login import login_page

    # Register every app URL as the sign-in page, so a deep link (e.g. /history) shows the login
    # form instead of "Page not found" and lands on the requested page after signing in.
    def _login_alias():
        return lambda: login_page()

    aliases = [st.Page(_login_alias(), title="Sign in", url_path=path)
               for path in ("scan", "live", "match", "people", "history", "settings")]
    pg = st.navigation([st.Page(login_page, title="Sign in", default=True), *aliases], position="hidden")
else:
    def _page(module: str, func: str):
        """Import a view only when its page is opened (the live view pulls in heavy libraries)."""
        def run():
            getattr(importlib.import_module(f"nautilus.views.{module}"), func)()
        return run

    PAGES.update(
        dashboard=st.Page(_page("dashboard", "dashboard_page"), title="Dashboard", icon=":material/space_dashboard:",
                          url_path="dashboard", default=True),
        scan=st.Page(_page("scan", "scan_page"), title="Analyse photo", icon=":material/center_focus_strong:", url_path="scan"),
        live=st.Page(_page("live", "live_page"), title="Live camera", icon=":material/videocam:", url_path="live"),
        match=st.Page(_page("identity_match", "identity_match_page"), title="Identity match", icon=":material/compare:", url_path="match"),
        people=st.Page(_page("people", "people_page"), title="People", icon=":material/group:", url_path="people"),
        history=st.Page(_page("history", "history_page"), title="History", icon=":material/history:", url_path="history"),
        settings=st.Page(_page("settings", "settings_page"), title="Settings", icon=":material/settings:", url_path="settings"),
    )
    pg = st.navigation({
        "Workspace": [PAGES["dashboard"], PAGES["scan"], PAGES["live"], PAGES["match"]],
        "Library": [PAGES["people"], PAGES["history"]],
        "Account": [PAGES["settings"]],
    })
    if LOGO_PATH.exists():
        st.logo(str(LOGO_PATH), size="large")
    with st.sidebar:
        st.markdown(f'<div class="nt-user">Signed in as <b>{html.escape(user["username"])}</b></div>',
                    unsafe_allow_html=True)
        if st.button("Sign out", icon=":material/logout:", width="stretch", key="sidebar_sign_out"):
            session.sign_out()
            st.rerun()

ui.show_flash()
pg.run()
session.apply_cookie_action()
