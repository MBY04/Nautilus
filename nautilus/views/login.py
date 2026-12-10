import streamlit as st

from nautilus import auth, session, ui
from nautilus.config import APP_NAME, LOGO_PATH


def login_page():
    st.markdown('<style>[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] '
                '{ display: none; }</style>', unsafe_allow_html=True)
    _, centre, _ = st.columns([1, 1.15, 1])
    with centre:
        if LOGO_PATH.exists():
            _, logo_col, _ = st.columns([1, 1, 1])
            logo_col.container(key="login_logo").image(str(LOGO_PATH), width="stretch")
        st.markdown(f'<h1 class="nt-login-title">{APP_NAME}</h1>'
                    '<p class="nt-login-sub">Face recognition and emotion analysis</p>', unsafe_allow_html=True)

        with st.container(border=True):
            sign_in, sign_up = st.tabs(["Sign in", "Create account"])

            with sign_in:
                with st.form("login_form", border=False):
                    username = st.text_input("Username", autocomplete="username")
                    password = st.text_input("Password", type="password", autocomplete="current-password")
                    if st.form_submit_button("Sign in", type="primary", width="stretch"):
                        try:
                            user = auth.authenticate(username, password)
                        except auth.AuthError as e:
                            st.error(str(e), icon=":material/error:")
                        else:
                            session.sign_in(user)
                            st.rerun()

            with sign_up:
                with st.form("signup_form", border=False):
                    new_user = st.text_input("Choose a username", autocomplete="username",
                                             help="3-32 characters: letters, digits, dot, dash or underscore.")
                    new_pass = st.text_input("Choose a password", type="password", autocomplete="new-password",
                                             help=f"At least {auth.MIN_PASSWORD_LENGTH} characters.")
                    confirm = st.text_input("Repeat the password", type="password", autocomplete="new-password")
                    consent = st.checkbox(
                        "I understand that photos and face data I add are stored on this server, and I will "
                        "only add images of people who have agreed to it.")
                    if st.form_submit_button("Create account", type="primary", width="stretch"):
                        try:
                            if new_pass != confirm:
                                raise auth.AuthError("The two passwords do not match.")
                            if not consent:
                                raise auth.AuthError("Please confirm the data notice to create an account.")
                            user = auth.register(new_user, new_pass)
                        except auth.AuthError as e:
                            st.error(str(e), icon=":material/error:")
                        else:
                            session.sign_in(user)
                            ui.flash(f"Welcome to {APP_NAME}, {user['username']}!")
                            st.rerun()
