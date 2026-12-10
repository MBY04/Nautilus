"""Account, appearance and privacy settings."""
import streamlit as st

from nautilus import auth, db, session, storage, ui


def _password_section(user: dict) -> None:
    with st.container(border=True):
        st.subheader("Change password")
        with st.form("password_form", border=False, clear_on_submit=True):
            current = st.text_input("Current password", type="password", autocomplete="current-password")
            new = st.text_input("New password", type="password", autocomplete="new-password",
                                help=f"At least {auth.MIN_PASSWORD_LENGTH} characters.")
            confirm = st.text_input("Repeat new password", type="password", autocomplete="new-password")
            if st.form_submit_button("Update password", type="primary"):
                try:
                    if new != confirm:
                        raise auth.AuthError("The two new passwords do not match.")
                    auth.change_password(user["id"], current, new)
                except auth.AuthError as e:
                    st.error(str(e), icon=":material/error:")
                else:
                    session.sign_in(user)  # other devices were signed out; keep this one
                    ui.flash("Password updated. Other devices were signed out.")
                    st.rerun()


@st.dialog("Delete your account?")
def _confirm_delete_account(user: dict) -> None:
    st.write("Your account, saved scans, registered people and all their images will be permanently "
             "deleted. This cannot be undone.")
    password = st.text_input("Enter your password to confirm", type="password")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete everything", type="primary", icon=":material/delete_forever:", width="stretch"):
        try:
            auth.delete_account(user["id"], password)
        except auth.AuthError as e:
            st.error(str(e), icon=":material/error:")
        else:
            session.sign_out()
            st.rerun()


def settings_page():
    user = session.current_user()
    ui.page_header("Settings", "Manage your account, appearance and stored data.")

    row = db.query_one("SELECT created_at FROM users WHERE id = ?", (user["id"],))
    scans, people = storage.list_scans(user["id"]), storage.list_people(user["id"])

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Account")
            c1, c2 = st.columns(2)
            c1.metric("Username", user["username"])
            c2.metric("Member since", row["created_at"][:10] if row else "—")
        _password_section(user)
    with right:
        with st.container(border=True):
            st.subheader("Appearance")
            st.write("Nautilus follows your system's light or dark mode. To override it, open the "
                     "**⋮** menu at the top right, choose **Settings**, and pick a theme.")
        with st.container(border=True):
            st.subheader("Your data")
            st.write(f"Stored for this account: **{len(scans)}** saved scan(s) and **{len(people)}** registered "
                     f"person/people with **{sum(len(p['images']) for p in people)}** reference photo(s).")
            st.caption("Images and analysis results are stored on the machine running Nautilus and are only "
                       "visible to your account. Passwords are stored as salted hashes. Age, gender and emotion "
                       "are statistical estimates and can be wrong.")
            if st.button("Delete account and all data", icon=":material/delete_forever:"):
                _confirm_delete_account(user)
