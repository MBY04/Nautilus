"""Register reference photos of people so they can be recognised."""
import streamlit as st

from nautilus import analysis, session, storage, ui
from nautilus.config import IMAGE_TYPES


@st.dialog("Remove this person?")
def _confirm_delete(user_id: int, person: dict) -> None:
    st.write(f"**{person['name']}** and their {len(person['images'])} reference photo(s) will be deleted. "
             "This cannot be undone.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete", type="primary", icon=":material/delete:", width="stretch"):
        storage.delete_person(user_id, person["id"])
        ui.flash(f"{person['name']} was removed.")
        st.rerun()


def _add_form(user: dict) -> None:
    nonce = st.session_state.setdefault("people_nonce", 0)
    with st.container(border=True):
        st.subheader("Add a person")
        name = st.text_input("Name", placeholder="e.g. Jane Doe", max_chars=40, key=f"person_name_{nonce}",
                             help="Use an existing name to add more photos to that person.")
        upload_col, camera_col = st.columns(2, gap="large")
        with upload_col:
            uploads = st.file_uploader("Upload photos", type=IMAGE_TYPES, accept_multiple_files=True,
                                       key=f"person_upload_{nonce}")
        with camera_col:
            capture = None
            if st.toggle("Use camera instead", key=f"person_cam_on_{nonce}"):
                capture = st.camera_input("Take a photo", label_visibility="collapsed", key=f"person_cam_{nonce}")
        st.caption("Clear, front-facing photos work best; two or three per person improve recognition. "
                   "Only add people who have agreed to it.")

        if st.button("Save person", type="primary", icon=":material/person_add:"):
            sources = list(uploads or []) + ([capture] if capture else [])
            try:
                clean_name = storage.validate_person_name(name)
                if not sources:
                    raise storage.StorageError("Upload or capture at least one photo.")
                images = [storage.load_image(src) for src in sources]
                with st.spinner("Checking photos for faces…"):
                    faceless = [i for i, image in enumerate(images, start=1) if analysis.count_faces(image) == 0]
                if faceless:
                    raise storage.StorageError(
                        f"No face found in photo {', '.join(map(str, faceless))}. Use clear, front-facing photos.")
                person_id = storage.get_or_create_person(user["id"], clean_name)
                for image in images:
                    storage.add_face_image(user["id"], person_id, image)
            except storage.StorageError as e:
                st.error(str(e), icon=":material/error:")
            else:
                st.session_state.people_nonce = nonce + 1  # clears the form
                ui.flash(f"Saved {len(images)} photo(s) for {clean_name}.")
                st.rerun()


def people_page():
    user = session.current_user()
    ui.page_header("People", "Register reference photos so Nautilus can recognise someone in scans "
                             "and on the live camera.")
    _add_form(user)

    people = storage.list_people(user["id"])
    st.subheader(f"Registered people ({len(people)})")
    if not people:
        st.info("Nobody registered yet. Add a person above to enable recognition.", icon=":material/group:")
        return

    columns = st.columns(3)
    for index, person in enumerate(people):
        with columns[index % 3].container(border=True):
            images = person["images"]
            st.markdown(f"**{person['name']}**")
            st.caption(f"{len(images)} photo{'s' if len(images) != 1 else ''} · added {person['created_at'][:10]}")
            if images:
                for thumb_col, path in zip(st.columns(3), images[:3]):
                    thumb_col.image(str(path), width="stretch")
                if len(images) > 3:
                    st.caption(f"+ {len(images) - 3} more")
            else:
                st.caption("No photos — this person cannot be recognised yet.")
            if st.button("Remove", icon=":material/delete:", key=f"del_person_{person['id']}"):
                _confirm_delete(user["id"], person)
