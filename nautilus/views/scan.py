"""Analyse a single photo: detect faces, estimate attributes, identify registered people."""
import hashlib
import logging

import streamlit as st

from nautilus import analysis, session, storage, ui
from nautilus.config import IMAGE_TYPES

log = logging.getLogger("nautilus.scan")


def _run_analysis(file, source: str, user: dict) -> dict:
    """Analyse an upload once; the result is kept in session state so reruns are free."""
    key = hashlib.sha1(file.getvalue()).hexdigest()
    scan = st.session_state.get("scan")
    if scan and scan["key"] == key:
        return scan
    scan = {"key": key, "source": source, "saved_id": None, "error": None, "faces": [], "image": None}
    try:
        image = storage.load_image(file)
        with st.spinner("Analysing faces…"):
            faces = analysis.analyze_image(image, user["id"])
        scan.update(image=image, faces=faces, annotated=analysis.annotate(image, faces))
    except storage.StorageError as e:
        scan["error"] = str(e)
    except Exception:
        log.exception("Image analysis failed")
        scan["error"] = "The analysis failed unexpectedly. Please try another image."
    st.session_state.scan = scan
    return scan


def _face_card(index: int, face: dict) -> None:
    with st.container(border=True):
        name = face.get("name")
        title = f"**Face {index}** · {name}" if name else f"**Face {index}** · Unknown person"
        st.markdown(title)
        if name:
            st.caption(f"Matched a registered person · similarity {face['similarity']:.0%}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Emotion", str(face.get("emotion", "—")).capitalize())
        c2.metric("Age (est.)", face.get("age", "—"))
        c3.metric("Gender (est.)", face.get("gender", "—"))
        emotions = sorted((face.get("emotions") or {}).items(), key=lambda kv: kv[1], reverse=True)
        for emotion, value in emotions[:4]:
            st.progress(min(max(value / 100, 0.0), 1.0), text=f"{emotion.capitalize()} · {value:.0f}%")


def scan_page():
    user = session.current_user()
    ui.page_header("Analyse a photo",
                   "Upload a picture or take one with your camera. Every face is analysed for emotion, "
                   "age and gender, and matched against the people you have registered.")

    nonce = st.session_state.setdefault("scan_nonce", 0)
    source = st.segmented_control("Source", ["Upload", "Camera"], default="Upload",
                                  label_visibility="collapsed", key="scan_source") or "Upload"
    if source == "Camera":
        file = st.camera_input("Take a photo", label_visibility="collapsed", key=f"scan_cam_{nonce}")
    else:
        file = st.file_uploader("Choose an image", type=IMAGE_TYPES,
                                label_visibility="collapsed", key=f"scan_upload_{nonce}")

    if file is None:
        if not st.session_state.get("scan"):
            st.info("No photo yet. Choose an image above to start.", icon=":material/add_a_photo:")
            return
        scan = st.session_state.scan
    else:
        scan = _run_analysis(file, source.lower(), user)

    if scan["error"]:
        st.error(scan["error"], icon=":material/error:")
        return

    faces = scan["faces"]
    st.divider()
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.image(scan["annotated"], width="stretch")
    with right:
        if not faces:
            st.warning("No face was detected in this photo. Try a clearer, front-facing picture.",
                       icon=":material/face_retouching_off:")
        else:
            st.subheader(f"{len(faces)} face{'s' if len(faces) != 1 else ''} found")
            for index, face in enumerate(faces, start=1):
                _face_card(index, face)

    save_col, clear_col, _ = st.columns([1, 1, 3])
    if scan["saved_id"]:
        save_col.button("Saved to history", icon=":material/check:", disabled=True, width="stretch")
    elif save_col.button("Save to history", type="primary", icon=":material/save:",
                         disabled=not faces, width="stretch"):
        scan["saved_id"] = storage.add_scan(user["id"], scan["image"], faces, source=scan["source"])
        ui.flash("Scan saved to your history.")
        st.rerun()
    if clear_col.button("New scan", icon=":material/refresh:", width="stretch"):
        st.session_state.pop("scan", None)
        st.session_state.scan_nonce = nonce + 1  # resets the upload/camera widgets
        st.rerun()
