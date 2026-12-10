"""Compare two photos and decide whether they show the same person."""
import hashlib
import logging

import streamlit as st

from nautilus import analysis, storage, ui
from nautilus.config import IMAGE_TYPES

log = logging.getLogger("nautilus.match")


def _load(file):
    """Return (image, error) for an upload; never raises."""
    if file is None:
        return None, None
    try:
        return storage.load_image(file), None
    except storage.StorageError as e:
        return None, str(e)


def _compare(file_a, file_b, image_a, image_b) -> dict:
    key = hashlib.sha1(file_a.getvalue() + b"|" + file_b.getvalue()).hexdigest()
    cached = st.session_state.get("match")
    if cached and cached["key"] == key:
        return cached
    outcome = {"key": key, "result": None, "error": None}
    try:
        with st.spinner("Comparing faces…"):
            outcome["result"] = analysis.verify_faces(image_a, image_b)
    except analysis.NoFaceError as e:
        outcome["error"] = str(e)
    except Exception:
        log.exception("Face comparison failed")
        outcome["error"] = "The comparison failed unexpectedly. Please try other images."
    st.session_state.match = outcome
    return outcome


def identity_match_page():
    ui.page_header("Identity match",
                   "Upload two pictures to check whether they show the same person. "
                   "If a picture contains several faces, the largest one is used.")

    images = []
    for column, label, key in zip(st.columns(2, gap="large"), ("First picture", "Second picture"), ("match_a", "match_b")):
        with column:
            file = st.file_uploader(label, type=IMAGE_TYPES, key=key)
            image, error = _load(file)
            if error:
                st.error(error, icon=":material/error:")
            elif image:
                st.image(image, width="stretch")
            images.append((file, image))
    (file_a, image_a), (file_b, image_b) = images

    if not (image_a and image_b):
        st.info("Add both pictures to compare them.", icon=":material/compare:")
        return

    outcome = _compare(file_a, file_b, image_a, image_b)
    st.divider()
    if outcome["error"]:
        st.error(outcome["error"], icon=":material/error:")
        return

    result = outcome["result"]
    faces_col, verdict_col = st.columns([1, 1.4], gap="large")
    with faces_col:
        c1, c2 = st.columns(2)
        c1.image(result["crops"][0], caption="Face compared (first)", width="stretch")
        c2.image(result["crops"][1], caption="Face compared (second)", width="stretch")
    with verdict_col:
        if result["verified"]:
            st.success("**Match** — these pictures appear to show the same person.", icon=":material/verified:")
        else:
            st.warning("**No match** — these pictures appear to show different people.", icon=":material/person_off:")
        m1, m2 = st.columns(2)
        m1.metric("Similarity", f"{result['similarity']:.0%}")
        m2.metric("Match threshold", f"{1 - result['threshold']:.0%}")
        st.caption("Similarity at or above the threshold counts as a match. Lighting, pose and image "
                   "quality affect the score; treat the result as an estimate, not proof of identity.")
