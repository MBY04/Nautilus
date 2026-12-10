"""Saved scans: filter, inspect, export and delete."""
import logging
import os

import pandas as pd
import streamlit as st

from nautilus import analysis, session, storage, ui
from nautilus.nav import PAGES

log = logging.getLogger("nautilus.history")
_SOURCES = {"upload": "Upload", "camera": "Camera", "live": "Live camera", "legacy": "Imported"}


def _source(scan: dict) -> str:
    return _SOURCES.get(scan["source"], scan["source"])


def _rows(scans: list[dict]) -> pd.DataFrame:
    rows = []
    for scan in scans:
        faces = scan["faces"]
        rows.append({
            "ID": scan["id"],
            "Date": scan["created_at"][:16],
            "Source": _source(scan),
            "Faces": scan["face_count"],
            "People": ", ".join(sorted({f["name"] for f in faces if f.get("name")})) or "—",
            "Emotions": ", ".join(str(f["emotion"]).capitalize() for f in faces if f.get("emotion")) or "—",
            "Ages": ", ".join(str(f["age"]) for f in faces if f.get("age") is not None) or "—",
            "Genders": ", ".join(str(f["gender"]) for f in faces if f.get("gender")) or "—",
        })
    return pd.DataFrame(rows)


@st.dialog("Delete this scan?")
def _confirm_delete(user_id: int, scan: dict) -> None:
    st.write(f"The scan from **{scan['created_at'][:16]}** and its image will be permanently deleted.")
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if confirm.button("Delete", type="primary", icon=":material/delete:", width="stretch"):
        storage.delete_scan(user_id, scan["id"])
        ui.flash("Scan deleted.")
        st.rerun()


def _detail(user: dict, scan: dict) -> None:
    with st.container(border=True):
        image_col, info_col = st.columns([1.1, 1], gap="large")
        image = None
        if scan["image_path"] and os.path.exists(scan["image_path"]):
            try:
                image = storage.load_image(scan["image_path"])
            except storage.StorageError:
                image = None
        with image_col:
            if image is not None:
                st.image(analysis.annotate(image, scan["faces"]) if scan["faces"] else image, width="stretch")
            else:
                st.warning("The image file for this scan is missing.", icon=":material/broken_image:")
        with info_col:
            st.subheader(f"Scan #{scan['id']}")
            st.caption(f"{scan['created_at'][:16]} · {_source(scan)}")
            if not scan["faces"]:
                st.caption("No analysis is stored for this scan.")
            for index, face in enumerate(scan["faces"], start=1):
                who = face.get("name") or "Unknown person"
                details = [str(face["emotion"]).capitalize() if face.get("emotion") else None,
                           f"age {face['age']}" if face.get("age") is not None else None,
                           face.get("gender")]
                st.markdown(f"**Face {index}** · {who}  \n{' · '.join(d for d in details if d)}")
            again_col, delete_col = st.columns(2)
            if image is not None and again_col.button(
                    "Analyse again", icon=":material/refresh:", width="stretch",
                    help="Re-run the analysis, e.g. after registering new people."):
                try:
                    with st.spinner("Analysing…"):
                        faces = analysis.analyze_image(image, user["id"])
                    storage.update_scan_faces(user["id"], scan["id"], faces)
                    ui.flash(f"Scan re-analysed: {len(faces)} face(s) found.")
                except Exception:
                    log.exception("Re-analysis failed")
                    ui.flash("The analysis failed.", icon=":material/error:")
                st.rerun()
            if delete_col.button("Delete", icon=":material/delete:", width="stretch"):
                _confirm_delete(user["id"], scan)


def history_page():
    user = session.current_user()
    ui.page_header("History", "Every scan you saved. Select a row to inspect it, filter the list, "
                              "or export it as a spreadsheet.")
    scans = storage.list_scans(user["id"])
    if not scans:
        st.info("No scans saved yet.", icon=":material/history:")
        st.page_link(PAGES["scan"], label="Analyse your first photo", icon=":material/arrow_forward:")
        return

    emotions = sorted({str(f["emotion"]).capitalize() for s in scans for f in s["faces"] if f.get("emotion")})
    names = sorted({f["name"] for s in scans for f in s["faces"] if f.get("name")})
    f1, f2, f3 = st.columns(3)
    pick_emotions = f1.multiselect("Emotion", emotions, placeholder="Any emotion")
    pick_people = f2.multiselect("Person", names, placeholder="Anyone")
    pick_sources = f3.multiselect("Source", sorted({_source(s) for s in scans}), placeholder="Any source")

    def keep(scan: dict) -> bool:
        faces = scan["faces"]
        if pick_emotions and not any(str(f.get("emotion", "")).capitalize() in pick_emotions for f in faces):
            return False
        if pick_people and not any(f.get("name") in pick_people for f in faces):
            return False
        if pick_sources and _source(scan) not in pick_sources:
            return False
        return True

    shown = [s for s in scans if keep(s)]
    if not shown:
        st.info("No scans match these filters.", icon=":material/filter_alt_off:")
        return

    df = _rows(shown)
    event = st.dataframe(df, width="stretch", hide_index=True, on_select="rerun",
                         selection_mode="single-row", key="history_table")
    caption_col, export_col = st.columns([3, 1])
    caption_col.caption(f"{len(shown)} of {len(scans)} scans shown.")
    export_col.download_button("Export CSV", df.to_csv(index=False).encode("utf-8"), "nautilus_scans.csv",
                               "text/csv", icon=":material/download:", width="stretch")

    selected = list(event.selection.rows) if event is not None else []
    if selected and selected[0] < len(shown):
        _detail(user, shown[selected[0]])
    else:
        st.caption("Select a row to see the image and details.")
