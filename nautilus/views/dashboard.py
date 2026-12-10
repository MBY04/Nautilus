"""Home page: headline numbers, emotion mix, recent activity and shortcuts."""
import datetime as dt
from collections import Counter

import altair as alt
import pandas as pd
import streamlit as st

from nautilus import session, storage, ui
from nautilus.nav import PAGES


def _bar_chart(df: pd.DataFrame, category: str, value: str, horizontal: bool, sort=None, height: int = 260):
    """Single-series bar chart: one hue, thin bars, rounded data ends, hover tooltip, quiet axes."""
    cat_axis = alt.Axis(title=None, labelAngle=0, ticks=False, domain=False, labelPadding=8, labelOverlap=True)
    top = int(df[value].max())
    val_axis = alt.Axis(title=None, format="d", domain=False, ticks=False, gridOpacity=0.35,
                        values=list(range(top + 1)) if top <= 10 else alt.Undefined, tickMinStep=1)
    if horizontal:
        mark = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18, color=ui.accent())
        enc = dict(y=alt.Y(f"{category}:N", sort=sort, axis=cat_axis), x=alt.X(f"{value}:Q", axis=val_axis))
    else:
        mark = alt.Chart(df).mark_bar(cornerRadiusEnd=4, width=alt.RelativeBandSize(0.6), color=ui.accent())
        enc = dict(x=alt.X(f"{category}:N", sort=sort, axis=cat_axis), y=alt.Y(f"{value}:Q", axis=val_axis))
    chart = mark.encode(tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q")], **enc)
    return chart.properties(height=height).configure_view(strokeWidth=0)


def _action(column, key: str, title: str, text: str, label: str) -> None:
    with column.container(border=True):
        st.markdown(f'<p class="nt-action-title">{title}</p><p class="nt-action-text">{text}</p>',
                    unsafe_allow_html=True)
        st.page_link(PAGES[key], label=label, icon=":material/arrow_forward:")


def dashboard_page():
    user = session.current_user()
    scans = storage.list_scans(user["id"])
    people = storage.list_people(user["id"])
    faces = [face for scan in scans for face in scan["faces"]]
    emotions = Counter(str(f["emotion"]).capitalize() for f in faces if f.get("emotion"))

    ui.page_header(f"Welcome back, {user['username']}",
                   "An overview of your scans, the people you have registered and what the analysis found.",
                   eyebrow="Dashboard")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Saved scans", len(scans), border=True)
    k2.metric("Faces analysed", len(faces), border=True)
    k3.metric("People registered", len(people), border=True)
    k4.metric("Most common emotion", emotions.most_common(1)[0][0] if emotions else "—", border=True)

    a1, a2, a3 = st.columns(3)
    _action(a1, "scan", "Analyse a photo", "Upload or capture a picture and read every face in it.", "Start a scan")
    _action(a2, "live", "Live camera", "Track faces and emotions in real time from your webcam.", "Open camera")
    _action(a3, "people", "Register people", "Add reference photos so Nautilus can recognise someone.", "Manage people")

    if not scans:
        st.info("Nothing saved yet. Analyse a photo and save it to see statistics here.",
                icon=":material/insights:")
        return

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader("Emotions detected")
        if emotions:
            df = pd.DataFrame(emotions.most_common(), columns=["Emotion", "Faces"])
            st.altair_chart(_bar_chart(df, "Emotion", "Faces", horizontal=True, sort="-x",
                                       height=max(120, 34 * len(df))), width="stretch")
        else:
            st.caption("No analysed faces in your saved scans yet.")
    with right, st.container(border=True):
        st.subheader("Scans in the last 14 days")
        today = dt.date.today()
        days = [today - dt.timedelta(days=i) for i in range(13, -1, -1)]
        per_day = Counter(scan["created_at"][:10] for scan in scans)
        df = pd.DataFrame({"Day": [d.strftime("%d %b") for d in days],
                           "Scans": [per_day.get(d.isoformat(), 0) for d in days]})
        if df["Scans"].sum():
            st.altair_chart(_bar_chart(df, "Day", "Scans", horizontal=False, sort=None), width="stretch")
        else:
            st.caption("No scans in the last two weeks.")

    st.subheader("Recent scans")
    for column, scan in zip(st.columns(4), scans[:4]):
        with column.container(border=True):
            if scan["image_path"]:
                st.image(scan["image_path"], width="stretch")
            names = [f.get("name") or str(f.get("emotion", "face")).capitalize() for f in scan["faces"]]
            st.caption(f"{scan['created_at'][:16]} · {', '.join(names) if names else 'not analysed'}")
    st.page_link(PAGES["history"], label="Open full history", icon=":material/history:")
