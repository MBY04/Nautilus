"""Live camera: real-time face tracking with emotion/age/gender and optional recognition."""
import logging

import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoHTMLAttributes, WebRtcMode, webrtc_streamer

from nautilus import analysis, session, storage, ui
from nautilus.live import LiveDetection

log = logging.getLogger("nautilus.live")

_RTC = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


def live_page():
    user = session.current_user()
    ui.page_header("Live camera",
                   "Faces are tracked in real time and analysed about once a second. "
                   "Choose what to estimate, then press START and allow camera access.")

    streaming = st.session_state.get("streaming", False)
    has_people = any(p["images"] for p in storage.list_people(user["id"]))

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        emotion = c1.toggle("Emotion", value=True, disabled=streaming)
        age = c2.toggle("Age", value=True, disabled=streaming)
        gender = c3.toggle("Gender", value=True, disabled=streaming)
        race = c4.toggle("Ethnicity", value=False, disabled=streaming,
                         help="Off by default. Automated ethnicity estimates are unreliable and sensitive; "
                              "enable only with the consent of everyone on camera.")
        recognise = c5.toggle("Recognise people", value=has_people, disabled=streaming or not has_people,
                              help="Match faces against the people you registered." if has_people
                              else "Register someone on the People page to enable recognition.")
        if streaming:
            st.caption("Stop the camera to change these options.")

    actions = tuple(a for a, on in zip(analysis.ALL_ACTIONS, (emotion, age, gender, race)) if on)
    gallery = None
    if recognise and has_people:
        with st.spinner("Preparing registered faces…"):
            gallery = analysis.build_gallery(user["id"])

    ctx = webrtc_streamer(
        key="live_cam",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: LiveDetection(actions, gallery),
        media_stream_constraints={"video": {"width": 1280, "height": 720, "frameRate": {"ideal": 20}}, "audio": False},
        rtc_configuration=_RTC,
        async_processing=True,
        video_html_attrs=VideoHTMLAttributes(
            style={"width": "100%", "height": "auto", "borderRadius": "12px", "display": "block"},
            autoPlay=True, controls=False, muted=True,
        ),
    )

    if ctx.state.playing != streaming:
        st.session_state.streaming = ctx.state.playing
        st.rerun()

    if ctx.state.playing and ctx.video_processor:
        if st.button("Save snapshot to history", icon=":material/photo_camera:"):
            frame = ctx.video_processor.latest_frame()
            if frame is None:
                st.warning("No frame received yet. Try again in a moment.")
            else:
                try:
                    image = analysis.to_pil(frame)
                    with st.spinner("Analysing snapshot…"):
                        faces = analysis.analyze_image(image, user["id"])
                    if faces:
                        storage.add_scan(user["id"], image, faces, source="live")
                        st.toast(f"Snapshot saved with {len(faces)} face(s).", icon=":material/check_circle:")
                    else:
                        st.warning("No face in that frame, so nothing was saved.")
                except Exception:
                    log.exception("Snapshot failed")
                    st.error("The snapshot could not be analysed.")
