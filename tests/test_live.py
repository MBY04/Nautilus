from nautilus.live import FaceTracker, iou, result_lines


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert 0.3 < iou((0, 0, 10, 10), (5, 0, 10, 10)) < 0.34


def test_tracker_keeps_ids_while_faces_move():
    tracker = FaceTracker(timeout=0.75)
    a, b = tracker.update([(100, 100, 80, 80), (400, 100, 80, 80)], now=0.0)
    assert a != b
    # Both drift a little (crossing what used to be a 150px grid boundary): ids are stable.
    assert tracker.update([(140, 110, 80, 80), (430, 95, 80, 80)], now=0.1) == [a, b]
    # Order of detections does not matter.
    assert tracker.update([(435, 95, 80, 80), (150, 112, 80, 80)], now=0.2) == [b, a]


def test_tracker_drops_stale_tracks_and_creates_new_ones():
    tracker = FaceTracker(timeout=0.75)
    (a,) = tracker.update([(100, 100, 80, 80)], now=0.0)
    assert tracker.update([], now=0.5) == [] and a in tracker.tracks
    tracker.update([], now=1.0)
    assert a not in tracker.tracks
    (b,) = tracker.update([(100, 100, 80, 80)], now=1.1)
    assert b != a


def test_tracker_does_not_assign_one_track_to_two_faces():
    tracker = FaceTracker()
    (a,) = tracker.update([(100, 100, 80, 80)], now=0.0)
    ids = tracker.update([(102, 100, 80, 80), (110, 100, 80, 80)], now=0.1)
    assert len(set(ids)) == 2 and a in ids


def test_result_lines_only_show_enabled_attributes():
    assert result_lines({"emotion": "happy"}) == ["happy"]
    assert result_lines({"emotion": "happy", "age": 30, "gender": "Man", "name": "Jane"}) == ["Jane", "happy | 30 | Man"]
    assert result_lines({"name": None}) == []
    assert result_lines({}) == []


def _frame(bgr):
    import av

    return av.VideoFrame.from_ndarray(bgr, format="bgr24")


def test_processor_handles_frames_without_faces_and_shuts_down_cleanly():
    import numpy as np

    from nautilus.live import LiveDetection

    blank = np.full((360, 640, 3), 80, dtype=np.uint8)
    processor = LiveDetection(actions=(), gallery=None)  # no models needed
    try:
        for _ in range(25):  # more than the frame buffer
            out = processor.recv(_frame(blank.copy())).to_ndarray(format="bgr24")
        assert out.shape == blank.shape and np.array_equal(out, blank)
        assert len(processor._frames) <= 18
        assert np.array_equal(processor.latest_frame(), blank)
    finally:
        processor.on_ended()
        processor.on_ended()  # idempotent
    # Frames arriving after shutdown are passed through instead of crashing.
    assert processor.recv(_frame(blank.copy())).to_ndarray(format="bgr24").shape == blank.shape


def test_processor_labels_a_real_face_without_polluting_analysis_frames():
    """Needs local face samples (see test_analysis.py)."""
    import time

    import cv2
    import numpy as np
    import pytest

    from nautilus.live import LiveDetection
    from tests.test_analysis import _SAMPLES

    if len(_SAMPLES) < 2:
        pytest.skip("no local face samples")
    base = cv2.resize(cv2.imread(str(_SAMPLES[1])), (1280, 720))
    processor = LiveDetection(actions=("emotion",), gallery=None)
    try:
        deadline, lines, out = time.time() + 90, [], base
        while time.time() < deadline and not lines:
            out = processor.recv(_frame(base.copy())).to_ndarray(format="bgr24")
            time.sleep(0.04)
            lines = [t.lines for t in processor._tracker.tracks.values() if t.lines]
        assert lines, "the face was never analysed"
        assert all(" | " not in line for group in lines for line in group)  # only emotion was enabled
        assert not np.array_equal(out, base)                               # box and label were drawn
        assert all(np.array_equal(f, base) for f in processor._frames.values())  # buffer stays clean
    finally:
        processor.on_ended()
