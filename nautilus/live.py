"""WebRTC video processor: real-time face tracking with periodic attribute analysis.

Runs on streamlit-webrtc worker threads, so nothing here may touch Streamlit APIs.
"""
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import av
import cv2
import mediapipe as mp
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from nautilus import analysis, config

log = logging.getLogger("nautilus.live")

TRACK_TIMEOUT = 0.75     # seconds a face may go undetected before its track is dropped
ANALYZE_INTERVAL = 0.8   # minimum seconds between two analyses of the same face
FRAME_BUFFER = 18        # raw frames kept while MediaPipe processes them asynchronously


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


@dataclass
class Track:
    box: tuple[int, int, int, int]
    last_seen: float
    last_analyzed: float = 0.0
    lines: list[str] = field(default_factory=list)  # label lines drawn above the box
    result: dict = field(default_factory=dict)


class FaceTracker:
    """Assigns stable ids to detections across frames by box overlap."""

    def __init__(self, timeout: float = TRACK_TIMEOUT):
        self.timeout = timeout
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, boxes: list[tuple[int, int, int, int]], now: float) -> list[int]:
        """Match boxes to tracks; returns the track id for each box, in order."""
        ids, free = [], set(self.tracks)
        for box in boxes:
            best_id, best_overlap = None, 0.2
            for track_id in free:
                overlap = iou(box, self.tracks[track_id].box)
                if overlap > best_overlap:
                    best_id, best_overlap = track_id, overlap
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                self.tracks[best_id] = Track(box, now)
            else:
                free.discard(best_id)
                self.tracks[best_id].box = box
                self.tracks[best_id].last_seen = now
            ids.append(best_id)
        for track_id in [t for t, tr in self.tracks.items() if now - tr.last_seen > self.timeout]:
            del self.tracks[track_id]
        return ids


def result_lines(result: dict) -> list[str]:
    """Label lines for an analysis result: name first, then the enabled attributes."""
    attributes = [str(result[k]) for k in ("emotion", "age", "gender", "race") if result.get(k) is not None]
    return [l for l in (result.get("name"), " | ".join(attributes)) if l]


class LiveDetection(VideoProcessorBase):
    def __init__(self, actions=analysis.DEFAULT_ACTIONS, gallery: analysis.Gallery | None = None):
        self.actions = tuple(actions)
        self.gallery = gallery if gallery is not None and len(gallery) else None
        self._enabled = bool(self.actions) or self.gallery is not None

        self._lock = threading.Lock()
        self._tracker = FaceTracker()
        self._frames: OrderedDict[int, np.ndarray] = OrderedDict()
        self._last_frame: np.ndarray | None = None
        self._last_timestamp = 0
        self._busy = False
        self._ready = not self._enabled
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nautilus-live")

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(config.BLAZEFACE_SHORT)),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            min_detection_confidence=analysis.MIN_DETECTION_CONFIDENCE,
            result_callback=self._on_detection,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)
        if self._enabled:
            self._pool.submit(self._warmup)

    # --- worker thread ---

    def _warmup(self) -> None:
        try:
            analysis.warmup(self.actions, embed=self.gallery is not None)
        except Exception:
            log.exception("Model warm-up failed")
        finally:
            with self._lock:
                self._ready = True

    def _analyze(self, track_id: int, crop: np.ndarray) -> None:
        try:
            result = analysis.analyze_crop(crop, self.actions)
            if self.gallery is not None:
                match = analysis.identify(analysis.embed_crop(crop), self.gallery)
                result["name"] = match["name"] if match else None
            with self._lock:
                track = self._tracker.tracks.get(track_id)
                if track:
                    track.result = result
                    track.lines = result_lines(result)
        except Exception:
            log.exception("Live analysis failed")  # keep the previous label
        finally:
            with self._lock:
                self._busy = False

    # --- MediaPipe callback thread ---

    def _on_detection(self, result, output_image, timestamp_ms: int) -> None:
        try:
            now = time.time()
            with self._lock:
                frame = self._frames.get(timestamp_ms)
                if frame is None:
                    return
                height, width = frame.shape[:2]
                detections = [analysis.detection_from_mediapipe(d, width, height) for d in result.detections]
                detections = [d for d in detections if d]
                ids = self._tracker.update([d.box for d in detections], now)

                job = None
                if self._enabled and self._ready and not self._busy and ids:
                    # Analyse the face that has waited longest.
                    track_id, det = min(zip(ids, detections),
                                        key=lambda pair: self._tracker.tracks[pair[0]].last_analyzed)
                    track = self._tracker.tracks[track_id]
                    if now - track.last_analyzed >= ANALYZE_INTERVAL:
                        track.last_analyzed = now
                        self._busy = True
                        job = (track_id, det)
            if job:
                crop = analysis.crop_face(frame, job[1])
                self._pool.submit(self._analyze, job[0], crop)
        except Exception:
            log.exception("Detection callback failed")
            with self._lock:
                self._busy = False

    # --- WebRTC thread ---

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        out = img.copy()  # draw on a copy so analysis always sees the clean frame

        try:
            with self._lock:
                # MediaPipe requires strictly increasing timestamps.
                timestamp = max(int(time.time() * 1000), self._last_timestamp + 1)
                self._last_timestamp = timestamp
                self._frames[timestamp] = img
                self._last_frame = img
                while len(self._frames) > FRAME_BUFFER:
                    self._frames.popitem(last=False)
                closed = self._closed
            if not closed:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self._detector.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
        except Exception:
            log.exception("Frame submission failed")

        with self._lock:
            tracks = [(t.box, list(t.lines), bool(t.result)) for t in self._tracker.tracks.values()]
            ready = self._ready

        unit = max(out.shape[:2]) / 1000
        scale, thickness = max(0.5, 0.6 * unit), max(1, int(round(2 * unit)))
        for (x, y, w, h), lines, analysed in tracks:
            cv2.rectangle(out, (x, y), (x + w, y + h), analysis.ACCENT_BGR, thickness + 1)
            if self._enabled and not analysed:
                lines = ["Analysing..." if ready else "Loading models..."]
            analysis.draw_label(out, lines, x, y, scale, thickness)

        return av.VideoFrame.from_ndarray(out, format="bgr24")

    # --- lifecycle / page access ---

    def latest_frame(self) -> np.ndarray | None:
        """Most recent clean camera frame (BGR), for snapshots."""
        with self._lock:
            return None if self._last_frame is None else self._last_frame.copy()

    def on_ended(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
        try:
            self._detector.close()
        except Exception:
            log.debug("Detector close failed", exc_info=True)
