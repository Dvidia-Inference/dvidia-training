"""Acquire a stable surveyed tabletop observation from a camera or a short local PNG replay."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from time import perf_counter_ns
import uuid

from .table_tag_observation import _read, _survey, import_table_png

SCHEMA = "dvidia.table-capture/v1"
MAX_FRAMES = 9
WINDOW = 3
MAX_DRIFT_MM = 1.5
MAX_CAMERA_WALL_MS = 5000.
PNG_LIMIT = 32 * 1024 * 1024
SURVEY_LIMIT = 65536
WINDOW_FILES = ("window/first.png", "window/second.png", "frame.png")


def _check_id(value):
    if not isinstance(value, str) or len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid table capture identifier.")
    return value


def _receipt_digest(record):
    fields = {k: v for k, v in record.items() if k != "record_sha256"}
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _same_positions(current, saved):
    # The receipt digest checks local byte consistency. Permit 10 micrometres
    # of numerical variation when another OpenCV build registers those same bytes.
    if not isinstance(saved, dict) or current.keys() != saved.keys():
        return False
    return all(isinstance(saved[obj], list) and len(saved[obj]) == 2
               and all(type(x) in (int, float) and math.isfinite(x) for x in saved[obj])
               and math.dist(xy, saved[obj]) <= .00001 for obj, xy in current.items())


def _window_decision(observations):
    if len(observations) < WINDOW:
        return "waiting_for_frames", None
    if len({o["pixel_sha256"] for o in observations}) != WINDOW:
        return "duplicate_pixels", None
    if any(o["initial"] != observations[0]["initial"] for o in observations[1:]):
        return "zone_change", None
    spread = max(1000 * math.dist(a["centers_xy_m"][obj], b["centers_xy_m"][obj])
                 for a, b in combinations(observations, 2) for obj in a["initial"])
    return ("stable" if spread <= MAX_DRIFT_MM else "position_drift"), spread


def _capture_survey(raw):
    try:
        survey = json.loads(raw)
        size = survey["image_size_px"]
        if (not isinstance(size, list) or len(size) != 2 or any(type(n) is not int for n in size)
                or min(size) < 64 or max(size) > 8192 or math.prod(size) > 16_777_216):
            raise ValueError("Unsupported survey image dimensions.")
        _survey(raw, *size)
    except (KeyError, TypeError, UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid tabletop survey.") from exc
    return size, survey["source"]


def capture_table_burst(survey_path, output_dir, *, camera=None, frames=None, capture_id=None):
    """Persist the first three-frame agreement, or a refusal. Output must be new."""
    if (camera is None) == (frames is None):
        raise ValueError("Select a local camera index or a replay of one to nine PNGs.")
    if camera is not None and (type(camera) is not int or not 0 <= camera <= 2**31-1):
        raise ValueError("Select a nonnegative local OpenCV camera index.")
    if frames is not None and (not isinstance(frames, (list, tuple)) or not 1 <= len(frames) <= MAX_FRAMES):
        raise ValueError("Supply one to nine replay PNGs.")
    identity = uuid.uuid4().hex if capture_id is None else _check_id(capture_id)
    output = Path(output_dir).expanduser()
    started = perf_counter_ns()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install the observations extra for tagged table capture.") from exc

    def elapsed_ms():
        return (perf_counter_ns() - started) / 1e6

    survey = _read(Path(survey_path).expanduser(), SURVEY_LIMIT)
    (width, height), survey_source = _capture_survey(survey)
    output.mkdir(parents=True, exist_ok=False)
    (output / "survey.json").write_bytes(survey)
    live = camera is not None
    source = "camera" if live else "replay"
    events = []
    window = deque(maxlen=WINDOW)
    observation = accepted_index = last_delivered_ms = None
    reason = "insufficient_stable_frames"
    with ExitStack() as resources:
        if live:
            count, reason = 0, "camera_unavailable"
            try:
                device = cv2.VideoCapture(camera)
                resources.callback(device.release)
                if device.isOpened():
                    device.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    device.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    count = MAX_FRAMES
            except cv2.error:
                pass
        else:
            count = len(frames)
        for index in range(count):
            if live and elapsed_ms() > MAX_CAMERA_WALL_MS:
                reason = "camera_deadline"
                break
            event = {"index":index, "read_started_ms":elapsed_ms(), "delivered_ms":None,
                     "image_sha256":None, "pixel_sha256":None, "registration_valid":False}
            events.append(event)
            last_delivered_ms = None
            try:
                if live:
                    ok, image = device.read()
                    if not ok or image is None:
                        raise ValueError("The camera did not return a frame.")
                    last_delivered_ms = event["delivered_ms"] = elapsed_ms()
                    if image.shape[:2] != (height, width) or image.dtype.name != "uint8":
                        raise ValueError("The camera frame differs from the surveyed size or 8-bit format.")
                    encoded, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not encoded or buffer.nbytes > PNG_LIMIT:
                        raise ValueError("Could not preserve a bounded camera PNG.")
                    raw = buffer.tobytes()
                else:
                    raw = _read(Path(frames[index]).expanduser(), PNG_LIMIT)
                    last_delivered_ms = event["delivered_ms"] = elapsed_ms()
                event["image_sha256"] = sha256(raw).hexdigest()
                current = import_table_png(raw, survey, pixel_digest=True)
            except (ValueError, cv2.error, OSError) as exc:
                window.clear()
                detail = exc.strerror if isinstance(exc, OSError) else str(exc)
                event.update(reason="frame_rejected", detail=(detail or "Frame read failed.")[:300], checked_ms=elapsed_ms())
                reason = "frame_rejected"
                continue
            event.update(registration_valid=True, pixel_sha256=current["pixel_sha256"],
                         initial=current["initial"], centers_xy_m=current["centers_xy_m"])
            window.append((current, raw))
            decision, spread = _window_decision([o for o, _ in window])
            event.update(reason=decision, window_spread_mm=spread, checked_ms=elapsed_ms())
            reason = decision
            if live and event["checked_ms"] > MAX_CAMERA_WALL_MS:
                event["reason"] = reason = "camera_deadline"
                break
            if decision == "stable":
                observation, accepted_index = current, index
                break
        decision_ms = elapsed_ms()

    if observation is not None:
        (output / "window").mkdir()
        for (_, raw), name in zip(window, WINDOW_FILES):
            (output / name).write_bytes(raw)
    record = {
        "schema":SCHEMA, "id":identity, "source":source, "camera_index":camera,
        "status":"accepted" if observation is not None else "refused", "reason":reason,
        "max_frames":MAX_FRAMES, "stable_frames":WINDOW, "max_center_drift_mm":MAX_DRIFT_MM,
        "survey_source":survey_source, "camera_deadline_ms":MAX_CAMERA_WALL_MS if live else None,
        "survey_sha256":sha256(survey).hexdigest(), "frames":events, "accepted_frame_index":accepted_index,
        "image_sha256":observation["image_sha256"] if observation else None, "observation":observation,
        "timing":{"clock":"host_monotonic_relative_ms", "start":"capture_request_after_argument_validation",
                  "delivery":"opencv_read_return" if live else "file_read_complete",
                  "decision_wall_ms":decision_ms,
                  "last_delivery_to_decision_ms":decision_ms-last_delivered_ms if last_delivered_ms is not None else None,
                  "exposure_to_decision_ms":None},
    }
    record["record_sha256"] = _receipt_digest(record)
    # Publish the receipt after the survey and all accepted image bytes are available.
    temporary = output / ".receipt.tmp"
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    temporary.replace(output / "receipt.json")
    return record


def load_table_capture(path, *, expected_id=None):
    """Recheck stored pixels, survey, stability and final observation before use."""
    folder = Path(path).expanduser()
    record = json.loads(_read(folder / "receipt.json", 128 * 1024))
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError("Unrecognized table capture receipt.")
    if record.get("record_sha256") != _receipt_digest(record):
        raise ValueError("The capture receipt differs from its recorded digest.")
    identity = _check_id(record.get("id"))
    if expected_id is not None and identity != expected_id:
        raise ValueError("The table capture identifier differs from its receipt.")
    if record.get("status") != "accepted":
        raise ValueError("This table capture has no accepted frame.")
    idx, events = record.get("accepted_frame_index"), record.get("frames")
    if (record.get("reason") != "stable" or record.get("source") not in ("camera", "replay")
            or record.get("max_frames") != MAX_FRAMES or record.get("stable_frames") != WINDOW
            or record.get("max_center_drift_mm") != MAX_DRIFT_MM or type(idx) is not int
            or not WINDOW-1 <= idx < MAX_FRAMES or not isinstance(events, list) or len(events) != idx+1):
        raise ValueError("Invalid frame history in table capture.")
    survey = _read(folder / "survey.json", SURVEY_LIMIT)
    if sha256(survey).hexdigest() != record.get("survey_sha256"):
        raise ValueError("The survey differs from the capture receipt.")
    observations = []
    for index, filename in enumerate(WINDOW_FILES, start=idx+1-WINDOW):
        event = events[index]
        raw = _read(folder / filename, PNG_LIMIT)
        if (not isinstance(event, dict) or event.get("index") != index
                or event.get("registration_valid") is not True or sha256(raw).hexdigest() != event.get("image_sha256")):
            raise ValueError("The frame differs from the table capture receipt.")
        observed = import_table_png(raw, survey, pixel_digest=True)
        if (observed["pixel_sha256"] != event.get("pixel_sha256") or observed["initial"] != event.get("initial")
                or not _same_positions(observed["centers_xy_m"], event.get("centers_xy_m"))):
            raise ValueError("The observed image differs from its frame record.")
        observations.append(observed)
    current, saved = observations[-1], record.get("observation")
    if _window_decision(observations)[0] != "stable" or current["image_sha256"] != record.get("image_sha256"):
        raise ValueError("The stored capture no longer satisfies the stability check.")
    if (not isinstance(saved, dict) or not _same_positions(current["centers_xy_m"], saved.get("centers_xy_m"))
            or current["survey_source"] != record.get("survey_source")
            or any(saved.get(key) != current[key] for key in
                   ("schema", "initial", "image_sha256", "survey_sha256", "pixel_sha256", "image_size_px"))):
        raise ValueError("The accepted observation differs from the capture receipt.")
    return record, current
