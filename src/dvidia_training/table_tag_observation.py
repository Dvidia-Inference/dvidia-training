"""Read the supported tabletop layout from one explicitly surveyed, tagged PNG."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from .tidy_table_native import SLOTS, TOP_Z

FIT_TAGS = (0, 1, 2, 3)
CHECK_TAG = 4
BASE_WITNESS_TAG = 5
OBJECT_TAGS = {10: "A", 11: "B", 12: "C"}
MAX_WORLD_ERROR_M = .0015
MAX_PIXEL_ERROR = 2.


def _read(path, limit):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Select a regular image or survey within its file size limit.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("The selected file exceeds its size limit.")
    return raw


def _values(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "ufi" or not np.isfinite(array).all():
        raise ValueError(f"Invalid numeric {name} in the camera survey.")
    return array.astype(np.float64)


def _corners(center, side):
    # Code upright in robot base XY, clockwise starting at its printed top left.
    return center + side / 2 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])


def _survey(raw, width, height):
    try:
        data = json.loads(raw)
        if (data["schema"] != "dvidia.table-tag-survey/v1" or data["frame"] != "robot_base"
                or data["source"] not in ("synthetic_fixture", "measured")
                or data["image_size_px"] != [width, height] or data["tag_plane_z_m"] != TOP_Z):
            raise ValueError("Survey frame, image dimensions, tag plane or provenance differ.")
        size = _values(data["tag_side_m"], (), "printed tag side").item()
        if not .012 <= size <= .035:
            raise ValueError("Use markers between 12 and 35 mm that fit on the cube tops.")
        centers = data["anchor_centers_xy_m"]
        if set(centers) != {str(idx) for idx in (*FIT_TAGS, CHECK_TAG)}:
            raise ValueError("The survey needs positions for anchor IDs 0 through 4.")
        world = {idx: _corners(_values(centers[str(idx)], (2,), "anchor position"), size)
                 for idx in (*FIT_TAGS, CHECK_TAG)}
        if "base_witness_center_xy_m" in data:
            center = _values(data["base_witness_center_xy_m"], (2,), "independent base marker position")
            world[BASE_WITNESS_TAG] = _corners(center, size)
        fx, fy, cx, cy = _values(data["intrinsics_fx_fy_cx_cy"], (4,), "intrinsics")
        if min(fx, fy) <= 0 or not (0 <= cx < width and 0 <= cy < height):
            raise ValueError("Invalid focal length or principal point.")
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        distortion = _values(data["distortion_k1_k2_p1_p2_k3"], (5,), "distortion")
    except (KeyError, TypeError, UnicodeDecodeError, RecursionError, OverflowError) as exc:
        raise ValueError("The table camera survey is incomplete or invalid.") from exc
    return data, world, matrix, distortion, size


def import_table_image(image_path, survey_path):
    """Register one recorded PNG, withhold a surveyed tag, and locate three cube tags."""
    started = perf_counter()
    observation = import_table_png(_read(image_path, 32 * 1024 * 1024), _read(survey_path, 65536))
    observation["import_wall_ms"] = (perf_counter() - started) * 1000
    return observation


def import_table_png(raw, survey_raw, *, pixel_digest=False):
    """Register frozen image and survey bytes. Digest decoded grayscale on request."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install the observations extra to read a tagged camera image.") from exc
    started = perf_counter()
    if len(raw) < 33 or raw[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError("Provide a lossless PNG from the calibrated camera.")
    w, h = struct.unpack_from(">II", raw, 16)
    if not (64 <= min(w, h) and max(w, h) <= 8192 and w*h <= 16_777_216):
        raise ValueError("Unsupported camera image dimensions.")
    survey, world, matrix, distortion, side = _survey(survey_raw, w, h)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape != (h, w):
        raise ValueError("Unreadable camera image.")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(image)
    ids = [] if ids is None else ids.flatten().tolist()
    if len(ids) != len(set(ids)):
        raise ValueError("A tag ID appears more than once in the image.")
    if BASE_WITNESS_TAG in world and BASE_WITNESS_TAG not in ids:
        raise ValueError("The independently surveyed robot-base marker (ID 5) is missing.")
    if set(ids) != set(world) | set(OBJECT_TAGS):
        raise ValueError("A reference, check or block tag is missing or unexpected.")
    pixels = {idx: cv2.undistortPoints(points.astype(np.float64), matrix, distortion, P=matrix)
              .reshape(4, 2) for idx, points in zip(ids, corners)}
    # Estimate the map in undistorted pixels; tag 4 is excluded from fitting.
    fit_world = np.concatenate([world[i] for i in FIT_TAGS])
    fit_pixels = np.concatenate([pixels[i] for i in FIT_TAGS])
    hull = cv2.convexHull(fit_world.astype(np.float32))
    checks = [points.mean(axis=0) for idx, points in world.items() if idx not in FIT_TAGS]
    if any(cv2.pointPolygonTest(hull, tuple(xy), False) < 0 for xy in [*SLOTS.values(), *checks]):
        raise ValueError("The fitted anchor frame must surround the work zones and check tag.")
    forward, _ = cv2.findHomography(fit_world, fit_pixels, method=0)
    if forward is None or not np.isfinite(forward).all() or np.linalg.cond(forward) > 1e8:
        raise ValueError("Tag observations cannot constrain the table plane.")
    inverse = np.linalg.inv(forward)

    def project(points, transform):
        return cv2.perspectiveTransform(points.reshape(-1, 1, 2), transform).reshape(-1, 2)

    errors = {}
    for idx, expected in world.items():
        mm = np.linalg.norm(project(pixels[idx], inverse) - expected, axis=1) * 1000
        px = np.linalg.norm(project(expected, forward) - pixels[idx], axis=1)
        if not np.isfinite(mm).all() or not np.isfinite(px).all():
            raise ValueError("Invalid table camera registration.")
        errors[str(idx)] = {"max_mm": float(max(mm)), "max_px": float(max(px))}
        if max(mm) > MAX_WORLD_ERROR_M * 1000 or max(px) > MAX_PIXEL_ERROR:
            if idx == BASE_WITNESS_TAG:
                raise ValueError("The robot-base marker disagrees with the table survey. Check the board and base mounting.")
            raise ValueError(f"Tag {idx} failed the independent table check or anchor fit.")
    # Leave at least the observed anchor-fit discrepancy inside the tested envelope.
    # This margin describes registration agreement, not absolute physical accuracy.
    margin_m = max(item["max_mm"] for item in errors.values()) / 1000
    layout, offsets, centers = {}, {}, {}
    for idx, name in OBJECT_TAGS.items():
        points = project(pixels[idx], inverse)
        center = points.mean(axis=0)
        if not np.isfinite(points).all():
            raise ValueError("Invalid block location.")
        edge = points[1] - points[0]
        yaw = math.degrees(math.atan2(edge[1], edge[0]))
        aligned_yaw = (yaw + 45) % 90 - 45
        expected = _corners(center, side)
        corner_error = min(np.linalg.norm(points - np.roll(expected, shift, axis=0), axis=1).max()
                           for shift in range(4))
        if abs(aligned_yaw) > 3 or corner_error > MAX_WORLD_ERROR_M:
            raise ValueError(f"Block {name} tag shape or orientation differs from the upright cube profile.")
        zone = min(SLOTS, key=lambda slot: math.dist(center, SLOTS[slot]))
        offset = center - SLOTS[zone]
        if np.max(np.abs(offset)) + margin_m > .004:
            raise ValueError(f"Block {name} exceeds the supported 4 mm envelope with registration margin.")
        layout[name], offsets[name], centers[name] = zone, offset.tolist(), center.tolist()
    if len(set(layout.values())) != len(layout):
        raise ValueError("Two blocks map to the same zone.")
    observation = {"schema": "dvidia.table-tag-observation/v1", "initial": layout, "offsets_xy": offsets,
            "centers_xy_m": centers, "observation_source": "recorded_tagged_png",
            "survey_source": survey["source"], "image_sha256": hashlib.sha256(raw).hexdigest(),
            "survey_sha256": hashlib.sha256(survey_raw).hexdigest(), "registration_errors": errors,
            "fit_anchor_ids": list(FIT_TAGS), "independent_check_id": CHECK_TAG, "envelope_margin_m": margin_m,
            "image_size_px": [w, h], "exposure_age_ms": None,
            "import_wall_ms": (perf_counter() - started) * 1000}
    if BASE_WITNESS_TAG in world:
        observation["base_witness"] = {"id": BASE_WITNESS_TAG, **errors[str(BASE_WITNESS_TAG)]}
    if pixel_digest:
        observation["pixel_sha256"] = hashlib.sha256(image).hexdigest()
    return observation
