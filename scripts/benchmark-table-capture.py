"""Compare final-frame and three-frame admission on registered synthetic table sequences."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import cv2
import numpy as np

from generate_tagged_table import ANCHORS, SURVEY, draw
from dvidia_training.table_tag_observation import import_table_image


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "benchmarks" / "tagged-table-capture-v01"
# Independent generator coordinates in the robot-base frame.
ZONES = {"left": (.30, -.055), "center": (.40, -.055), "right": (.40, .055), "buffer": (.30, .055)}
OBJECTS = {10: "A", 11: "B", 12: "C"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(data):
    return sha256(data).hexdigest()


def scene(condition, seed, index):
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-.001, .001, (3, 2))
    c_right = (condition == "stable_tidy" or
               (condition in ("zone_change", "recover_zone_change") and index < 2))
    zones = {"A": "left", "B": "center", "C": "right" if c_right else "buffer"}
    if condition == "within_zone_motion":
        offsets[2, 0] = (-.0025, 0., .0025)[index]
    datum_shift = np.array([.007 if condition == "shifted_base_datum" else 0., 0.])
    physical = {obj: (np.array(ZONES[zone]) + offsets[i] + datum_shift).tolist()
                for i, (obj, zone) in enumerate(zones.items())}
    centers = {tag: np.array(xy) + datum_shift for tag, xy in ANCHORS.items()}
    centers.update({tag: physical[obj] for tag, obj in OBJECTS.items()})
    hidden = ((condition in ("middle_occluded", "recover_occlusion") and index == 1)
              or (condition == "last_occluded" and index == 2))
    if hidden:
        del centers[12]
    view = 0 if condition == "frozen_replay" else index
    pixels = draw(centers, moved_camera=condition == "stable_moving_camera" and view % 2 == 1)
    # A separate small projective change per seed and view breaks dependence on
    # the two example camera poses. The same camera perturbations apply to both policies.
    jitter = np.random.default_rng(seed + 211 * view)
    corners = np.float32([[0, 0], [959, 0], [959, 719], [0, 719]])
    projection = cv2.getPerspectiveTransform(corners, corners + jitter.uniform(-11, 11, (4, 2)).astype(np.float32))
    pixels = cv2.warpPerspective(pixels, projection, (960, 720), flags=cv2.INTER_NEAREST, borderValue=255)
    pixels = np.where(pixels < 128, 3 + view, 250 - view).astype(np.uint8)
    return pixels, {"centers_xy_m": physical, "zones": zones, "c_tag_visible": not hidden,
                    "physical_datum_shift_x_m": float(datum_shift[0])}


def generate_case(folder, kind, seed, count):
    folder.mkdir(parents=True)
    paths, truths = [], []
    for i in range(count):
        image, truth = scene(kind, seed, i)
        path = folder / f"{i}.png"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, (1, 5, 9)[i % 3]]):
            raise OSError("Could not write a synthetic frame.")
        truths.append({**truth, "index": i, "png_sha256": digest(path.read_bytes()),
                       "pixels_sha256": digest(image.tobytes())})
        paths.append(path)
    return paths, truths


def estimate_metrics(observation, truth):
    if observation is None:
        return {"zones_correct": None, "max_center_error_mm": None}
    centers = observation["centers_xy_m"]
    errors = [math.dist(centers[obj], pos) * 1000 for obj, pos in truth["centers_xy_m"].items()]
    return {"zones_correct": observation["initial"] == truth["zones"],
            "max_center_error_mm": max(errors)}


def single_decision(paths, survey, truths):
    started = perf_counter_ns()
    try:
        obs = import_table_image(paths[-1], survey)
        reason = None
    except ValueError as exc:
        obs, reason = None, str(exc)
    wall_ms = (perf_counter_ns() - started) / 1e6
    return {"accepted": obs is not None, "accepted_index": len(paths) - 1 if obs else None,
            "wall_ms": wall_ms, "reason": reason, **estimate_metrics(obs, truths[-1])}


def burst_decision(paths, survey, truths, output):
    from dvidia_training.table_capture import capture_table_burst
    started = perf_counter_ns()
    receipt = capture_table_burst(survey, output, frames=paths)
    wall_ms = (perf_counter_ns() - started) / 1e6
    index = receipt["accepted_frame_index"]
    obs = receipt["observation"]
    accepted = receipt["status"] == "accepted"
    if accepted and (obs["image_sha256"] != truths[index]["png_sha256"]
                     or obs["survey_sha256"] != digest(survey.read_bytes())):
        raise ValueError("Selected image or survey does not match registered input.")
    return {"accepted": accepted, "accepted_index": index, "wall_ms": wall_ms,
            "timing": receipt["timing"], "receipt_sha256": digest((output / "receipt.json").read_bytes()),
            "reason": receipt.get("reason"), **estimate_metrics(obs, truths[index] if accepted else truths[-1])}


def percentiles(values):
    return {"n": len(values), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95))}


def summarize(rows):
    fixed = [row for row in rows if row["stratum"] == "fixed"]
    recovery = [row for row in rows if row["stratum"] == "recovery"]
    stats, labels = {}, {(True, True): "true_accept", (False, True): "false_accept",
                         (False, False): "true_refuse", (True, False): "false_refuse"}
    for policy in ("single", "burst"):
        counts = Counter(labels[row["expected_admit"], row[policy]["accepted"]] for row in fixed)
        errors = [r[policy]["max_center_error_mm"] for r in fixed if r["expected_admit"] and r[policy]["accepted"]]
        stats[policy] = {"counts": {name: counts[name] for name in labels.values()},
                         "call_wall_ms": percentiles([r[policy]["wall_ms"] for r in fixed]),
                         "max_center_error_on_true_accept_mm": max(errors) if errors else None}
    return {
        "schema": "dvidia.table-capture-benchmark/v1", "fixed_windows": len(fixed),
        "supported_fixed_windows": sum(r["expected_admit"] for r in fixed),
        "policies": stats,
        "burst_improves_decision": sum(r["burst"]["accepted"] == r["expected_admit"]
                                       and r["single"]["accepted"] != r["expected_admit"] for r in fixed),
        "burst_worsens_decision": sum(r["single"]["accepted"] == r["expected_admit"]
                                      and r["burst"]["accepted"] != r["expected_admit"] for r in fixed),
        "burst_internal_decision_ms": percentiles([r["burst"]["timing"]["decision_wall_ms"] for r in fixed]),
        "recovery_windows": len(recovery), "exact_recovery_index": sum(
            r["burst"]["accepted_index"] == r["expected_index"] for r in recovery),
        "exposure_to_decision_ms": None,
        "software": {"python": platform.python_version(), "platform": platform.system(),
                     "os_release": platform.mac_ver()[0] or platform.release(), "arch": platform.machine(),
                     "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(), "numpy": np.__version__},
    }


def archive_inputs(out):
    with ZipFile(out / "inputs.zip", "x") as archive:
        for path in sorted((out / "inputs").rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(out / "inputs").as_posix()
            item = ZipInfo(name, (2026, 12, 6, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            archive.writestr(item, path.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(out / "receipts.zip", "x") as archive:
        for path in sorted((out / "captures").glob("*/receipt.json")):
            archive.write(path, path.relative_to(out / "captures"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New results directory.")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    survey = inputs / "survey.json"
    write_json(survey, SURVEY)
    registration = STUDY / "registration.json"
    protocol = json.loads(registration.read_text())
    total, rows = 0, []
    with (out / "cases.jsonl").open("x") as writer:
        for seed in protocol["group_seeds"]:
            for spec in protocol["fixed_windows"] + protocol["recovery"]:
                condition = spec["id"]
                recovery = "earliest_valid_zero_based" in spec
                case = f"{seed}-{condition}"
                paths, truths = generate_case(inputs / case, condition, seed, 5 if recovery else 3)
                folder = out / "captures" / case
                folder.parent.mkdir(exist_ok=True)
                row = {"id": case, "group_seed": seed, "condition": condition,
                       "stratum": "recovery" if recovery else "fixed",
                       "expected_admit": spec.get("expected_admit", True),
                       "expected_index": spec.get("earliest_valid_zero_based",
                                                  2 if spec.get("expected_admit") else None),
                       "frames": truths, "single": None}
                if not recovery and total % 2 == 0:
                    row["single"] = single_decision(paths, survey, truths)
                row["burst"] = burst_decision(paths, survey, truths, folder)
                if not recovery and row["single"] is None:
                    row["single"] = single_decision(paths, survey, truths)
                writer.write(json.dumps(row, allow_nan=False) + "\n")
                writer.flush()
                rows.append(row)
                total += int(not recovery)
    summary = summarize(rows)
    archive_inputs(out)
    summary.update(registration_sha256=digest(registration.read_bytes()),
                   cases_sha256=digest((out / "cases.jsonl").read_bytes()),
                   inputs_zip_sha256=digest((out / "inputs.zip").read_bytes()),
                   receipts_zip_sha256=digest((out / "receipts.zip").read_bytes()),
                   source_sha256={name: digest((ROOT / name).read_bytes()) for name in (
                       "src/dvidia_training/table_capture.py", "src/dvidia_training/table_tag_observation.py",
                       "scripts/generate_tagged_table.py", "scripts/benchmark-table-capture.py")})
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
