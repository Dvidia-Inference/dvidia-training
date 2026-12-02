"""Measure a wheel's installed preview command and resident worker on two synthetic PNGs."""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
from dvidia_training.tidy_table_studio import table_worker


def elapsed(start):
    return (perf_counter() - start) * 1000


def summary(values):
    return {key: round(float(np.percentile(values, q)), 4)
            for key, q in (("p50", 50), ("p95", 95))}


def check(row, name):
    expected = [{"object": "C", "from": "buffer", "to": "right"}] if name == "example" else []
    if (row["plan"]["moves"] != expected or row["executed"] is not False
            or row["scene_setup"]["mode"] != "not_requested"):
        raise RuntimeError(f"Unexpected plan or execution for {name}")
    observed = row["photo_intake"]["observation"]
    if observed["survey_source"] != "synthetic_fixture" or observed["exposure_age_ms"] is not None:
        raise RuntimeError("Fixture provenance or camera-age scope differs")
    known = {"A": [.3012, -.0556], "B": [.3990, -.0535],
             "C": [.3015 if name == "example" else .4015, .0558]}
    return {obj: round(1000 * math.dist(xy, observed["centers_xy_m"][obj]), 4)
            for obj, xy in known.items()}


def measure(fixtures, directory):
    cli = Path(sysconfig.get_path("scripts")) / "dvidia-train"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    def cli_args(action, name):
        return [str(cli), "table", action, "--directory", str(directory), "--image",
                str(fixtures / f"{name}.png"), "--survey", str(fixtures / "survey.json")]

    subprocess.run(cli_args("remember", "reference"), check=True, capture_output=True, env=env)
    # First use hits lazy imports and initializes OpenCV. Record it separately.
    def resident(name):
        files = {"image": str(fixtures / f"{name}.png"), "survey": str(fixtures / "survey.json")}
        return table_worker("preview", directory, None, None, False, photo=files)

    started = perf_counter()
    first = resident("example")
    first_wall = elapsed(started)
    check(first, "example")
    names = ["example", "reference"]
    rows = {name: {"resident": [], "cli": []} for name in names}
    errors = {}
    for mode, count in (("resident", 50), ("cli", 10)):
        for repeat in range(count):
            for name in (names if repeat % 2 == 0 else names[::-1]):
                started = perf_counter()
                if mode == "resident":
                    record = resident(name)
                    whole = elapsed(started)
                else:
                    child = subprocess.run(cli_args("preview", name), check=True,
                                           capture_output=True, env=env)
                    whole = elapsed(started)
                    record = json.loads(child.stdout)
                errors[name] = check(record, name)
                rows[name][mode].append((whole, record["wall_ms"]))
    # Use the same monotonic clock on the local host. Stop in the child once the
    # CLI, worker, planner and OpenCV importer are available, before decoding.
    bootstrap = ("from time import perf_counter; "
                 "from dvidia_training import footage_pipeline, tidy_table_studio, "
                 "tidy_table, table_tag_observation; import cv2; print(perf_counter())")
    ready = []
    for _ in range(10):
        start = perf_counter()
        child = subprocess.run([sys.executable, "-I", "-c", bootstrap], check=True,
                               capture_output=True, text=True, env=env)
        ready.append((float(child.stdout) - start) * 1000)
    timings = {}
    for name, modes in rows.items():
        timings[name] = {}
        for mode, pairs in modes.items():
            wall, plan = zip(*pairs)
            timings[name][mode] = {"count": len(wall), "file_to_plan_ms": summary(plan),
                                   "end_to_end_ms": summary(wall)}
            if mode == "cli":
                other = [w - p for w, p in pairs]
                timings[name][mode]["outside_plan_ms"] = summary(other)
    return {"schema": "dvidia.installed-table-preview-timings/v1",
            "scope": "Fixed synthetic 960x720 PNGs on a local filesystem. File-to-plan begins inside the worker and ends at a plan, before writing two records. Resident end-to-end includes these writes. CLI end-to-end starts before process creation and ends at exit, including imports, persistence and JSON output. Outside-plan is the paired difference, not a pure process-startup estimate. No simulated or physical motion; no exposure, transport, or UI clock.",
            "machine": {"machine": platform.machine(), "system": platform.system(),
                        "system_version": platform.mac_ver()[0] or platform.release(),
                        "python": platform.python_version()},
            "versions": {p: metadata.version(p) for p in
                         ("dvidia-training", "numpy", "opencv-python", "mujoco")},
            "input_sha256": {p: hashlib.sha256((fixtures / p).read_bytes()).hexdigest()
                             for p in ("reference.png", "example.png", "survey.json")},
            "fresh_process_to_import_ready_ms": {**summary(ready), "count": len(ready),
                   "scope": "Separate interpreter starts, from spawn to CLI, worker, planner and OpenCV imports complete; excludes file decoding and planning."},
            "first_resident_after_remember_in_another_process_ms": round(first_wall, 4),
            "timings": timings, "fixture_center_error_mm": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        result = measure(args.fixtures.resolve(), Path(directory))
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
