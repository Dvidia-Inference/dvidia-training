"""Time the two recorded fixture PNGs in one process. Emit a JSON receipt to stdout."""

import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from dvidia_training.table_tag_observation import import_table_image
from generate_tagged_table import SHUFFLE, TIDY


def main():
    folder = Path(__file__).resolve().parents[1] / "examples" / "tagged-table"
    survey = folder / "survey.json"
    inputs = [("reference.png", TIDY), ("example.png", SHUFFLE)]
    expected = [{"A": "left", "B": "center", "C": slot} for slot in ["right", "buffer"]]
    rows = []
    durations = []
    for i in range(42):
        name, truth = inputs[i % len(inputs)]
        begin = perf_counter_ns()
        observation = import_table_image(folder / name, survey)
        elapsed_ms = (perf_counter_ns() - begin) / 1e6
        if observation["initial"] != expected[i % len(inputs)]:
            raise RuntimeError("The imported layout differs from the fixture.")
        if i < 2:
            positions = observation["centers_xy_m"]
            max_error = max(np.linalg.norm(np.asarray(positions[obj]) - truth[idx]) * 1000
                            for idx, obj in [(10, "A"), (11, "B"), (12, "C")])
            rows.append({"image": name, "image_sha256": observation["image_sha256"],
                         "max_cube_center_error_mm": max_error,
                         "held_out_max_corner_error": observation["registration_errors"]["4"]})
        else:
            durations.append(elapsed_ms)
    print(json.dumps({
        "schema": "dvidia.table-tag-import-benchmark/v1",
        "scope": "Repeated local file read, decode, tag detection, registration, layout validation and hashing.",
        "survey_sha256": hashlib.sha256(survey.read_bytes()).hexdigest(), "source": "synthetic_fixture",
        "platform": [platform.system(), platform.release(), platform.machine()],
        "python": platform.python_version(), "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
        "logical_cpu_count_opencv": cv2.getNumberOfCPUs(), "image_size_px": [960, 720],
        "unique_images": rows, "warmups": 2, "timed_calls": len(durations), "capture_age_ms": None,
        "median_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95)),
        "wall_ms": durations,
    }, indent=2))


if __name__ == "__main__":
    main()
