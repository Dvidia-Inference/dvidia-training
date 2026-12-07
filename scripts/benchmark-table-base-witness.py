"""Run the registered paired base-marker study on generated tabletop images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dvidia_training.table_capture import capture_table_burst
from generate_tagged_table import ANCHORS, SHUFFLE, SURVEY, draw


PROTOCOL = Path(__file__).resolve().parents[1] / "benchmarks/table-base-witness-v01/protocol.json"
BASE_MARKER = (.345, -.020)


def make_images(folder, condition, seed, witness):
    rng = np.random.default_rng(seed)
    shift = np.array([.007, 0.]) if condition in ("board_plus_7mm", "witness_moves_with_board") else np.zeros(2)
    truth = {key: np.asarray(xy) + rng.uniform(-.0004, .0004, size=2) + shift for key, xy in SHUFFLE.items()}
    positions = {**{key: np.array(xy) + shift for key, xy in ANCHORS.items()}, **truth}
    if witness and condition != "witness_hidden":
        positions[5] = np.asarray(BASE_MARKER) + (shift if condition == "witness_moves_with_board" else 0.)
    raw = draw(positions, moved_camera=condition == "camera_repositioned")
    frame_corners = np.float32([[0, 0], [959, 0], [959, 719], [0, 719]])
    path_list = []
    for index in range(3):
        offsets = rng.uniform(-2., 2., size=(4, 2)).astype(np.float32)
        warp = cv2.getPerspectiveTransform(frame_corners, frame_corners + offsets)
        pixels = cv2.warpPerspective(raw, warp, (960, 720), flags=cv2.INTER_NEAREST, borderValue=255)
        path = folder / f"{index}.png"
        if not cv2.imwrite(str(path), pixels):
            raise OSError("Could not save the generated frame.")
        path_list.append(path)
    return path_list, {name: truth[idx].tolist() for idx, name in ((10, "A"), (11, "B"), (12, "C"))}


def run(out):
    protocol = json.loads(PROTOCOL.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for condition in protocol["conditions"]:
        for seed in protocol["seeds"]:
            for witness in (False, True):
                mode = "base_and_board" if witness else "board_only"
                case = out / condition / str(seed) / mode
                case.mkdir(parents=True)
                survey = dict(SURVEY)
                if witness:
                    survey["base_witness_center_xy_m"] = BASE_MARKER
                (case / "survey.json").write_text(json.dumps(survey, indent=2) + "\n")
                files, truth = make_images(case, condition, seed, witness)
                result = capture_table_burst(case / "survey.json", case / "capture", frames=files)
                observation = result["observation"]
                errors = {obj: float(1000 * np.linalg.norm(np.asarray(xy) - observation["centers_xy_m"][obj]))
                          for obj, xy in truth.items()} if observation else None
                rows.append({"seed": seed, "condition": condition, "mode": mode, "status": result["status"],
                             "reason": result["frames"][-1].get("detail", result["reason"]),
                             "ground_truth_xy_m": truth, "observed_xy_m": observation["centers_xy_m"] if observation else None,
                             "center_error_mm": errors, "base_check": observation.get("base_witness") if observation else None,
                             "frame_sha256": [sha256(path.read_bytes()).hexdigest() for path in files]})
    counts = {}
    for condition in protocol["conditions"]:
        counts[condition] = {}
        for mode in ("board_only", "base_and_board"):
            group = [r for r in rows if r["condition"] == condition and r["mode"] == mode]
            accepted_errors = [max(r["center_error_mm"].values()) for r in group if r["center_error_mm"]]
            counts[condition][mode] = {"accepted": len(accepted_errors), "total": len(group),
                                       "worst_accepted_center_error_mm": max(accepted_errors, default=None)}
    (out / "results.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    (out / "summary.json").write_text(json.dumps({
        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(), "source": "synthetic_fixture",
        "counts": counts, "physical_camera_evaluated": False}, indent=2, allow_nan=False) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
