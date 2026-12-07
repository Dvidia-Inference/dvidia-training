"""Reconstruct temporal admission and the published counts from benchmark evidence."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from zipfile import ZipFile


def require(condition, description):
    if not condition:
        raise ValueError(description)


def first_stable(events):
    for end in range(2, len(events)):
        window = events[end-2:end+1]
        if not all(event["registration_valid"] for event in window):
            continue
        if len({event["pixel_sha256"] for event in window}) != 3:
            continue
        if any(event["initial"] != window[0]["initial"] for event in window):
            continue
        distances = [math.dist(first["centers_xy_m"][obj], second["centers_xy_m"][obj])
                     for first, second in combinations(window, 2) for obj in ("A", "B", "C")]
        if max(distances) <= .0015:
            return end
    return None


def audit(evidence):
    summary = json.loads((evidence / "summary.json").read_text())
    protocol_bytes = (evidence.parent / "registration.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    require(sha256(protocol_bytes).hexdigest() == summary["registration_sha256"], "Registration digest differs")
    for name, key in (("cases.jsonl", "cases_sha256"), ("inputs.zip", "inputs_zip_sha256"),
                      ("receipts.zip", "receipts_zip_sha256")):
        require(sha256((evidence / name).read_bytes()).hexdigest() == summary[key], f"Changed {name}")
    with ZipFile(evidence / "measured-sources.zip") as code:
        require(set(code.namelist()) == set(summary["source_sha256"]), "Unexpected source inventory")
        for name, checksum in summary["source_sha256"].items():
            require(sha256(code.read(name)).hexdigest() == checksum, f"Changed source {name}")
    rows = [json.loads(line) for line in (evidence / "cases.jsonl").read_text().splitlines()]
    specs = {spec["id"]: spec for spec in protocol["fixed_windows"] + protocol["recovery"]}
    registered = {f"{seed}-{cond}" for seed in protocol["group_seeds"] for cond in specs}
    require(len(rows) == len(registered) and {r["id"] for r in rows} == registered, "Missing or repeated case")
    counts = {"single": Counter(), "burst": Counter()}
    labels = {(True, True): "true_accept", (False, True): "false_accept",
              (False, False): "true_refuse", (True, False): "false_refuse"}
    recovery = 0
    photos = {"survey.json"}
    with ZipFile(evidence / "receipts.zip") as receipts, ZipFile(evidence / "inputs.zip") as files:
        require(set(receipts.namelist()) == {f"{name}/receipt.json" for name in registered}, "Missing receipt")
        survey_hash = sha256(files.read("survey.json")).hexdigest()
        for row in rows:
            key = row["id"]
            spec = specs[row["condition"]]
            is_recovery = "earliest_valid_zero_based" in spec
            expected = spec.get("expected_admit", True)
            require(row["expected_admit"] == expected, key)
            raw = receipts.read(f"{key}/receipt.json")
            receipt = json.loads(raw)
            require(sha256(raw).hexdigest() == row["burst"]["receipt_sha256"], key)
            require(receipt["survey_sha256"] == survey_hash and receipt["source"] == "replay", key)
            require(receipt["timing"]["exposure_to_decision_ms"] is None, key)
            events = receipt["frames"]
            for f in row["frames"]:
                name = f"{key}/{f['index']}.png"
                photos.add(name)
                require(sha256(files.read(name)).hexdigest() == f["png_sha256"], name)
            for idx, event in enumerate(events):
                require(idx == event["index"] and event["image_sha256"] == row["frames"][idx]["png_sha256"], key)
            idx = first_stable(events)
            require(idx == receipt["accepted_frame_index"] == row["burst"]["accepted_index"], key)
            require((idx is not None) == row["burst"]["accepted"], key)
            if idx is not None:
                truth = row["frames"][idx]["centers_xy_m"]
                observed = events[idx]["centers_xy_m"]
                maximum = max(1000 * math.dist(value, observed[obj]) for obj, value in truth.items())
                require(abs(maximum - row["burst"]["max_center_error_mm"]) < 1e-8, key)
            if is_recovery:
                recovery += idx == spec["earliest_valid_zero_based"]
            else:
                require(row["single"]["accepted"] == events[-1]["registration_valid"], key)
                for mode in counts:
                    counts[mode][labels[(expected, row[mode]["accepted"])]] += 1
        require(set(files.namelist()) == photos, "Unexpected input image inventory")
    for mode in counts:
        require(all(counts[mode][k] == v for k, v in summary["policies"][mode]["counts"].items()), mode)
    require(recovery == summary["exact_recovery_index"], "Recovery tally differs")
    print(f"Verified {len(rows)} trials, {len(photos)-1} frame files, both confusion matrices and recovery indices.")


if __name__ == "__main__":
    audit(Path(__file__).resolve().parents[1] / "benchmarks/tagged-table-capture-v01/evidence")
