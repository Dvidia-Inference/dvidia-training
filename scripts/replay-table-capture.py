"""Reproduce the registered implementation or check a release against the frozen images."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from zipfile import ZipFile


STUDY = Path(__file__).resolve().parents[1] / "benchmarks/tagged-table-capture-v01"
EVIDENCE = STUDY / "evidence"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen(directory, output, summary):
    import dvidia_training
    # Use the released base package for unchanged dependencies, and put the
    # measured implementations ahead of it for these two specific modules.
    source = EVIDENCE / "measured-sources.zip"
    with ZipFile(source) as archive:
        for name, expected in summary["source_sha256"].items():
            if name not in ("src/dvidia_training/table_capture.py", "src/dvidia_training/table_tag_observation.py",
                            "scripts/generate_tagged_table.py", "scripts/benchmark-table-capture.py"):
                raise ValueError("Unexpected filename in measured source manifest.")
            data = archive.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Frozen source changed: {name}")
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    registration = directory / "benchmarks" / STUDY.name / "registration.json"
    registration.parent.mkdir(parents=True)
    shutil.copyfile(STUDY / registration.name, registration)
    dvidia_training.__path__.insert(0, str(directory / "src/dvidia_training"))
    sys.path.insert(0, str(directory / "scripts"))
    runner = directory / "scripts/benchmark-table-capture.py"
    sys.argv = [str(runner), "--out", str(output)]
    runpy.run_path(str(runner), run_name="__main__")


def release(directory, output, summary):
    from dvidia_training import table_capture, table_tag_observation
    if output.exists():
        raise ValueError("Choose a new compatibility receipt path.")
    archive = EVIDENCE / "inputs.zip"
    if file_hash(archive) != summary["inputs_zip_sha256"]:
        raise ValueError("Published input archive digest differs.")
    if file_hash(EVIDENCE / "cases.jsonl") != summary["cases_sha256"]:
        raise ValueError("Published outcome digest differs.")
    rows = [json.loads(s) for s in (EVIDENCE / "cases.jsonl").read_text().splitlines()]
    comparisons = []
    with ZipFile(archive) as inputs, ZipFile(EVIDENCE / "receipts.zip") as receipts:
        survey = directory / "survey.json"
        survey.write_bytes(inputs.read(survey.name))
        for row in rows:
            case = row["id"]
            if not case.replace("-", "").replace("_", "").isalnum():
                raise ValueError("Invalid case ID.")
            frames = []
            for frame in row["frames"]:
                name = f"{case}/{frame['index']}.png"
                data = inputs.read(name)
                if sha256(data).hexdigest() != frame["png_sha256"]:
                    raise ValueError(f"Input digest mismatch in {name}.")
                path = directory / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
                frames.append(path)
            orig_bytes = receipts.read(f"{case}/receipt.json")
            if sha256(orig_bytes).hexdigest() != row["burst"]["receipt_sha256"]:
                raise ValueError(f"Original receipt digest mismatch in {case}.")
            original = json.loads(orig_bytes)
            dest = directory / "captures" / case
            new = table_capture.capture_table_burst(survey, dest, frames=frames)
            idx = new["accepted_frame_index"]
            if new["status"] == "accepted":
                table_capture.load_table_capture(dest, expected_id=new["id"])
            common_fields = ("status", "reason", "accepted_frame_index", "survey_sha256", "image_sha256")
            match = all(new[key] == original[key] for key in common_fields)
            maximum = None
            if new["observation"] is not None and original["observation"] is not None:
                a, b = original["observation"], new["observation"]
                maximum = max(math.dist(a["centers_xy_m"][obj], pos) for obj, pos in b["centers_xy_m"].items()) * 1000
                match = match and a["initial"] == b["initial"] and maximum < 1e-6
            comparisons.append({"id": case, "matches": match, "accepted_index": idx,
                                "max_accepted_center_delta_mm": maximum})
    report = {"scope": "Post-registration replay on all exact input bytes; no timing comparison.",
              "cases": len(rows), "matching": sum(r["matches"] for r in comparisons),
              "inputs_zip_sha256": summary["inputs_zip_sha256"],
              "source_sha256": {m.__name__: file_hash(Path(m.__file__))
                                for m in (table_capture, table_tag_observation)},
              "compared": "Admission, reason, index, survey and image hashes, accepted zones and centers; "
                          "reopen each accepted capture with the release reader.",
              "cases_detail": comparisons}
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if report["matching"] != len(rows):
        raise ValueError("Release decisions or observations differ; inspect the saved compatibility receipt.")
    print(f"Confirmed {len(rows)}/{len(rows)} release decisions against the original registered evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["frozen", "release"])
    parser.add_argument("--out", required=True, type=Path, help="New run directory (frozen) or receipt file (release).")
    args = parser.parse_args()
    summary = json.loads((EVIDENCE / "summary.json").read_text())
    if file_hash(STUDY / "registration.json") != summary["registration_sha256"]:
        raise ValueError("Registered case list has changed.")
    with tempfile.TemporaryDirectory() as temporary:
        fn = frozen if args.mode == "frozen" else release
        fn(Path(temporary), args.out.resolve(), summary)


if __name__ == "__main__":
    main()
