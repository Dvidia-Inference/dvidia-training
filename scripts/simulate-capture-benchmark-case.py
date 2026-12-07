"""Run the one native integration case declared in the tagged table capture registration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from dvidia_training.tidy_table_studio import table_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Completed benchmark output directory.")
    parser.add_argument("--assets", type=Path, required=True, help="Existing verified PiPER assets.")
    args = parser.parse_args()
    out = args.study
    directory = out / "native-state"
    directory.mkdir(exist_ok=False)
    goal = out / "captures" / "26120631-stable_tidy"
    initial = out / "captures" / "26120631-stable_shuffled"
    reference = table_worker("remember", directory, args.assets, None, False, capture_path=goal)
    run = table_worker("tidy", directory, args.assets, None, False, reference["id"], capture_path=initial)
    result = run["result"]
    report = {
        "scope": "One registered native integration case using accepted synthetic replay captures.",
        "goal_case": goal.name, "initial_case": initial.name,
        "goal_receipt_sha256": sha256((goal / "receipt.json").read_bytes()).hexdigest(),
        "initial_receipt_sha256": sha256((initial / "receipt.json").read_bytes()).hexdigest(),
        "capture_source": run["photo_intake"]["capture_source"],
        "result": result,
    }
    (out / "native-smoke.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result.get(k) for k in ("status", "reason", "native_score")}))


if __name__ == "__main__":
    main()
