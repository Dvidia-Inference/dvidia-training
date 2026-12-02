#!/usr/bin/env python3
"""Paired MuJoCo table preparation study. Each mode runs in a separate process."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "benchmarks/tidy-table-reuse-v01/registration.json"
REGISTRATION_SHA = "363b27faa531b84c6f57ef9472036f6651ece786d74886addf29afc7774302ba"
PRIOR = ROOT / "benchmarks/tidy-table-v01/evidence"
MODES = ("cold", "prepared")


def checksum(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x") as output:
        output.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def milliseconds(start):
    return (perf_counter() - start) * 1000


def observe_run(factory, case, refs, assets):
    from dvidia_training.tidy_table import run_table_case

    frames = []
    states = {}

    @contextmanager
    def measured_episode(*args, **kwargs):
        with factory(*args, **kwargs) as sim:
            def snapshot():
                return dict(qpos=sim.data.qpos.copy(), qvel=sim.data.qvel.copy())
            states["initial"] = snapshot()
            try:
                yield sim
            finally:
                states["final"] = snapshot()

    result = run_table_case(refs[case["reference"]], case["layout"], seed=case["seed"],
                            offsets_xy=case.get("offsets_xy"), assets=assets,
                            scene_factory=measured_episode,
                            frame_sink=lambda rgb: frames.append(rgb.copy()))
    return dict(run=result, frames=[sha256(frame.tobytes()).hexdigest() for frame in frames],
                states={t:{k:v.tolist() for k,v in state.items()} for t,state in states.items()})


def run_worker(conn, mode, assets):
    try:
        import_start = perf_counter()
        from dvidia_training import tidy_table, tidy_table_native
        from dvidia_training.tidy_table_native import NativeTable, PreparedTable
        refs = json.loads((PRIOR / "reference.json").read_text())["references"]
        module_ms = milliseconds(import_start)
        with ExitStack() as stack:
            factory = NativeTable
            prepare_ms = 0.
            if mode == "prepared":
                started = perf_counter()
                session = stack.enter_context(PreparedTable(assets))
                prepare_ms = milliseconds(started)
                factory = session.episode
            hashes = {Path(m.__file__).name: checksum(m.__file__) for m in (tidy_table, tidy_table_native)}
            conn.send(dict(module_import_ms=module_ms, prepare_ms=prepare_ms, source_sha256=hashes))
            while (case := conn.recv()) is not None:
                conn.send(observe_run(factory, case, refs, assets))
    except BaseException as error:
        conn.send({"worker_error": f"{type(error).__name__}: {error}"})
    finally:
        conn.close()


@contextmanager
def worker(mode, assets):
    context = get_context("spawn")
    pipe, child = context.Pipe()
    process = context.Process(target=run_worker, args=(child, mode, assets))
    start = perf_counter()
    process.start()
    child.close()
    try:
        ready = receive(pipe, 180)
        ready["start_to_ready_ms"] = milliseconds(start)
        yield pipe, ready
    finally:
        if process.is_alive():
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join()
        pipe.close()


def receive(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("Benchmark worker timed out")
    result = pipe.recv()
    if "worker_error" in result:
        raise RuntimeError(result["worker_error"])
    return result


def compare(left, right):
    """Compare all controller/scorer outputs apart from wall times and timing prose."""
    volatile = {"planner_wall_ms", "elapsed_wall_ms", "setup_wall_ms", "first_decision_ms",
                "call_start_elapsed_ms", "first_motion_ms", "first_motion_monotonic_s",
                "time_to_first_move_ms", "wall_ms", "timing_scope"}
    errors = []
    peaks = dict(state=0., outcome=0.)

    def check(a, b, path, field):
        if isinstance(a, dict) and isinstance(b, dict):
            ak, bk = set(a)-volatile, set(b)-volatile
            if ak != bk:
                errors.append(path+".keys")
            for key in sorted(ak & bk):
                check(a[key], b[key], path+"."+key, field)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                errors.append(path+".length")
            for i, (v,w) in enumerate(zip(a,b)):
                check(v,w,f"{path}[{i}]",field)
        elif isinstance(a, float) and isinstance(b,(int,float)):
            delta = abs(a-b)
            peaks[field] = max(peaks[field],delta)
            if delta > 1e-10:
                errors.append(path)
        elif a != b:
            errors.append(path)

    check(left["run"],right["run"],"run","outcome")
    check(left["states"],right["states"],"states","state")
    if set(left["states"]) != {"initial","final"} or set(right["states"]) != {"initial","final"}:
        errors.append("missing-state")
    for mode_row in (left, right):
        if mode_row["run"]["status"] == "error" or not mode_row["frames"]:
            errors.append("incomplete-run")
    if left["frames"] != right["frames"]:
        errors.append("camera-pixels")
    return dict(equal=not errors, differences=errors[:30], difference_count=len(errors),
                maximum_absolute_difference=peaks, compared_frames=len(left["frames"]))


def quantiles(values):
    import numpy as np
    data = [x for x in values if x is not None]
    return dict(n=len(data), p50_ms=float(np.median(data)) if data else None,
                p95_ms=float(np.percentile(data,95)) if data else None)


def metrics(rows):
    runs = [r["run"] for r in rows]
    med = lambda key: quantiles([x.get(key) for x in runs])
    valid = [x for x in runs if x["decisions"] and x.get("setup_wall_ms") is not None]
    return dict(cases=len(runs), successes=sum(x["success"] for x in runs),
                scene_setup=med("setup_wall_ms"), first_decision=med("first_decision_ms"),
                first_motion=med("time_to_first_move_ms"), full_episode=med("elapsed_wall_ms"),
                first_observation_and_checks=quantiles([r["first_decision_ms"] - r["setup_wall_ms"]
                    - r["decisions"][0]["planner_wall_ms"] for r in valid]),
                planner=quantiles([r["decisions"][0]["planner_wall_ms"] for r in valid]),
                tidy_decision=quantiles([r["first_decision_ms"] for r in runs if r["status"]=="tidy"]),
                tidy_no_commands=sum(r["status"]=="tidy" and r["native_score"]["issued_control_steps"]==0 for r in runs))


def summarize(pairs, setup):
    by_mode = {mode: metrics([p[mode] for p in pairs]) for mode in MODES}
    differences = {}
    for key in ("first_decision_ms", "time_to_first_move_ms", "elapsed_wall_ms"):
        differences[key] = quantiles([p["cold"]["run"][key] - p["prepared"]["run"][key] for p in pairs
                                     if all(p[m]["run"].get(key) is not None for m in MODES)])
    cumulative = -setup["prepared"]["prepare_ms"]
    break_even = None
    for i,p in enumerate(pairs,1):
        vals = [p[m]["run"]["first_decision_ms"] for m in MODES]
        if None in vals:
            break_even = None
            break
        cumulative += vals[0] - vals[1]
        if cumulative > 0 and break_even is None:
            break_even = i
    return dict(by_mode=by_mode, cold_minus_prepared=differences,
                positive_amortized_first_decision_by_episode=break_even,
                after_first_episode={m:metrics([p[m] for p in pairs[1:]]) for m in MODES},
                matching_pairs=sum(p["parity"]["equal"] for p in pairs),
                compared_frames=sum(p["parity"]["compared_frames"] for p in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New empty output directory")
    args = parser.parse_args()
    if checksum(PROTOCOL) != REGISTRATION_SHA:
        parser.error("Registration checksum changed")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Output directory must be empty")
    protocol = json.loads(PROTOCOL.read_text())
    setup, pairs = {}, []
    with ExitStack() as stack, (args.out/"pairs.jsonl").open("x") as log:
        pipes = {}
        for mode in MODES:
            pipes[mode], setup[mode] = stack.enter_context(worker(mode,args.assets.resolve()))
        for case in protocol["cases"]:
            row = dict(id=case["id"], seed=case["seed"], first=case["first"])
            for mode in (case["first"], next(m for m in MODES if m != case["first"])):
                pipes[mode].send(case)
                row[mode] = receive(pipes[mode],180)
            row["parity"] = compare(row["cold"], row["prepared"])
            pairs.append(row)
            log.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
            log.flush()
            os.fsync(log.fileno())
            print(row["id"], row["cold"]["run"]["status"], row["prepared"]["run"]["status"],
                  row["parity"]["equal"], flush=True)
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    summary = dict(register_sha256=REGISTRATION_SHA, runner_sha256=checksum(__file__),
                   pairs_sha256=checksum(args.out/"pairs.jsonl"), worker_setup=setup,
                   python=platform.python_version(),mujoco=version("mujoco"),numpy=version("numpy"),
                   machine=platform.machine(),cpu=cpu,os=platform.platform(),
                   clock="perf_counter, local wall milliseconds; staged timings exclude interprocess dispatch.",
                   **summarize(pairs,setup))
    write_json(args.out/"summary.json",summary)
    if summary["matching_pairs"] != len(pairs):
        raise SystemExit("One or more paired outcomes differed. Inspect retained evidence.")


if __name__ == "__main__":
    main()
