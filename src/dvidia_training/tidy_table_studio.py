"""Local, shared records for the Skillspace table UI and Terminal."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import threading
from time import perf_counter
import uuid

from .camera_action_studio import _local_path

DEFAULT_DIRECTORY = Path("runs/training-studio")
DEFAULT_ASSETS = Path("robot-assets")
_worker_table = threading.local()


def close_worker_table():
    """Run on the worker that owns the native graphics context."""
    session = getattr(_worker_table, "session", None)
    if session is not None:
        session.close()
        _worker_table.session = None


@contextmanager
def _prepared_episode(assets, initial, *, offsets_xy=None, setup):
    from .tidy_table_native import PreparedTable
    session = getattr(_worker_table, "session", None)
    if session is None or Path(assets).resolve() != session.assets:
        close_worker_table()
        start = perf_counter()
        session = PreparedTable(assets)
        _worker_table.session = session
        setup.update(mode="prepared", prepare_wall_ms=(perf_counter()-start)*1000)
    else:
        setup.update(mode="reused", prepare_wall_ms=0.)
    try:
        with session.episode(assets, initial, offsets_xy=offsets_xy) as scene:
            yield scene
    except Exception:
        close_worker_table()
        raise


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _latest(root, kind):
    pointer = root / f"latest-{kind}.json"
    if not pointer.exists():
        return None
    key = json.loads(pointer.read_text())["id"]
    if not isinstance(key, str) or uuid.UUID(hex=key).hex != key:
        raise ValueError("Invalid table record identifier.")
    record = json.loads((root / kind / (key + ".json")).read_text())
    if record.get("id") != key:
        raise ValueError("The table record does not match its identifier.")
    return record


def table_state(directory):
    root = Path(directory) / "tables"
    reference = _latest(root, "references")
    run = _latest(root, "runs")
    if not reference or (run and run["reference_id"] != reference["id"]):
        run = None
    return {"reference": reference, "run": run}


def _validate_layout(layout, *, reference=False):
    from .tidy_table import OBJECTS, ZONES
    if (type(layout) is not dict or set(layout) != set(OBJECTS)
            or any(type(zone) is not str or zone not in ZONES for zone in layout.values())
            or len(set(layout.values())) != len(OBJECTS)):
        raise ValueError("Place each of the three blocks in a different zone.")
    if reference and "buffer" in layout.values():
        raise ValueError("Leave the buffer free when remembering a tidy table.")
    return {obj: layout[obj] for obj in OBJECTS}


def table_worker(kind, directory, assets, layout, allow_exchange, expected_reference=None, *, use_prepared=False):
    from .tidy_table import capture_table, run_table_case
    layout = _validate_layout(layout, reference=kind == "remember")
    assets = _local_path(str(assets), "PiPER assets")
    root = Path(directory) / "tables"
    identity = uuid.uuid4().hex
    first_frame = last_frame = None
    setup = {"mode": "cold", "prepare_wall_ms": None}
    options = {}
    if use_prepared:
        setup["mode"] = "unavailable"
        options["scene_factory"] = partial(_prepared_episode, setup=setup)

    def receive_frame(rgb):
        nonlocal first_frame, last_frame
        last_frame = rgb.copy()
        if first_frame is None:
            first_frame = last_frame

    if kind == "remember":
        if type(allow_exchange) is not bool:
            raise ValueError("Choose whether blocks A and B may trade places.")
        capture = capture_table(layout, assets=assets, interchangeable=[("A", "B")] if allow_exchange else [],
                                frame_sink=receive_frame, **options)
        if not isinstance(capture.get("reference"), dict):
            raise ValueError("PiPER could not observe a complete reference.")
        key = "references"
        record = {"schema": "dvidia.remembered-table/v1", "id": identity,
                  "layout": layout, "allow_exchange": allow_exchange, "capture": capture}
    elif kind == "tidy":
        saved = _latest(root, "references")
        if not saved or (expected_reference is not None and expected_reference != saved["id"]):
            raise ValueError("Load the current remembered table before tidying.")
        result = run_table_case(saved["capture"]["reference"], layout, assets=assets, frame_sink=receive_frame,
                                **options)
        if use_prepared and result.get("status") == "error":
            close_worker_table()
        key = "runs"
        record = {"schema": "dvidia.table-studio-run/v1", "id": identity,
                  "reference_id": saved["id"], "layout": layout, "result": result}
    else:
        raise ValueError("Unknown table action.")
    record["scene_setup"] = setup
    if last_frame is not None:
        from .piper_action_capture import _png
        frames = root / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        with (frames / (identity + ".png")).open("xb") as image:
            image.write(_png(last_frame))
        record["frame"] = "frames/" + identity + ".png"
        if kind == "tidy":
            record["first_frame"] = record["frame"]
            if first_frame is not last_frame:
                with (frames / (identity + "-start.png")).open("xb") as image:
                    image.write(_png(first_frame))
                record["first_frame"] = "frames/" + identity + "-start.png"
    _write(root / key / (identity + ".json"), record)
    _write(root / f"latest-{key}.json", {"id": identity})
    return record


class TableStudio:
    def __init__(self, server, assets):
        self.server = server
        self.assets = str(Path(assets).expanduser().absolute())
        self.future = None
        self.kind = None
        self.closing = False

    def close(self):
        with self.server.lock:
            if self.closing:
                return
            self.closing = True
            if self.future is not None:
                # The one-worker pool serializes teardown after the last job, on
                # the same thread/process that created the renderer.
                future = self.server.pool.submit(close_worker_table)
            else:
                return
        future.result()

    def busy(self):
        return self.future is not None and not self.future.done()

    def state(self):
        with self.server.lock:
            value = table_state(self.server.directory)
            error = None
            if self.future is not None and self.future.done():
                failure = self.future.exception()
                error = str(failure)[:1500] if failure is not None else None
            self.server.refresh()
            other_busy = self.server.robot.busy() or bool(self.server.job and self.server.job["status"] == "running")
            return {**value, "busy": self.busy(), "other_busy": other_busy,
                    "operation": self.kind, "error": error, "assets": self.assets}

    def submit(self, kind, body):
        expected = {"layout", "assets", "allow_exchange" if kind == "remember" else "reference_id"}
        if type(body) is not dict or set(body) != expected:
            raise ValueError("The table request is incomplete.")
        layout = _validate_layout(body["layout"], reference=kind == "remember")
        assets = _local_path(body["assets"], "PiPER assets")
        if kind == "remember" and type(body["allow_exchange"]) is not bool:
            raise ValueError("Choose whether blocks A and B may trade places.")
        with self.server.lock:
            if self.closing:
                raise RuntimeError("Training Studio is closing.")
            state = self.state()
            if state["busy"] or state["other_busy"]:
                raise RuntimeError("One CPU job is already running. Wait for its outcome.")
            if kind == "tidy" and (not state["reference"] or body["reference_id"] != state["reference"]["id"]):
                raise ValueError("Load the current remembered table before tidying.")
            self.future = self.server.pool.submit(table_worker, kind, self.server.directory, assets,
                                                  layout, body.get("allow_exchange", False), body.get("reference_id"),
                                                  use_prepared=True)
            self.kind = kind
            self.assets = str(assets)
        return {"operation": kind, "status": "running"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Remember a simulated table and tidy it with PiPER.")
    actions = parser.add_subparsers(dest="command", required=True)
    for kind in ("remember", "tidy", "inspect"):
        command = actions.add_parser(kind)
        command.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY, help="Shared Training Studio directory.")
        if kind != "inspect":
            command.add_argument("--assets", type=Path, default=DEFAULT_ASSETS, help="Verified local PiPER assets.")
            command.add_argument("--layout", default="left,center,right", help="Positions of blocks A,B,C in order: left, center, right or buffer.")
        if kind == "remember":
            command.add_argument("--exchange-ab", action="store_true", help="Accept A and B in each other's home zones.")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            record = table_state(args.directory)
        else:
            from .tidy_table import OBJECTS
            parts = [part.strip() for part in args.layout.split(",")]
            if len(parts) != len(OBJECTS):
                raise ValueError("Use three comma-separated zones in A,B,C order.")
            record = table_worker(args.command, args.directory, args.assets, dict(zip(OBJECTS, parts)),
                                  getattr(args, "exchange_ab", False))
        print(json.dumps(record, allow_nan=False, indent=2))
        if args.command == "tidy" and not record["result"].get("success"):
            return 1
        return 0
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
