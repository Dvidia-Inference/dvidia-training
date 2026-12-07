"""Local, shared records for the Skillspace table UI and Terminal."""
from __future__ import annotations

import argparse
from concurrent.futures.process import BrokenProcessPool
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
    preview = _latest(root, "previews")
    if not reference or (run and run["reference_id"] != reference["id"]):
        run = None
    if not reference or (preview and preview["reference_id"] != reference["id"]):
        preview = None
    return {"reference": reference, "run": run, "preview": preview}


def _validate_layout(layout, *, reference=False):
    from .tidy_table import OBJECTS, ZONES
    if (type(layout) is not dict or set(layout) != set(OBJECTS)
            or any(type(zone) is not str or zone not in ZONES for zone in layout.values())
            or len(set(layout.values())) != len(OBJECTS)):
        raise ValueError("Place each of the three blocks in a different zone.")
    if reference and "buffer" in layout.values():
        raise ValueError("Leave the buffer free when remembering a tidy table.")
    return {obj: layout[obj] for obj in OBJECTS}


def _photo_input(photo):
    if (type(photo) is not dict or set(photo) != {"image", "survey"}
            or any(type(value) is not str or not value.strip() or len(value) > 8192
                   or "://" in value or any(ord(c) < 32 for c in value) for value in photo.values())):
        raise ValueError("Supply a local table image file and its survey file.")
    return photo


def table_worker(kind, directory, assets, layout, allow_exchange, expected_reference=None, *,
                 use_prepared=False, photo=None, capture_path=None, capture_id=None):
    intake_started = perf_counter()
    from .tidy_table import capture_table, plan_table, remember_table, run_table_case
    observed = None
    burst = None
    if capture_path is not None:
        from .table_capture import load_table_capture
        if photo is not None or layout is not None:
            raise ValueError("Choose a single table observation source.")
        burst, observed = load_table_capture(capture_path, expected_id=capture_id)
    elif photo is not None:
        from .table_tag_observation import import_table_image
        _photo_input(photo)
        if layout is not None:
            raise ValueError("Choose either a tagged photo or a simulated layout.")
        observed = import_table_image(Path(photo["image"]).expanduser(), Path(photo["survey"]).expanduser())
    if observed is not None:
        import_ms = (perf_counter() - intake_started) * 1000
        layout = observed["initial"]
    layout = _validate_layout(layout, reference=kind == "remember")
    needs_simulation = kind == "tidy" or (kind == "remember" and observed is None)
    if needs_simulation:
        assets = _local_path(str(assets), "PiPER assets")
    root = Path(directory) / "tables"
    identity = uuid.uuid4().hex
    first_frame = last_frame = None
    setup = {"mode": "cold", "prepare_wall_ms": None}
    options = {}
    if not needs_simulation:
        setup["mode"] = "not_requested"
    elif use_prepared:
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
        exchange = [("A", "B")] if allow_exchange else []
        if observed is None:
            capture = capture_table(layout, assets=assets, interchangeable=exchange,
                                    frame_sink=receive_frame, **options)
        else:
            capture = {"reference": remember_table(layout, exchange), "observation": layout,
                       "capture_wall_ms": import_ms, "source": "tagged_image"}
        if not isinstance(capture.get("reference"), dict):
            raise ValueError("PiPER could not observe a complete reference.")
        key = "references"
        record = {"schema": "dvidia.remembered-table/v1", "id": identity,
                  "layout": layout, "allow_exchange": allow_exchange, "capture": capture}
    elif kind in ("tidy", "preview"):
        saved = _latest(root, "references")
        if not saved or (expected_reference is not None and expected_reference != saved["id"]):
            raise ValueError("Load the current remembered table before tidying.")
        if observed is not None:
            original = saved.get("photo_intake", {}).get("observation")
            if original and original["survey_sha256"] != observed["survey_sha256"]:
                raise ValueError("This photo uses a different survey from the remembered table.")
            options["offsets_xy"] = observed["offsets_xy"]
        if kind == "preview":
            plan = plan_table(saved["capture"]["reference"], layout)
            key = "previews"
            record = {"schema": "dvidia.table-plan-preview/v1", "id": identity, "reference_id": saved["id"],
                      "layout": layout, "plan": plan, "executed": False,
                      "wall_ms": (perf_counter() - intake_started)*1000}
        else:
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
    if observed is not None:
        record["photo_intake"] = {"observation": observed, "import_wall_ms": import_ms}
        if burst is not None:
            record["photo_intake"]["capture_id"] = burst["id"]
            record["photo_intake"]["capture_record_sha256"] = burst["record_sha256"]
            record["photo_intake"]["capture_source"] = burst["source"]
            record["photo_intake"]["capture_timing"] = burst["timing"]
        if kind == "tidy":
            first = next((move["first_motion_monotonic_s"] for move in result["moves"]
                          if move.get("first_motion_monotonic_s") is not None), None)
            record["photo_intake"]["file_to_first_motion_ms"] = (
                (first - intake_started)*1000 if first is not None else None)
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
        try:
            with self.server.lock:
                if self.closing:
                    return
                self.closing = True
                if self.future is None:
                    return
                # Queue after the last job on the renderer's owner thread.
                future = self.server.pool.submit(close_worker_table)
            future.result()
        except BrokenProcessPool:
            # Terminal SIGINT can reach the child first. Its context dies with it.
            pass

    def busy(self):
        return self.future is not None and not self.future.done()

    def state(self, requested_capture=None):
        with self.server.lock:
            value = table_state(self.server.directory)
            error = None
            capture = None
            if self.future is not None and self.future.done():
                failure = self.future.exception()
                error = str(failure)[:1500] if failure is not None else None
                if self.kind == "capture" and failure is None:
                    capture = self.future.result()
            if requested_capture and (not capture or capture["id"] != requested_capture):
                # A second tab can start another job before the first tab polls.
                # The capture worker publishes this file atomically at completion.
                capture = None
                path = self.server.directory / "tables" / "captures" / requested_capture / "receipt.json"
                if path.is_file() and path.resolve().is_relative_to(self.server.directory) and path.stat().st_size <= 128 * 1024:
                    with path.open() as stream:
                        stored = json.load(stream)
                    if stored.get("id") == requested_capture:
                        capture, error = stored, None
            self.server.refresh()
            other_busy = self.server.robot.busy() or bool(self.server.job and self.server.job["status"] == "running")
            return {**value, "busy": self.busy(), "other_busy": other_busy,
                    "operation": self.kind, "capture": capture, "error": error, "assets": self.assets}

    def _check_available(self):
        if self.closing:
            raise RuntimeError("Training Studio is closing.")
        self.server.refresh()
        if self.busy() or self.server.robot.busy() or (self.server.job and self.server.job["status"] == "running"):
            raise RuntimeError("One CPU job is already running. Wait for its outcome.")

    def submit_capture(self, body):
        from .table_capture import capture_table_burst
        if type(body) is not dict or set(body) not in ({"survey", "camera"}, {"survey", "frames"}):
            raise ValueError("Choose a camera or a recorded sequence and its survey.")
        survey = body["survey"]
        def local_file(value):
            return (isinstance(value, str) and bool(value.strip()) and len(value) <= 8192
                    and "://" not in value and all(ord(c) >= 32 for c in value))
        if not local_file(survey):
            raise ValueError("Supply a local table survey file.")
        if "camera" in body:
            if type(body["camera"]) is not int or not 0 <= body["camera"] <= 255:
                raise ValueError("Choose a local camera index from 0 to 255.")
            source = {"camera": body["camera"]}
        else:
            frames = body["frames"]
            if type(frames) is not list or not 3 <= len(frames) <= 9 or not all(map(local_file, frames)):
                raise ValueError("Supply three to nine local PNG files in capture order.")
            source = {"frames": [Path(name).expanduser() for name in frames]}
        key = uuid.uuid4().hex
        output = self.server.directory / "tables" / "captures" / key
        with self.server.lock:
            self._check_available()
            self.future = self.server.pool.submit(capture_table_burst, Path(survey).expanduser(),
                                                  output, capture_id=key, **source)
            self.kind = "capture"
        return {"operation": "capture", "status": "running", "id": key}

    def submit(self, kind, body):
        if type(body) is not dict:
            raise ValueError("The table request is incomplete.")
        source = next((s for s in ("photo", "capture_id") if s in body), "layout")
        expected = {source, "assets", "allow_exchange" if kind == "remember" else "reference_id"}
        if type(body) is not dict or set(body) != expected:
            raise ValueError("The table request is incomplete.")
        photo = _photo_input(body["photo"]) if source == "photo" else None
        capture_id = body.get("capture_id")
        capture_args = {}
        if source == "capture_id":
            if not isinstance(capture_id, str) or len(capture_id) != 32 or any(c not in "0123456789abcdef" for c in capture_id):
                raise ValueError("Select a verified table capture.")
            capture_args = {"capture_path": self.server.directory / "tables" / "captures" / capture_id,
                            "capture_id": capture_id}
        layout = _validate_layout(body["layout"], reference=kind == "remember") if source == "layout" else None
        needs_assets = kind == "tidy" or (kind == "remember" and source == "layout")
        assets = _local_path(body["assets"], "PiPER assets") if needs_assets else self.assets
        if kind == "remember" and type(body["allow_exchange"]) is not bool:
            raise ValueError("Choose whether blocks A and B may trade places.")
        with self.server.lock:
            self._check_available()
            saved = _latest(self.server.directory / "tables", "references")
            if kind in ("tidy", "preview") and (not saved or body["reference_id"] != saved["id"]):
                raise ValueError("Load the current remembered table before tidying.")
            self.future = self.server.pool.submit(table_worker, kind, self.server.directory, assets,
                                                  layout, body.get("allow_exchange", False), body.get("reference_id"),
                                                  use_prepared=True, photo=photo, **capture_args)
            self.kind = kind
            self.assets = str(assets)
        return {"operation": kind, "status": "running"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Remember a simulated table and tidy it with PiPER.")
    actions = parser.add_subparsers(dest="command", required=True)
    capture = actions.add_parser("capture", help="Record a stable tagged table from a local camera or PNG replay.")
    capture.add_argument("--survey", required=True, type=Path, help="Measured camera and tabletop survey JSON.")
    capture.add_argument("--output", required=True, type=Path, help="New directory for the receipt and accepted frames.")
    acquisition = capture.add_mutually_exclusive_group(required=True)
    acquisition.add_argument("--camera", type=int, help="Open this local camera device index for the burst.")
    acquisition.add_argument("--frames", type=Path, nargs="+", help="Replay one to nine PNGs in the listed order.")
    for kind in ("remember", "tidy", "inspect", "preview"):
        command = actions.add_parser(kind)
        command.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY, help="Shared Training Studio directory.")
        if kind != "inspect":
            command.add_argument("--assets", type=Path, default=DEFAULT_ASSETS, help="Verified local PiPER assets.")
            source = command.add_mutually_exclusive_group()
            source.add_argument("--layout", help="Positions of blocks A,B,C in order: left, center, right or buffer.")
            source.add_argument("--image", help="Recorded image of the surveyed, tagged blocks.")
            source.add_argument("--capture", type=Path, help="Directory containing a previously accepted capture.")
            command.add_argument("--survey", help="Survey JSON for the tagged tabletop.")
        if kind == "remember":
            command.add_argument("--exchange-ab", action="store_true", help="Accept A and B in each other's home zones.")
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            from .table_capture import capture_table_burst
            record = capture_table_burst(args.survey, args.output, camera=args.camera, frames=args.frames)
        elif args.command == "inspect":
            record = table_state(args.directory)
        else:
            from .tidy_table import OBJECTS
            if bool(args.image) != bool(args.survey):
                raise ValueError("Use --image and --survey together.")
            photo, layout = None, None
            if args.capture:
                record = table_worker(args.command, args.directory, args.assets, None,
                                      getattr(args, "exchange_ab", False), capture_path=args.capture)
            elif args.image:
                photo = {"image": args.image, "survey": args.survey}
            else:
                parts = [part.strip() for part in (args.layout or "left,center,right").split(",")]
                if len(parts) != len(OBJECTS):
                    raise ValueError("Use three comma-separated zones in A,B,C order.")
                layout = dict(zip(OBJECTS, parts))
            if not args.capture:
                record = table_worker(args.command, args.directory, args.assets, layout,
                                      getattr(args, "exchange_ab", False), photo=photo)
        print(json.dumps(record, allow_nan=False, indent=2))
        if args.command == "capture" and record["status"] == "refused":
            return 1
        if args.command == "tidy" and not record["result"].get("success"):
            return 1
        return 0
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
