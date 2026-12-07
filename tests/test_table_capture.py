"""Prove camera/replay admission, evidence preservation and downstream use without hardware."""
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from dvidia_training import table_capture as capture
from dvidia_training import tidy_table_studio as studio

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "tagged-table"


@unittest.skipUnless(importlib.util.find_spec("cv2"), "requires the observations extra")
class TableCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = runpy.run_path(str(ROOT / "scripts" / "generate_tagged_table.py"))

    def setUp(self):
        import cv2
        self.cv = cv2
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.survey = EXAMPLES / "survey.json"
        self.paths = []
        for index in range(4):
            self.paths.append(self.frame("tidy"+str(index), variant=index))
        self.output = self.root / "capture"

    def frame(self, name, variant, *, source="reference.png"):
        file = self.root / (name+".png")
        image = self.cv.imread(str(EXAMPLES / source), self.cv.IMREAD_GRAYSCALE)
        image[0:8, 0:8] = 120+variant
        self.assertTrue(self.cv.imwrite(str(file), image))
        return file

    def take(self, frames):
        return capture.capture_table_burst(self.survey, self.output, frames=frames)

    def test_earliest_window_preserves_pixels_survey_and_ignores_trailing_input(self):
        record = self.take([*self.paths, self.root/"missing.png"])
        self.assertEqual((record["status"], record["source"], record["accepted_frame_index"]), ("accepted", "replay", 2))
        self.assertEqual(len(record["frames"]), 3)
        self.assertEqual((self.output/"frame.png").read_bytes(), self.paths[2].read_bytes())
        self.assertEqual((self.output/"survey.json").read_bytes(), self.survey.read_bytes())
        self.assertEqual(record["survey_source"], "synthetic_fixture")
        timing = record["timing"]
        self.assertIsNone(timing["exposure_to_decision_ms"])
        self.assertEqual(timing["delivery"], "file_read_complete")
        self.assertGreaterEqual(timing["decision_wall_ms"], timing["last_delivery_to_decision_ms"])
        loaded, observed = capture.load_table_capture(self.output, expected_id=record["id"])
        self.assertEqual(loaded, record)
        self.assertEqual(observed["initial"], {"A":"left", "B":"center", "C":"right"})
        with self.assertRaisesRegex(ValueError, "identifier"):
            capture.load_table_capture(self.output, expected_id="0"*32)
        with self.assertRaises(FileExistsError):
            self.take(self.paths)

    def test_tampering_with_previous_or_accepted_frame_survey_and_receipt_is_detected(self):
        self.take(self.paths)
        for name, replacement in (("window/first.png", self.paths[-1].read_bytes()),
                                  ("frame.png", self.paths[0].read_bytes()),
                                  ("survey.json", self.survey.read_bytes()+b"\n")):
            with self.subTest(name=name):
                path = self.output/name
                original = path.read_bytes()
                path.write_bytes(replacement)
                with self.assertRaises(ValueError):
                    capture.load_table_capture(self.output)
                path.write_bytes(original)
        path = self.output/"receipt.json"
        value = json.loads(path.read_bytes())
        value["observation"]["initial"]["A"] = "buffer"
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            capture.load_table_capture(self.output)

    def test_visually_identical_pixels_with_different_png_encodings_are_refused(self):
        image = self.cv.imread(str(self.paths[0]), self.cv.IMREAD_GRAYSCALE)
        for i, path in enumerate(self.paths):
            self.cv.imwrite(str(path), image, [self.cv.IMWRITE_PNG_COMPRESSION, i])
        self.assertNotEqual(self.paths[0].read_bytes(), self.paths[1].read_bytes())
        record = self.take(self.paths)
        self.assertEqual((record["status"], record["reason"]), ("refused", "duplicate_pixels"))
        self.assertFalse((self.output/"frame.png").exists())
        with self.assertRaisesRegex(ValueError, "no accepted frame"):
            capture.load_table_capture(self.output)

    def test_missing_frame_breaks_agreement_and_recovery_requires_three_new_observations(self):
        missing = self.root/"missing.png"
        record = self.take([self.paths[0], self.paths[1], missing, *self.paths[:3]])
        self.assertEqual(record["frames"][2]["reason"], "frame_rejected")
        self.assertFalse(record["frames"][2]["registration_valid"])
        self.assertEqual(record["accepted_frame_index"], 5)

    def test_pairwise_drift_and_alternating_zones_fail(self):
        positions = {**self.generator["ANCHORS"], **self.generator["TIDY"]}
        for path, dx in zip(self.paths, [-.0013, 0., .0013]):
            positions[10] = (.3+dx, -.055)
            self.cv.imwrite(str(path), self.generator["draw"](centers=positions))
        record = self.take(self.paths[:3])
        self.assertEqual((record["status"], record["reason"]), ("refused", "position_drift"))
        alt = self.frame("moved", 4, source="example.png")
        second = capture.capture_table_burst(self.survey, self.root/"other", frames=[self.paths[0], self.paths[1], alt])
        self.assertEqual(second["reason"], "zone_change")

    def test_device_opens_only_on_explicit_selection_sets_resolution_and_reports_delivery_time(self):
        device = MagicMock()
        device.read.side_effect = [(True, self.cv.imread(str(p))) for p in self.paths]
        with patch("cv2.VideoCapture", return_value=device) as op:
            self.take(self.paths)
            op.assert_not_called()
            live = capture.capture_table_burst(self.survey, self.root/"mock-camera", camera=4)
        op.assert_called_once_with(4)
        self.assertEqual(live["status"], "accepted")
        self.assertEqual(live["source"], "camera")
        self.assertEqual(live["timing"]["delivery"], "opencv_read_return")
        self.assertIsNone(live["timing"]["exposure_to_decision_ms"])
        self.assertEqual(device.read.call_count, 3)
        device.set.assert_any_call(self.cv.CAP_PROP_FRAME_WIDTH, 960)
        device.set.assert_any_call(self.cv.CAP_PROP_FRAME_HEIGHT, 720)
        device.release.assert_called_once()

    def test_unavailable_wrong_size_and_expired_camera_refuse_without_accepting_geometry(self):
        device = MagicMock()
        device.isOpened.return_value = False
        with patch("cv2.VideoCapture", return_value=device):
            record = capture.capture_table_burst(self.survey, self.output, camera=0)
            self.assertEqual((record["status"], record["reason"]), ("refused", "camera_unavailable"))
            device.read.assert_not_called()
            device.release.assert_called_once()
            device.isOpened.return_value = True
            device.read.return_value = (True, self.cv.imread(str(self.paths[0]))[:100])
            wrong = capture.capture_table_burst(self.survey, self.root/"wrong", camera=0)
            self.assertEqual(len(wrong["frames"]), capture.MAX_FRAMES)
            self.assertEqual(wrong["status"], "refused")
            self.assertIn("size", wrong["frames"][0]["detail"])
            clock = [0]
            def slow_read():
                clock[0] += int((capture.MAX_CAMERA_WALL_MS+100)*1e6)
                return True, self.cv.imread(str(self.paths[0]))
            device.read.side_effect = slow_read
            with patch.object(capture, "perf_counter_ns", side_effect=lambda: clock[0]):
                late = capture.capture_table_burst(self.survey, self.root/"late", camera=0)
            self.assertEqual((late["status"], late["reason"]), ("refused", "camera_deadline"))

    def test_cli_capture_refusal_and_accepted_source_for_remember_and_preview(self):
        def run(args):
            with redirect_stdout(StringIO()) as output:
                result = studio.main(args)
            return result, json.loads(output.getvalue())
        prefix = ["capture", "--survey", str(self.survey), "--output"]
        status, _ = run([*prefix, str(self.root/"short"), "--frames", str(self.paths[0])])
        self.assertEqual(status, 1)
        status, receipt = run([*prefix, str(self.output), "--frames", *map(str, self.paths[:3])])
        self.assertEqual((status, receipt["status"]), (0, "accepted"))
        later = ["--capture", str(self.output), "--directory", str(self.root/"studio")]
        self.assertEqual(run(["remember", *later])[0], 0)
        status, preview = run(["preview", *later])
        self.assertEqual(status, 0)
        self.assertEqual(preview["plan"]["moves"], [])
        self.assertFalse(preview["executed"])
