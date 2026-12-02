"""A file observation, preview and native run share the same remembered table."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import importlib.util
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

from dvidia_training import tidy_table_studio as studio


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "tagged-table"


@unittest.skipUnless(importlib.util.find_spec("cv2"), "requires the observations extra")
class TablePhotoFlow(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.assets = self.root / "assets"

    def photo(self, name):
        return {"image": str(EXAMPLES / name), "survey": str(EXAMPLES / "survey.json")}

    def remember(self):
        return studio.table_worker("remember", self.root, self.assets, None, False,
                                   photo=self.photo("reference.png"))

    def test_photo_reference_and_preview_need_no_arm_assets(self):
        with patch("dvidia_training.tidy_table.capture_table", side_effect=AssertionError), \
             patch("dvidia_training.tidy_table.run_table_case", side_effect=AssertionError):
            saved = self.remember()
            self.assertEqual(saved["scene_setup"]["mode"], "not_requested")
            self.assertIsNone(saved["photo_intake"]["observation"]["exposure_age_ms"])
            args = ["preview", "--image", str(EXAMPLES / "example.png"), "--survey",
                    str(EXAMPLES / "survey.json"), "--directory", str(self.root)]
            with redirect_stdout(StringIO()) as printed:
                self.assertEqual(studio.main(args), 0)
            record = json.loads(printed.getvalue())
            self.assertEqual(record["plan"]["moves"], [{"object":"C", "from":"buffer", "to":"right"}])
            self.assertFalse(record["executed"])
            state = studio.table_state(self.root)
            self.assertEqual(state["preview"], record)
            self.assertIsNone(state["run"])
            self.remember()
            self.assertIsNone(studio.table_state(self.root)["preview"])

    def test_tidy_applies_measured_offsets_and_times_motion_from_file_intake(self):
        ref = self.remember()
        self.assets.mkdir()
        def simulate(reference, layout, *, assets, offsets_xy, frame_sink):
            return {"status":"completed", "success":True, "moves":[{"first_motion_monotonic_s":perf_counter()}],
                    "initial":layout, "offsets_xy":offsets_xy}

        with patch("dvidia_training.tidy_table.run_table_case", side_effect=simulate):
            record = studio.table_worker("tidy", self.root, self.assets, None, False, ref["id"],
                                         photo=self.photo("example.png"))
        intake = record["photo_intake"]
        self.assertEqual(intake["observation"]["offsets_xy"], record["result"]["offsets_xy"])
        self.assertEqual(record["result"]["initial"], intake["observation"]["initial"])
        self.assertGreaterEqual(intake["file_to_first_motion_ms"], intake["import_wall_ms"])
        self.assertEqual(studio.table_state(self.root)["run"], record)
        with patch("dvidia_training.tidy_table.run_table_case", return_value={"status":"tidy", "moves":[]}):
            noop = studio.table_worker("tidy", self.root, self.assets, None, False, ref["id"],
                                       photo=self.photo("reference.png"))
        self.assertIsNone(noop["photo_intake"]["file_to_first_motion_ms"])

    def test_changed_survey_refused_before_execution_and_failed_observation_preserves_reference(self):
        first = self.remember()
        self.assets.mkdir()
        survey = self.root / "another-survey.json"
        survey.write_bytes((EXAMPLES / "survey.json").read_bytes() + b"\n")
        with patch("dvidia_training.tidy_table.run_table_case", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "different survey"):
                studio.table_worker("tidy", self.root, self.assets, None, False, first["id"],
                                    photo={**self.photo("example.png"), "survey":str(survey)})
        with self.assertRaises(ValueError):
            studio.table_worker("remember", self.root, self.assets, None, False,
                                photo=self.photo("example.png"))
        state = studio.table_state(self.root)
        self.assertEqual(state["reference"], first)
        self.assertIsNone(state["run"])

    def test_missing_half_of_photo_input_fails_without_overwriting_reference(self):
        saved = self.remember()
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            studio.main(["remember", "--image", str(EXAMPLES / "example.png"), "--directory", str(self.root)])
        self.assertIn("--image and --survey together", error.getvalue())
        self.assertEqual(studio.table_state(self.root)["reference"]["id"], saved["id"])
