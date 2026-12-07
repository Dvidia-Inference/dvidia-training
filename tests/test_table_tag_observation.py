import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dvidia_training.table_tag_observation import import_table_image


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "tagged-table"


@unittest.skipUnless(importlib.util.find_spec("cv2"), "requires the observations extra")
class TableTagImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = runpy.run_path(str(EXAMPLES.parents[1] / "scripts" / "generate_tagged_table.py"))

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.survey = EXAMPLES / "survey.json"
        self.placements = {**self.fixture["ANCHORS"], **self.fixture["SHUFFLE"]}

    def render(self, **kwargs):
        import cv2
        path = self.folder / "captured.png"
        self.assertTrue(cv2.imwrite(str(path), self.fixture["draw"](self.placements, **kwargs)))
        return path

    def assert_centers(self, result, expected):
        for idx, name in [(10, "A"), (11, "B"), (12, "C")]:
            self.assertLess(np.linalg.norm(np.array(result["centers_xy_m"][name]) - expected[idx]), .001)

    def test_shipped_frames_layout_offsets_and_byte_provenance(self):
        for name, goal, positions in [("reference.png", "right", "TIDY"), ("example.png", "buffer", "SHUFFLE")]:
            with self.subTest(name=name):
                image = EXAMPLES / name
                result = import_table_image(image, self.survey)
                self.assertEqual(result["initial"], {"A": "left", "B": "center", "C": goal})
                self.assertEqual(result["image_sha256"], hashlib.sha256(image.read_bytes()).hexdigest())
                self.assertEqual(result["survey_sha256"], hashlib.sha256(self.survey.read_bytes()).hexdigest())
                self.assertIsNone(result["exposure_age_ms"])
                self.assertEqual(result["survey_source"], "synthetic_fixture")
                self.assert_centers(result, self.fixture[positions])
                np.testing.assert_allclose(result["offsets_xy"]["C"],
                    np.asarray(result["centers_xy_m"]["C"]) - ((.40, .055) if goal == "right" else (.30, .055)))

    def test_camera_reposition_recovers_same_measured_coordinates(self):
        original = import_table_image(self.render(), self.survey)
        moved = import_table_image(self.render(moved_camera=True), self.survey)
        self.assertNotEqual(original["image_sha256"], moved["image_sha256"])
        self.assertEqual(original["initial"], moved["initial"])
        self.assert_centers(original, self.placements)
        self.assert_centers(moved, self.placements)
        self.assertEqual(moved["fit_anchor_ids"], [0, 1, 2, 3])
        self.assertEqual(moved["independent_check_id"], 4)

    def test_shifted_withheld_tag_refuses(self):
        self.placements[4] = (.358, .01)
        with self.assertRaisesRegex(ValueError, "Tag 4"):
            import_table_image(self.render(), self.survey)

    def test_base_witness_must_remain_registered_when_the_board_moves(self):
        base_xy = [.345, -.020]
        calibrated = self.folder / "base.json"
        calibrated.write_text(json.dumps({**json.loads(self.survey.read_bytes()), "base_witness_center_xy_m":base_xy}))
        with self.assertRaisesRegex(ValueError, "base marker .*missing"):
            import_table_image(self.render(), calibrated)
        self.placements[5] = base_xy
        observed = import_table_image(self.render(moved_camera=True), calibrated)
        self.assertEqual(observed["base_witness"]["id"], 5)
        self.assertEqual(observed["fit_anchor_ids"], [0, 1, 2, 3])
        self.placements = {i:(xy[0]+.007, xy[1]) for i, xy in self.placements.items() if i != 5}
        self.placements[5] = base_xy
        with self.assertRaisesRegex(ValueError, "base marker disagrees"):
            import_table_image(self.render(moved_camera=True), calibrated)

    def test_calibrated_radial_distortion_applies_to_observed_corners(self):
        import cv2
        calibration = json.loads(self.survey.read_bytes())
        coefficients = [.42, .06, 0., 0., 0.]
        calibration["distortion_k1_k2_p1_p2_k3"] = coefficients
        survey = self.folder / "lens.json"
        survey.write_text(json.dumps(calibration))
        matrix = np.array([[950., 0, 480.], [0, 950., 360.], [0, 0, 1.]])
        y, x = np.mgrid[:720, :960].astype(np.float32)
        pixels = np.stack([x, y], axis=-1).reshape(-1, 1, 2)
        remap = cv2.undistortPoints(pixels, matrix, np.array(coefficients), P=matrix).reshape(720, 960, 2)
        distorted = cv2.remap(self.fixture["draw"](), remap, None, cv2.INTER_NEAREST, borderValue=255)
        photo = self.folder / "distorted.png"
        self.assertTrue(cv2.imwrite(str(photo), distorted))
        self.assert_centers(import_table_image(photo, survey), self.placements)
        with self.assertRaisesRegex(ValueError, "Tag"):
            import_table_image(photo, self.survey)

    def test_missing_or_duplicated_marker_refuses(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            import_table_image(self.render(printed_ids={11: 12}), self.survey)
        self.placements.pop(10)
        with self.assertRaisesRegex(ValueError, "missing"):
            import_table_image(self.render(), self.survey)

    def test_excessive_offset_and_misaligned_cube_refuse(self):
        with self.assertRaisesRegex(ValueError, "orientation"):
            import_table_image(self.render(rotate={12: 12}), self.survey)
        self.placements[12] = (.308, .055)
        with self.assertRaisesRegex(ValueError, "4 mm"):
            import_table_image(self.render(), self.survey)

    def test_wrong_camera_profile_and_truncated_image_refuse(self):
        calibration = json.loads(self.survey.read_bytes())
        calibration["image_size_px"] = [640, 480]
        wrong = self.folder / "camera.json"
        wrong.write_text(json.dumps(calibration))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            import_table_image(EXAMPLES / "reference.png", wrong)
        broken = self.folder / "broken.png"
        broken.write_bytes(b"not a PNG")
        with self.assertRaisesRegex(ValueError, "PNG"):
            import_table_image(broken, self.survey)
