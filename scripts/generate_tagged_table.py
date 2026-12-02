"""Render geometric camera fixtures. These images and survey are synthetic."""

import json
from pathlib import Path

import cv2
import numpy as np


ANCHORS = {0: (.24, -.11), 1: (.46, -.11), 2: (.46, .11), 3: (.24, .11), 4: (.35, .01)}
SHUFFLE = {10: (.3012, -.0556), 11: (.3990, -.0535), 12: (.3015, .0558)}
TIDY = {**SHUFFLE, 12: (.4015, .0558)}
SURVEY = {
    "schema": "dvidia.table-tag-survey/v1", "source": "synthetic_fixture", "frame": "robot_base",
    "image_size_px": [960, 720], "intrinsics_fx_fy_cx_cy": [950., 950., 480., 360.],
    "distortion_k1_k2_p1_p2_k3": [0., 0., 0., 0., 0.],
    "tag_side_m": .022, "tag_plane_z_m": .10,
    "anchor_centers_xy_m": {str(idx): xy for idx, xy in ANCHORS.items()},
}


def draw(centers=None, *, moved_camera=False, rotate=None, printed_ids=None):
    """Paint tags in a pinhole image using a known plane-to-image map."""
    if centers is None:
        centers = {**ANCHORS, **SHUFFLE}
    rotate = rotate or {}
    printed_ids = printed_ids or {}
    plane = np.float32([[.22, .14], [.48, .14], [.48, -.14], [.22, -.14]])
    corners = ([[140, 135], [778, 65], [808, 593], [100, 670]] if moved_camera
               else [[205, 80], [759, 110], [815, 665], [125, 598]])
    project = cv2.getPerspectiveTransform(plane, np.float32(corners))
    glyph_corners = np.float32([[0, 0], [119, 0], [119, 119], [0, 119]])
    table = np.full((720, 960), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    square = .011 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    for idx, xy in centers.items():
        angle = np.deg2rad(rotate.get(idx, 0))
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        world = (square @ rotation.T + xy).astype(np.float32).reshape(-1, 1, 2)
        pixels = cv2.perspectiveTransform(world, project)
        transform = cv2.getPerspectiveTransform(glyph_corners, pixels.reshape(4, 2))
        code = cv2.aruco.generateImageMarker(dictionary, printed_ids.get(idx, idx), 120)
        glyph = cv2.warpPerspective(code, transform, (960, 720), flags=cv2.INTER_NEAREST, borderValue=255)
        np.minimum(table, glyph, out=table)
    return table


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "examples" / "tagged-table"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "survey.json").write_text(json.dumps(SURVEY, indent=2) + "\n")
    for name, positions, moved in (("reference", TIDY, False), ("example", SHUFFLE, True)):
        if not cv2.imwrite(str(folder / f"{name}.png"), draw({**ANCHORS, **positions}, moved_camera=moved)):
            raise OSError("Could not write the synthetic camera image.")
