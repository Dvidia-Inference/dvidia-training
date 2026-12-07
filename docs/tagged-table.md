# A tagged tabletop, from photo to simulation

These two 960 × 720 PNGs are generated geometric fixtures. In the reference, A is on the left, B in the center and C on the right. In the second image the camera viewpoint changes and C sits in the buffer. All three blocks have small offsets from their slot centers. Both PNGs use the same synthetic survey.

With the `observations` extra installed, run these commands from the checkout.

```sh
dvidia-train table remember --image examples/tagged-table/reference.png --survey examples/tagged-table/survey.json
dvidia-train table preview --image examples/tagged-table/example.png --survey examples/tagged-table/survey.json
```

To execute the move in simulation, run `dvidia-train table tidy` with the same image and survey plus `--assets` pointing to the installed PiPER assets. This stage also uses the `arm` extra. To reproduce the image-only timing, run `python scripts/measure-table-tag-import.py`. To redraw the images and example survey, run `python scripts/generate_tagged_table.py`.

## Set up a physical capture

1. Start with the same four slot coordinates, three upright 40 mm cubes and table height as the PiPER scene. Use the robot base as the XY datum. The table surface is at z = 60 mm and the cube tops are at z = 100 mm.
2. Print the [A4 marker sheet](../examples/tagged-table/markers.pdf) at actual size. Check the 50 mm scale line with a ruler before cutting. Its eight `DICT_4X4_50` markers have 22 mm black outer squares. Keep a white margin around each one. Center IDs 10, 11 and 12 on the top faces of A, B and C. Align the printed edges with the cube faces.
3. Mount fixed IDs 0–3 around the workspace and a fifth check marker, ID 4, within that frame. Put all five on supports at the height of the marked cube tops. Orient their printed top and right edges toward base +Y and +X respectively. Measure each center independently in the robot-base frame and retain the survey method and measurement uncertainty. A board whose coordinates were only measured relative to itself cannot establish the arm's origin.
4. Calibrate the camera at the resolution and optical settings used for capture. Record focal lengths, principal point and the five Brown–Conrady distortion coefficients. Export a lossless, uncropped PNG at that resolution. For an already rectified image, supply the intrinsics for the rectified pixels and zero distortion. OpenCV describes how to calibrate with a board at several orientations. [ChArUco calibration](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html)
5. Copy the survey schema from the example, replace **all** coordinates and camera data with your measured values and set `source` to `measured`. Each image must show every marker. Keep the frame and survey together for replay.

The importer fits the table projection from 16 corners on IDs 0–3 after lens correction. It then measures the agreement of the withheld corners on ID 4. Every reference corner must agree to within 2 pixels and 1.5 mm. Each estimated block center must lie within the native ±4 mm per-axis envelope, allowing an inward margin for the observed registration discrepancy. Duplicate IDs, missing tags, rotated or distorted cube tags and multiple blocks mapped to one zone cause refusal. The image and survey hashes identify the exact input bytes.

The import returns planar block centers. Single-frame geometry assumes the blocks rest on the table and the tags are mounted as surveyed. It cannot verify cube mass, identify unmarked obstacles or establish image freshness. A physical accuracy study needs independently measured block-center ground truth. Measure p50 and p95 position error, false acceptance of invalid layouts and the rate of abstention across viewpoints, lighting changes and partial occlusions. Timestamp exposure and simulator admission on the same clock to measure capture-to-simulation latency.

## Capture a stable observation

In Training Studio choose **Local camera**, select its device number, enter the path to the measured survey, and press **Capture table**. The camera opens on that button press. To try the same admission check offline, choose **Recorded PNG sequence** and enter three to nine local paths in acquisition order. The [Hugging Face kit](https://huggingface.co/datasets/Dvidia/piper-table-capture-v01) contains two generated sequences.

The workflow accepts the first three consecutive frames that pass registration, have distinct decoded pixels, agree on every zone and differ by at most 1.5 mm for each block center. A failed observation clears that window. The receipt retains the decision for each attempted frame. On acceptance, the local capture folder also stores the three PNGs and their survey. Remember, preview and tidy recheck them before use.

```sh
dvidia-train table capture --camera 0 --survey measured-survey.json --output tidy-capture
dvidia-train table remember --capture tidy-capture
dvidia-train table capture --camera 0 --survey measured-survey.json --output current-capture
dvidia-train table preview --capture current-capture
dvidia-train table tidy --capture current-capture --assets robot-assets
```

Each capture needs a new output directory. To replay a sequence, substitute `--frames a.png b.png c.png` for `--camera 0`. Camera receipts time the capture request and the return of each OpenCV camera read on the host clock. Exposure time, driver buffering, and the age of a recorded PNG remain unknown. Pixel differences alone cannot prove that a scene is fresh.

### Check the board against the robot base

For a board that might slide between sessions, print the [additional 22 mm marker](../examples/tagged-table/base-marker.pdf) at actual size. Mount ID 5 on its own support rigidly attached to the robot base. Put its center inside the anchor frame at block-top height, orient it like the fixed tags, and measure its XY directly from the base. Add `"base_witness_center_xy_m": [x, y]` in metres to the survey. The fit uses IDs 0–3. The software checks ID 4 on the board and all four corners of ID 5 separately. A missing or inconsistent base marker refuses the observation.

In four generated trials with a 7 mm board shift, this extra marker rejected all four wrong layouts. Moving ID 5 together with the board made all four errors invisible again. [Paired study](../benchmarks/table-base-witness-v01/README.md)

## Timing and accuracy of these fixtures

The included run used Python 3.12.9, OpenCV 5.0.0 with 10 OpenCV threads, and arm64 macOS. Across 40 warm in-process calls alternating between the two files, median import time was **2.35 ms** and p95 was **2.75 ms**. The maximum block-center error against the generated coordinates was **0.324 mm** in the reference view and **0.159 mm** in the moved view. The receipt contains individual elapsed times and held-out marker errors. [Timing receipt](../benchmarks/tagged-table-import-v01.json)

The timer spans local file reads, decode, detection, registration, validation and hashing. Live camera acquisition, Python startup, simulation and device motion require separate clocks. These fixtures exercise ideal projective geometry. Physical camera accuracy and live latency have yet to be measured.
