# When is a recorded table stable enough to simulate?

A single image can show a block in a plausible position while the block is moving. This experiment compares admitting the last image of a three-frame window with requiring agreement across all three images. The intended decision is that the three blocks rest in supported zones on a correctly surveyed table. Both methods receive the same final pixels.

We registered nine conditions on four new placement and camera seeds before generating the images. Neither camera exposure time nor motion between the sampled frames is observable in these synthetic PNGs. [Registration](registration.json)

| Fixed three-frame windows | Windows | Admitted from final image | Admitted from burst |
| --- | ---: | ---: | ---: |
| Stable shuffled table | 4 | 4 | 4 |
| Stable tidy table | 4 | 4 | 4 |
| Stable objects, moving camera | 4 | 4 | 4 |
| Middle frame occluded | 4 | 4 | 0 |
| Final frame occluded | 4 | 0 | 0 |
| Block changes zone | 4 | 4 | 0 |
| Block moves 5 mm within one zone | 4 | 3 | 0 |
| Same pixels in three differently encoded PNGs | 4 | 4 | 0 |
| All surveyed markers and blocks displaced by 7 mm | 4 | 4 | 4 |

Both methods admitted all **12 supported windows**. The single-image method admitted **19 of 24 unsupported windows**. Three-frame agreement reduced that to **4 of 24**. The extra temporal evidence changed 15 decisions, all in the intended direction. Each seed contributes all nine cases, so these deliberately selected windows do not estimate field failure probabilities. In eight separate recovery sequences the burst gate first admitted frame five in all eight, after an occlusion or a change of zone. [Per-case results](evidence/cases.jsonl)

For the supported windows, both methods reported the final image's block centers. The largest error against generator truth was **0.418 mm**. When the whole marker arrangement moved 7 mm relative to the robot base, both methods admitted all four windows and reported positions with **7.10–7.17 mm** maximum error per window. The independent check marker moved with the others. An anchored physical reference is necessary to measure that displacement. A fresh timestamp also requires a source that actually supplies it.

## Local timing

The benchmark ran one serial process on arm64 macOS 26.5.2, Python 3.12.9 and OpenCV 5.0.0. Across all 36 fixed windows, importing one final file took **4.82 ms median and 7.10 ms p95**. A burst decision took **15.64 ms median and 23.69 ms p95**. The whole burst call, including writing the output receipt and retained images, took **16.73 ms median and 25.05 ms p95**. The single-image comparator returns an estimate in memory. The burst returns a durable capture. The clocks exclude image generation, real camera cadence, exposure, transport, and motion of an arm. A live window of three distinct captures spans at least two acquisition intervals: about 67 ms at an evenly spaced 30 frames per second, before accounting for subsequent processing. [Timing and source hashes](evidence/summary.json)

The registered integration run remembered a tidy capture and initialized native PiPER physics from the accepted shuffled capture. PiPER moved C from buffer to right, finished A and B in their approved zones, and recorded zero critical-contact ticks over 832 control steps. This is one simulation on a supported scene. [Native simulation result](evidence/native-smoke.json)

## Reproduce

The input bundle contains all 148 synthetic PNGs and the submitted survey. Each row in the case log includes the true base-frame centers, source hashes and measured outcomes. The original worker receipts retain the per-frame detections, reasons and timestamps. [Input images and survey](evidence/inputs.zip) · [Worker receipts](evidence/receipts.zip)

Install the local training package with its observations extra. Run these commands from the training checkout. The first command checks the bundled input and source hashes, reconstructs decisions from the recorded observations, and recalculates the counts. The second runs the exact measured importers and generator from the source snapshot. The third uses the installed implementation to replay the original PNGs and compare its outputs with the registered results. Choose fresh output paths.

```sh
python scripts/audit-table-capture.py
python scripts/replay-table-capture.py frozen --out my-frozen-capture-run
python scripts/replay-table-capture.py release --out my-compatibility.json
```

The frozen reproduction matched the original input archive hash and both confusion matrices. A separate replay through the release implementation matched all 44 admission decisions and selected frames. Every accepted capture reopened successfully. [Release compatibility receipt](evidence/release-compatibility.json)

For the native integration check, install the arm extra, provide a working offscreen graphics context and point to the existing verified PiPER assets. Generate two compatible capture receipts as part of a run with the currently installed package.

```sh
python scripts/benchmark-table-capture.py --out my-current-capture-run
python scripts/simulate-capture-benchmark-case.py --study my-current-capture-run --assets /path/to/robot-assets
```
