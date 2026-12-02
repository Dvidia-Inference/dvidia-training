# Reusing the PiPER table between observations

On a known simulated table, a persistent worker can keep the arm model, calibrated camera, kinematics and renderer ready for a new arrangement. Each request gets fresh physics state, applies its own starting positions, settles the blocks and takes a new image. Both variants use the original 1 ms MuJoCo step, identical controller and independent task scorer.

## Measured latency

We compared the regular episode path, which reconstructs the scene per request, with a worker that prepared the scene once. The [registration](registration.json) fixes 16 new jitter seeds and eight arrangement/rule combinations before evaluation. Each combination ran once in each execution order. The two workers used separate Python processes on the same Apple M5 and ran serially. Both read the original approved table reference from disk. The cases reuse a familiar workspace and known types of shuffle.

| Local wall time | Rebuild per request, median / p95 | Reuse, median / p95 | Paired requests |
| --- | ---: | ---: | ---: |
| Set up and settle this episode | 351 / 896 ms | 19 / 39 ms | 16 |
| First table decision | 400 / 1,081 ms | 51 / 151 ms | 16 |
| First simulated arm motion | 390 / 852 ms | 56 / 197 ms | 12 |
| Decision to leave a tidy table alone | 615 / 1,386 ms | 72 / 105 ms | 4 |
| Entire episode including failed attempts | 2,097 / 5,303 ms | 2,029 / 4,732 ms | 16 |

The twelve moving requests all reached their first measured 0.001 rad excursion sooner with reuse. Median paired saving was 334 ms. Among moving scenes the median complete-episode time was 2.95 s with rebuilding and 2.64 s with reuse. The bulk of a move still runs the same contact simulation and controller.

The reusable worker spent **2.066 s preparing the scene** before accepting work. On the first, already-tidy layout, preparation plus decision took **2.161 s**, versus **1.493 s** on the rebuild path, excluding worker startup. In the registered order, cumulative decision time recovered that setup cost at the second request. This crossover comes from one sequence and one preparation measurement. The sum of the 16 full episode times was 41.79 s with rebuilding and 37.56 s with reuse including preparation.

Both measurements include copying a state snapshot at setup and copying an RGB frame per decision. The clock excludes interpreter startup, interprocess dispatch, earlier reference capture, downloads and evidence hashing. Setup includes native settling and renderer creation on the rebuild path. Percentiles use linear interpolation on small samples. Process isolation prevents shared graphics resources between variants. The host OS can cache files across processes. Timings cover generated camera pixels in simulation. A physical camera, its exposure and transport, and estimating real geometry have separate latency and accuracy budgets.

## Outcome and fidelity

Both variants restored six of twelve shuffled tables, failed on the same six, and left all four already-tidy tables untouched. All 28 corresponding RGB frames had identical SHA-256 hashes. Initial and final native joint/object states and velocities, planner decisions, move phases, lift distances, object positions after moves, first motion ticks, critical contacts and final scorer results matched in all 16 pairs. The largest absolute difference among the compared numeric values was zero. Intermediate native states between the recorded snapshots and move events were not saved.

A separate [compatibility check](evidence/legacy-replay.json) replayed a prior success, failure and no-op through the current rebuild path. Their decisions, completion checks and per-move native measurements matched the original v0.1 receipts. They are excluded from the timing table.

## Reproduce

Use the training source with its arm dependencies, a working MuJoCo offscreen graphics context, and the previously fetched PiPER assets. The measured host used arm64 macOS 26.5.2, Python 3.12.9, NumPy 2.5.3 and MuJoCo 3.15.0. From the checkout, choose an empty output directory.

```sh
PYTHONPATH=src python scripts/benchmark-table-reuse.py --assets robot-assets --out my-table-reuse-run
```

The [summary](evidence/summary.json) includes source digests, preparation, worker startup, timing scope and the subsequent-request statistics. The [paired evidence](evidence/pairs.jsonl) contains the individual times, outcomes, frame hashes and native snapshots for both variants.

## From a tagged image to a plan

The installed dev7 wheel read the two 960 × 720 synthetic camera fixtures outside the checkout. On the shuffled image every preview returned a single move, C from the buffer to the right zone. On the reference image every preview returned an empty plan. The resident worker's median wall time from the shuffled file to the plan was 2.51 ms (p95 2.74 ms, 50 calls), or 2.85 ms including both record writes. A fresh CLI invocation took 105.76 ms end to end (p95 110.46 ms, 10 calls). Ten separate interpreter starts took a median 88.33 ms to import the CLI, planner and OpenCV. These times describe repeat reads of the same two files on this host. Camera exposure and delivery time were unmeasured. [Installed preview receipt](evidence/installed-photo-preview.json)

One installed CLI simulation placed C in the right zone, left A and B in their approved zones and registered zero critical-contact ticks. This counted once, separately from the 16 paired trials. [Installed simulation receipt](evidence/installed-photo-simulation.json)

To repeat the preview measurement, install the wheel with its observations and arm extras into a virtual environment, download the three tagged-table fixture files and run the script with that environment's Python in isolated mode. Choose a fresh output path.

```sh
python -I scripts/measure-tagged-table-preview.py --fixtures examples/tagged-table --out installed-preview.json
```
