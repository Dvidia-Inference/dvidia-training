# Can the camera tell when the board has moved relative to the arm?

A board can produce internally consistent images after it slides. In this experiment all three blocks and all five original markers moved together by 7 mm along the robot’s X axis. An additional marker, ID 5, was either held at independently surveyed robot-base coordinates, covered, or deliberately moved with the board. The two configurations shared the same generated block positions, camera transforms and three-frame stability check. Only the optional marker and its survey entry differed. [Registration](protocol.json)

| Generated condition | Accepted with board markers | Accepted with board and base marker |
| --- | ---: | ---: |
| Aligned | 3/4 | 3/4 |
| Camera repositioned | 4/4 | 4/4 |
| Board and blocks slide 7 mm, base marker stationary | 4/4 | 0/4 |
| Base marker hidden | 3/4 | 0/4 |
| Board, blocks and base marker slide together | 4/4 | 4/4 |

Both configurations declined the same valid aligned sequence because the middle frame failed block A’s shape check. Worst accepted center error across the seven supported views was 0.61 mm. The unsupported shared shifts produced center errors up to 7.25 mm. The separately mounted marker detected those shifts only while its attachment and measured position stayed independent of the board. These are generated planar images with known coordinates. Physical mounting errors, lens noise, live capture delay and manipulation success require measurements on a real setup. [All 40 outcomes](results.jsonl) · [Summary](summary.json)

Run from a checkout with Python 3.12 and the observations extra installed. Choose an output directory that does not exist.

```sh
PYTHONPATH=src python scripts/benchmark-table-base-witness.py --out my-base-witness-run
```
