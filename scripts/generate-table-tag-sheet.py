"""Generate an A4 SVG of the 22 mm tabletop markers or the optional base marker."""
import argparse
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-witness", action="store_true", help="Print the marker mounted independently on the robot base.")
    args = parser.parse_args()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    print('<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">')
    print('<rect width="210" height="297" fill="white"/>')
    print('<g font-family="sans-serif" fill="black">')
    print('<text x="18" y="19" font-size="6">DVIDIA · Table observation markers</text>')
    print('<text x="18" y="29" font-size="3.5">Print at 100%. Measure the 50 mm line before cutting.</text>')
    print('<text x="18" y="36" font-size="3.5">Keep a white border around each tag. All black squares are 22 mm wide.</text>')
    labels = [(0, "Anchor 0"), (1, "Anchor 1"), (2, "Anchor 2"), (3, "Anchor 3"),
              (4, "Independent check 4"), (10, "Block A · ID 10"), (11, "Block B · ID 11"), (12, "Block C · ID 12")]
    if args.base_witness:
        labels = [(5, "Robot base · ID 5")]
        print('<text x="18" y="114" font-size="3.5">Attach this marker to a support fixed to the robot base, independent of the table board.</text>')
        print('<text x="18" y="121" font-size="3.5">Set its center at block-top height and measure its XY from the robot base.</text>')
        print('<text x="18" y="128" font-size="3.5">Enter the measured coordinates in base_witness_center_xy_m in your survey.</text>')
        print('<text x="18" y="135" font-size="3.5">Orient its printed top toward +Y. Its center must be inside the anchor frame.</text>')
    for i, (tag_id, label) in enumerate(labels):
        x, y = 36 + (i % 2) * 90, 50 + (i // 2) * 47
        bits = cv2.aruco.generateImageMarker(dictionary, tag_id, 6)
        # One continuous black square avoids seams along the black border.
        print(f'<g transform="translate({x} {y}) scale({22/6})"><rect width="6" height="6"/>')
        for row, col in zip(*bits.nonzero()):
            print(f'<rect x="{col}" y="{row}" width="1" height="1" fill="white"/>')
        print(f'</g><text x="{x+11}" y="{y+30}" text-anchor="middle" font-size="3.6">{label}</text>')
    print('<path d="M18 249v4m0-2h50m0-2v4" fill="none" stroke="black" stroke-width=".2"/>')
    print('<text x="18" y="260" font-size="3.5">50 mm between line centers</text>')
    print('<text x="18" y="272" font-size="3.5">Place tags at surveyed locations in the robot base frame. Markers 0–4 must</text>')
    print('<text x="18" y="279" font-size="3.5">share the plane of the block tops. Align the printed top of each anchor with +Y.</text>')
    print('</g></svg>')


if __name__ == "__main__":
    main()
