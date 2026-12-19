"""Generate a standalone SVG from the same estimator and paired regressions."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from lab import compare, example
from locator import MAX_RESIDUAL, locate

PATH = Path(__file__).with_name("comparison.svg")
INK, DIM, GRID = "#102e42", "#435d70", "#d6e0e6"
TEAL, RUST, BLUE = "#006c63", "#a73915", "#2856aa"


def render():
    scores = compare()
    curves = {b: [locate(*example(b, i)).residual_sigma for i in range(1, 81)]
              for b in (2, 5)}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 500" '
        'width="1120" height="500" role="img" aria-labelledby="title desc">',
        '<title id="title">Two synthetic echoes and a single-delay fit</title>',
        '<desc id="desc">At 5 GHz the residual misses a 35 ps pair and rejects a '
        '64 ps pair. At 2 GHz it misses both. The table compares false reports '
        'and error among accepted single echoes.</desc>',
        '<rect width="1120" height="500" fill="#f7fafc" rx="18"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, s, size=17, color=INK, bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
                   f'{escape(str(s))}</text>')

    def line(x, y, xx, yy, color=GRID, dash="", width=1):
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="M{x} {y} L{xx} {yy}" stroke="{color}" '
                   f'stroke-width="{width}"{pattern}/>')

    label(30, 40, "When two echoes look like one", 27, INK, True)
    label(1090, 39, "SYNTHETIC   /   ROUND-TRIP DELAY", 15, DIM, True, "end")
    line(30, 61, 1090, 61)
    label(30, 96, "Residual after fitting one echo", 21, INK, True)
    label(30, 123, "No added noise. Scores use the benchmark noise scale.", 16, DIM)
    line(582, 85, 582, 463)
    def x(gap):
        return 72 + 5.85 * gap

    def y(score):
        return 395 - 15 * score

    for j in range(0, 17, 4):
        line(72, y(j), 540, y(j), RUST if j == MAX_RESIDUAL else GRID,
             "6 5" if j == MAX_RESIDUAL else "", 1.7 if j == MAX_RESIDUAL else 1)
        label(60, y(j) + 6, j, 16, DIM, anchor="end")
    for j in range(0, 81, 20):
        label(x(j), 422, j, 16, DIM, anchor="middle")
    label(72, 456, "Separation (ps)", 16, DIM)
    label(85, y(MAX_RESIDUAL) - 10, "Reject above 4", 16, RUST, True)
    for band, color, dash in [(5, TEAL, ""), (2, BLUE, "7 4")]:
        points = " ".join(f"{x(i):.2f},{y(z):.2f}" for i, z in enumerate(curves[band], 1))
        style = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3.5" '
                   f'points="{points}"{style}/>')
        start = 308 if band == 5 else 442
        line(start, 450, start + 28, 450, color, dash, 3.5)
        label(start + 36, 456, f"{band} GHz", 16, color, True)
    for gap, word, color in [(35, "missed", RUST), (64, "rejected", TEAL)]:
        value = curves[5][gap - 1]
        cy = y(value)
        svg.append(f'<circle cx="{x(gap):.2f}" cy="{cy:.2f}" r="6" fill="{color}" '
                   'stroke="white" stroke-width="2"/>')
        line(x(gap), round(cy - 7, 2), x(gap), round(cy - 46, 2), color, "3 3")
        label(x(gap) - 8, round(cy - 52), f"{gap} ps  /  {word}", 16, color, True, "end")
    label(615, 96, "Same 480 noisy trials", 21, INK, True)
    label(615, 123, "Each rule can report one delay or abstain.", 16, DIM)
    label(615, 168, "Outcome", 16, DIM, True)
    for name, pos in [("Peak ratio", 968), ("Residual", 1085)]:
        label(pos, 168, name, 16, DIM, True, "end")
    items = [
        ("Pairs reported as one", lambda s: f"{s['close'].false + s['far'].false} / 160"),
        ("Empty cases reported", lambda s: f"{s['empty'].false} / 80"),
        ("Single echoes accepted", lambda s: f"{len(s['all'].errors)} / 160"),
        ("Accepted MAE (ps)", lambda s: f"{s['all'].mae:.3f}"),
        ("Weighted cost", lambda s: s["all"].cost),
    ]
    for j, (name, fmt) in enumerate(items):
        top = 182 + j * 45
        line(615, top, 1085, top)
        label(615, top + 29, name)
        label(968, top + 29, fmt(scores["ratio"]), 18, INK, False, "end")
        color = RUST if j in (1, 3) else TEAL
        label(1085, top + 29, fmt(scores["residual"]), 18, color, True, "end")
    label(615, 433, "Each wrong report costs 5, each rejected single costs 1.", 16, DIM)
    label(615, 458, "Both rules withheld all 80 missing-reference cases.", 16, DIM)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the committed SVG differs")
    if parser.parse_args().check:
        if PATH.read_text(encoding="utf-8") != render():
            raise SystemExit("Figure differs. Inspect the results before regenerating.")
        print("Figure matches the computed results.")
    else:
        PATH.write_text(render(), encoding="utf-8", newline="\n")
