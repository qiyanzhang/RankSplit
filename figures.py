"""Draw alternative vector plots for the numerical results in Figures 3–6."""

from html import escape
from math import log10
from pathlib import Path
import argparse
from replay import MAIN, BUDGETS, rows

INK, BLUE, ORANGE, GRAY = "#152c43", "#006a73", "#b1491c", "#cad5dd"
NAMES = [
    "CIFAR-10 / ResNet20",
    "CIFAR-10 / 12Conv",
    "SVHN / LeNet5",
    "Fashion-MNIST / LeNet4",
    "CIFAR-100 / ResNet32",
    "ImageNetV2 / ResNet50",
]


class Plot:
    def __init__(self, title, subtitle):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="475" '
            'viewBox="0 0 1120 475" font-family="Arial, sans-serif">',
            f"<title>{escape(title)}</title>",
            '<rect width="1120" height="475" fill="white"/>',
        ]
        self.label(22, 34, title, 22, bold=True)
        self.label(22, 60, subtitle, 15)

    def label(self, x, y, text, size=14, anchor="start", color=INK, bold=False):
        self.parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(text))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=GRAY, width=1):
        self.parts.append(
            f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def point(self, x, y, color, radius=5):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    def save(self, f):
        f.write_text("\n".join(self.parts + ["</svg>"]), encoding="utf-8")


def panels(root, number):
    title, note = {
        3: (
            "Error gain over fixed review",
            "Updated minus fixed. Positive numbers indicate more errors found.",
        ),
        4: (
            "Error gain over random review",
            "Mean difference with 2.5th and 97.5th percentiles across 30 draws.",
        ),
        5: (
            "AUROC within the review interval",
            "Orange shows two views. Teal shows four views on the same candidates.",
        ),
    }[number]
    p = Plot(title, note)
    deltas = {(r["task"], int(r["B"])): r for r in rows(root / "S2.csv")}
    auc = {
        (r["task"], int(r["B"]), r["score"]): float(r["AUROC"])
        for r in rows(root / "S4.csv")
    }
    for i, task in enumerate(MAIN):
        p.label(20, 137 + 55 * i, NAMES[i])
        p.line(20, 160 + 55 * i, 1100, 160 + 55 * i)
    for j, b in enumerate(BUDGETS):
        center = 350 + 295 * j
        p.label(center, 98, f"B = {b}", 16, "middle", bold=True)
        lo, hi, ticks = {
            3: (-10, 10, [-10, 0, 10]),
            4: (-10, 20, [-10, 0, 10, 20]),
            5: (0.4, 0.85, [0.4, 0.5, 0.6, 0.7, 0.8]),
        }[number]

        def scale(v):
            return center - 120 + 240 * (v - lo) / (hi - lo)

        for tick in ticks:
            x = scale(tick)
            p.line(x, 110, x, 435, INK if tick == 0 else GRAY)
            p.label(x, 455, tick, 13, "middle")
        for i, task in enumerate(MAIN):
            y = 132 + 55 * i
            r = deltas[task, b]
            if number == 3:
                d = int(r["delta"])
                color = BLUE if d >= 0 else ORANGE
                p.line(scale(0), y, scale(d), y, color, 11)
                p.label(
                    scale(d) + (7 if d >= 0 else -7),
                    y + 5,
                    f"{d:+d}" if d else "0",
                    14,
                    "start" if d >= 0 else "end",
                    color,
                    True,
                )
            elif number == 4:
                x = scale(float(r["over_random"]))
                left, right = [scale(float(r[k])) for k in ("p025", "p975")]
                p.line(left, y, right, y, BLUE, 2)
                for edge in (left, right):
                    p.line(edge, y - 5, edge, y + 5, BLUE, 2)
                p.point(x, y, BLUE)
                p.label(x, y - 10, f"{float(r['over_random']):+.2f}", 12, "middle")
            else:
                x1, x2 = [scale(auc[task, b, k]) for k in ("Two", "Four")]
                p.line(x1, y, x2, y, INK, 2)
                for x, k, color, off in [
                    (x1, "Two", ORANGE, -9),
                    (x2, "Four", BLUE, 18),
                ]:
                    p.point(x, y, color)
                    p.label(x, y + off, f"{auc[task, b, k]:.3f}", 12, "middle", color)
    p.save(root / f"Fig{number}.svg")


def costs(root):
    p = Plot(
        "Query demand and error discovery at B = 300",
        "The markers show errors found. Horizontal position gives extra image–view evaluations on a logarithmic scale.",
    )
    points = list(rows(root / "costs.csv"))
    for j, task in enumerate(MAIN[4:]):
        x = 24 + j * 555
        p.label(x, 101, NAMES[j + 4], 17, bold=True)

        def scale(n):
            return x + 126 + 115 * (log10(n) - 3)

        for tick in (1000, 10000, 100000, 500000):
            p.line(scale(tick), 118, scale(tick), 418)
            p.label(scale(tick), 446, f"{tick:,}", 13, "middle")
        data = [r for r in points if r["task"] == task and int(r["B"]) == 300]
        for i, r in enumerate(data):
            v = int(r["extra_queries"])
            y = 148 + i * 59
            color = BLUE if r["method"] == "RankSplit" else INK
            p.label(x, y + 5, r["method"], 15, color=color, bold=color == BLUE)
            p.line(scale(1000), y, scale(v), y, color, 2)
            p.point(scale(v), y, color)
            p.label(scale(v) + 10, y + 5, r["F"], 15, color=color, bold=True)
            p.label(scale(v), y + 22, f"{v:,} queries", 12, "middle")
    p.save(root / "Fig6.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "generated"
    )
    root = parser.parse_args().out
    for num in (3, 4, 5):
        panels(root, num)
    costs(root)
