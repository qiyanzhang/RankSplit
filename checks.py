"""Independent display-precision checks for the paper and replay outputs."""

import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_inputs():
    entries = (ROOT / "reference/inputs.sha256").read_text().splitlines()
    for line in entries:
        expected, rel = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("Input checksum mismatch: " + rel)
    print(f"Verified {len(entries)} input and reference files.")


def check_paper(tables):
    total = 0
    with (ROOT / "reference/paper.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = tables[row["table"]][int(row["row_index"])][row["field"]]
            w = row["printed"]
            if w == "—" or "/" in w:
                match = v == "" if w == "—" else v == w
            else:
                match = abs(float(v) - float(w)) <= 0.5000001 * 10 ** (
                    -int(row["decimals"])
                )
            if not match:
                raise ValueError(f"Paper mismatch: {row} vs {v}")
            total += 1
    print(f"Matched {total} entries from Tables 4–8 at printed precision.")
    results = tables["S1"]
    summary = []

    def compare(name, values, expected):
        v = math.fsum(values) / len(values)
        if abs(v - expected) > 0.00500001:
            raise ValueError(f"{name}: {v} vs {expected}")
        summary.append(dict(measure=name, n=len(values), value=v, paper=expected))

    for m, overall, held in (("Uniform-3", 1.53, 0.48), ("MSR-6B", 1.60, 1.11)):
        gains = [100 * (r["RankSplit"] - r[m]) / r["B"] for r in results]
        compare("Gain over " + m + " (pp)", gains, overall)
        compare("Evaluation gain over " + m + " (pp)", gains[12:], held)
    s = tables["S2"]
    compare("Updated minus fixed (pp)", [100 * r["delta"] / r["B"] for r in s], 0.86)
    compare(
        "Updated minus random (pp)", [100 * r["over_random"] / r["B"] for r in s], 0.97
    )
    c = tables["S6"]
    for name, target in [("fixed", 52.44), ("updated", 87.73)]:
        compare(
            name + " crossing coverage (%)",
            [100 * r[name + "_covered"] / r["crossings"] for r in c],
            target,
        )
    compare("8B minus 6B (errors)", [r["F8"] - r["F6"] for r in c], 0.78)
    compare("8B minus 6B (pp)", [100 * (r["F8"] - r["F6"]) / r["B"] for r in c], 0.29)
    return summary
