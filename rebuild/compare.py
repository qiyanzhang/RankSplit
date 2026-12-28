"""Compare new predictions and optional baselines against historical selections."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from ranksplit import ranksplit
from .infer import ROOT, SOURCES, TASKS, verify
from .baselines import nearest, smooth_gini, fast, sets_search, vgg


def compare(folder, nns=False, calibrate=False, sets=None):
    task = (folder / "task.txt").read_text().strip()
    if task not in TASKS:
        raise ValueError(task)
    p = np.load(folder / "probabilities.npy", allow_pickle=False)
    support = np.load(folder / "views.npy", allow_pickle=False)
    if support.shape != (len(p), 4) or not np.isfinite(p).all():
        raise ValueError("Invalid inputs")
    budgets = (100, 300, 500) if task in TASKS[:6] else (300,)

    def query(ids, dirs):
        return support[np.ix_(ids, ["UDLR".index(d) for d in dirs])]

    selected = {}
    for b in budgets:
        result = ranksplit(p, b, query)
        selected["RankSplit" if task in TASKS[:6] else "split", b] = result.selected
    if nns or calibrate:
        features = np.load(folder / "features.npy")
        if nns:
            knn, _ = nearest(features)
            score = smooth_gini(p, knn)
            for b in budgets:
                selected["NNS-DG", b] = np.argsort(-score, kind="stable")[:b]
        if calibrate:
            with np.load(folder / "calibration.npz") as calibration:
                score, _ = fast(features, p, calibration)
            for b in budgets:
                selected["FAST-adapt", b] = np.argsort(score, kind="stable")[:b]
    if (folder / "full_msr.npy").is_file():
        score = np.load(folder / "full_msr.npy")
        for b in budgets:
            selected["Full-MSR", b] = np.argsort(score, kind="stable")[:b]
    if sets:
        if task in TASKS[:4]:
            values = np.load(verify(sets, SOURCES[task]["features_test_sha256"]))
        elif task in TASKS[4:6]:
            x = vgg(np.load(folder / "pixels.npy", mmap_mode="r"), sets)
            x -= x.min(0)
            denom = x.max(0)
            denom[denom == 0] = 1
            values = x / denom
        else:
            raise ValueError("SETS is only defined for the six main tasks")
        for b in budgets:
            selected["SETS", b] = sets_search(p, values, b)
    with (ROOT / "reference/ordered_ids.csv").open() as fp:
        expected = {
            (r["method"], int(r["B"])): r["sha256"]
            for r in csv.DictReader(fp)
            if r["task"] == task
            and r["section"] in ("baselines", "extra", "full")
            and r["stage"] == "selected"
        }
    # Load outcomes only after all selections have been finalized.
    a = np.loadtxt(
        ROOT / "data/evaluation" / (task + ".csv"), delimiter=",", skiprows=1, dtype=int
    )
    if len(p) != len(a) or not np.array_equal(a[:, 0], np.arange(len(p))):
        raise ValueError("Pool length or ID mismatch")
    predictions = p.argmax(1)
    mismatch = np.count_nonzero(predictions != a[:, 2])
    print(task, "changed original classes:", mismatch)
    errors = predictions != a[:, 3]
    ok = mismatch == 0
    for key, ids in selected.items():
        digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        match = digest == expected[key]
        print(
            key[0],
            key[1],
            int(errors[ids].sum()),
            "errors, ordered IDs:",
            "matched" if match else "DIFFERENT",
        )
        ok &= match
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--nns", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument(
        "--sets",
        type=Path,
        help="SETS features (development) or VGG16 no-top H5 (evaluation)",
    )
    args = ap.parse_args()
    if not compare(args.folder, args.nns, args.fast, args.sets):
        raise SystemExit(1)
