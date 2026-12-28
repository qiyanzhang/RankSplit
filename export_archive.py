"""Optional author tool. Export portable inputs from an extracted experimental tree.

Regular replay uses the supplied CSV files directly. Only run this utility on a
trusted original experiment tree. The output directory must be new.
"""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(f):
    with open(f, encoding="utf-8-sig") as s:
        yield from csv.DictReader(s)


def write(f, fields, seq):
    with open(f, "w", newline="") as s:
        w = csv.writer(s, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(seq)


T = [
    "cifar10_ResNet20",
    "cifar10_12conv",
    "SVHN_LeNet5",
    "Fashion_mnist_LeNet4",
    "CIFAR100_ResNet32",
    "ImageNetV2_ResNet50",
    "Food-101",
    "DTD",
    "FGVC-Aircraft",
]


def digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def export(source, dest):
    if not __debug__:
        raise RuntimeError("Run without -O for archive checks")
    R = source / "results"
    P = dest
    P.mkdir(parents=True, exist_ok=False)
    D = P / "data"
    for p in (D / "pools", D / "views", D / "evaluation", P / "reference"):
        p.mkdir(parents=True)

    for f in (source / "round18/configs/inputs.sha256").read_text().splitlines():
        h, j = f.split(maxsplit=1)
        if Path(j).is_absolute() or ".." in Path(j).parts:
            raise ValueError("Invalid relative input")
        if h != hashlib.sha256((source / j).read_bytes()).hexdigest():
            raise ValueError(j)
    print("All Round 18 direct inputs verified.")
    for i, t in enumerate(T):
        if i < 4:
            a = source / "data" / (t if i else "")
            x = np.load(a / "output_probability.npy")
            y = np.load(
                source
                / "data/round4_labels"
                / (["cifar10", "cifar10", "svhn", "fashion"][i] + ".npy")
            )
            assert set(np.flatnonzero(y != x.argmax(1))) == set(
                np.load(a / "mis_index_test.npy").ravel()
            )
            b = R / "round6" / t
        else:
            b = (
                R / "round8" / t
                if i < 6
                else R / "round10"
                if i == 6
                else R / "round15" / t
            )
            x = np.load(b / "original_prob.npy")
            if i < 6:
                a = list(read(b / "samples.csv"))
                assert all(
                    int(r["sample_id"]) == k
                    and int(r["predicted_class"]) == x[k].argmax()
                    for k, r in enumerate(a)
                )
                y = np.array([int(r["label"]) for r in a])
            elif i == 6:
                mp = {
                    r["class_name"]: int(r["model_column"])
                    for r in read(b / "class_mapping.csv")
                }
                y = np.array(
                    [
                        mp[r["archive_key"].split("/")[0]]
                        for r in read(b / "data_manifest.csv")
                    ]
                )
            else:
                rows = [
                    r for r in read(R / "round15/original_errors.csv") if r["task"] == t
                ]
                assert all(
                    int(r["sample_id"]) == j
                    and int(r["original_class"]) == x[j].argmax()
                    for j, r in enumerate(rows)
                )
                y = np.array([int(r["true_class"]) for r in rows])
        v = np.load(b / "view_support.npy")
        if i < 6:
            with np.load(R / "round17/cache" / t / "supplement.npz") as a:
                ix = a["ids"], a["dirs"]
                assert np.isnan(v[ix]).all()
                v[ix] = a["scores"]
        v = v[:, :4]
        pred = x.argmax(1)
        err = (y != pred).astype(int)
        g = 1 - np.square(x.astype(float)).sum(1)
        p0 = x.max(1).astype(float)
        ix = np.lexsort((np.arange(len(g)), -g))[: 1250 if i < 6 else 600]
        assert np.isfinite(v[ix, 2:]).all() and (
            i >= 6 or np.isfinite(v[ix[:1000]]).all()
        )
        cols = {"deepgini": g, "max_prob": p0}
        if i < 6:
            h = R / "round17/baselines" / t
            cols["nns_gini"] = np.load(h / "nns.npy")
            if i != 5:
                cols["fast_concentration"] = np.load(h / "fast.npz")["score"]
            if i in [4, 5]:
                cols["full_msr"] = [
                    float(r["support_mean"])
                    for r in read(R / "round9" / t / "full_scores.csv")
                ]
        assert len(err) == len(x) == len(v)
        write(
            D / "pools" / (t + ".csv"),
            "id " + " ".join(cols),
            ((k, *(float(c[k]) for c in cols.values())) for k in range(len(x))),
        )
        write(
            D / "views" / (t + ".csv"),
            "id U D L R",
            (
                (k, *[float(a) if np.isfinite(a) else "" for a in v[k]])
                for k in sorted(ix)
            ),
        )
        write(
            D / "evaluation" / (t + ".csv"),
            "id error predicted_class true_class",
            zip(range(len(err)), err, pred, y),
        )
        print(t, len(err), err.sum(), len(ix), np.isfinite(v[ix]).sum())
    sets = []
    ledger = {}
    for section in [
        "baselines",
        "sensitivity",
        "direction",
        "stability",
        "random_review",
        "extra",
        "full",
    ]:
        path = R / ("round18" if section == "random_review" else "round17") / section
        for stage in ["selected", "reviewed"]:
            if section in ["extra", "full"] and stage == "reviewed":
                continue
            seq = defaultdict(list)
            files = (
                [path / (stage + ".csv")]
                if section not in ("extra", "full")
                else [R / "round10/selected.csv", R / "round15/selected.csv"]
                if section == "extra"
                else [R / "round9" / t / "selected.csv" for t in T[4:6]]
            )
            for file in files:
                for r in read(file):
                    t = r.get("task", r.get("model", "Food-101"))
                    b = int(r.get("B", r.get("budget", 300)))
                    seed = int(r.get("seed", 0))
                    m = r["method"]
                    if section == "extra":
                        m = {
                            "RankSplit": "split",
                            "G": "split",
                            "\u4e24\u6ce2\u7ecf\u9a8c\u5dee\u8ddd\u6cd5": "gap",
                            "SAR-two-wave": "gap",
                        }.get(m)
                        if m is None:
                            continue
                    elif section == "full":
                        if m != "Bahat-MSR full":
                            continue
                        m = "Full-MSR"
                    x = int(r["sample_id"])
                    k = section, t, b, seed, m
                    seq[k].append(x)
                    if m == "SETS" and stage == "selected":
                        sets.append((t, b, len(seq[k]), x))
            for k, ids in seq.items():
                assert len(ids) == len(set(ids))
                ledger[k + (stage,)] = digest(ids)
    write(D / "sets_ids.csv", "task B position id", sets)
    write(
        P / "reference/ordered_ids.csv",
        "section task B seed method stage sha256",
        ([*k, h] for k, h in sorted(ledger.items())),
    )
    print(len(ledger), "digests")

    mapdir = D / "mapping"
    mapdir.mkdir(exist_ok=True)

    for task, file, key in [
        (T[5], R / "round8" / T[5] / "samples.csv", "source_key"),
        (T[6], R / "round10/data_manifest.csv", "archive_key"),
    ] + [
        (task, R / "round15" / task / "manifest.csv", "official_key") for task in T[7:]
    ]:
        rows = list(read(file))
        assert all(int(r["sample_id"]) == i for i, r in enumerate(rows))
        write(
            mapdir / (task + ".csv"),
            "id source_key",
            ((i, r[key]) for i, r in enumerate(rows)),
        )
    for task in T[7:]:
        rows = list(read(R / "round15" / task / "classes.csv"))
        write(
            mapdir / (task + "_prompts.csv"),
            "class_id class_name prompt",
            ((x["class_id"], x["official_name"], x["prompt"]) for x in rows),
        )
    rows = list(read(R / "round10/class_mapping.csv"))
    write(
        mapdir / "Food-101_classes.csv",
        "class_name model_column",
        ((r["class_name"], r["model_column"]) for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    opts = parser.parse_args()
    export(opts.source, opts.dest)
