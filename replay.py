"""Replay the RankSplit experiments from frozen predictions with NumPy only."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from ranksplit import allocate, ordered
from checks import check_inputs, check_paper

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MAIN = (
    "cifar10_ResNet20",
    "cifar10_12conv",
    "SVHN_LeNet5",
    "Fashion_mnist_LeNet4",
    "CIFAR100_ResNet32",
    "ImageNetV2_ResNet50",
)
EXTRA = ("Food-101", "DTD", "FGVC-Aircraft")
BUDGETS = (100, 300, 500)
RANDOM = range(20261001, 20261031)
SUBSETS = range(2026001, 2026031)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def write(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def load(task):
    path = DATA / "pools" / (task + ".csv")
    header = path.read_text().splitlines()[0].split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    if not np.array_equal(a[:, 0], np.arange(len(a))):
        raise ValueError("Invalid pool ID order")
    scores = dict(zip(header[1:], a.T[1:]))
    views = np.full((len(a), 4), np.nan)
    for row in rows(DATA / "views" / (task + ".csv")):
        views[int(row["id"])] = [float(row[d] or "nan") for d in "UDLR"]

    def query(ids, directions):
        v = views[np.ix_(ids, ["UDLR".index(d) for d in directions])]
        if not np.isfinite(v).all():
            raise ValueError(f"Unobserved query on {task}: {directions}")
        return v

    return scores, query


def select(task, scores, query):
    """Produce all selections without access to evaluation labels."""
    records = {}
    g = scores["deepgini"]
    ids = np.arange(len(g))
    deep = ordered(ids, -g)
    is_main = task in MAIN
    sets = {b: [] for b in BUDGETS}
    if is_main:
        for item in rows(DATA / "sets_ids.csv"):
            if item["task"] == task:
                sets[int(item["B"])].append(int(item["id"]))

    def store(section, b, method, result, seed=0):
        if hasattr(result, "selected"):
            s, r = result.selected, result.reviewed
        else:
            s, r = np.asarray(result, dtype=int), None
        if len(s) != b or len(np.unique(s)) != b or s.min() < 0 or s.max() >= len(ids):
            raise ValueError((task, b, method))
        records[section, task, b, seed, method] = s, r

    def baseline(pool_order, b, seed=0):
        c = pool_order[: 2 * b]
        sec = "stability" if seed else "baselines"
        z = query(c, "LRU")
        q = (scores["max_prob"][c] + z.sum(axis=1)) / 4
        batch = allocate(c, b, query)
        for name, result in [
            ("RankSplit", batch),
            ("DeepGini", c[:b]),
            ("Uniform-3", ordered(c, z.mean(axis=1))[:b]),
            ("MSR-6B", ordered(c, q)[:b]),
            ("LR", ordered(c, z[:, :2].mean(axis=1))[:b]),
        ]:
            store(sec, b, name, result, seed)
        if seed:
            for m in ("updated", "fixed"):
                store(sec, b, m, allocate(c, b, query, m), seed)
            return
        # SETS supplied historical IDs. Feature baselines use frozen scores.
        store(sec, b, "SETS", sets[b])
        lc = 1 - scores["max_prob"].astype(np.float32)
        store(sec, b, "LC", ordered(ids, -lc)[:b])
        store(sec, b, "NNS-DG", ordered(ids, -scores["nns_gini"])[:b])
        if "fast_concentration" in scores:
            store(sec, b, "FAST-adapt", ordered(ids, scores["fast_concentration"])[:b])
        if "full_msr" in scores:
            store("full", b, "Full-MSR", ordered(ids, scores["full_msr"])[:b])

    if not is_main:
        for m in ("split", "gap"):
            store("extra", 300, m, allocate(deep[:600], 300, query, m))
        return records
    for b in BUDGETS:
        baseline(deep, b)
        c = deep[: 2 * b]
        for m in ("split", "updated", "fixed"):
            for first in ("LR", "UD", "LU"):
                store("direction", b, first + "-" + m, allocate(c, b, query, m, first))
            for j in range(6, 11):
                v = allocate(deep[: b * j // 4], b, query, m)
                store("sensitivity", b, f"{j / 4:.2f}-{m}", v)
            label = "RankSplit" if m == "split" else m.title()
            store("random_review", b, label, allocate(c, b, query, m))
        for seed in RANDOM:
            store(
                "random_review",
                b,
                "Random",
                allocate(c, b, query, "random", seed=seed),
                seed,
            )
        store("posthoc", b, "gap", allocate(c, b, query, "gap"))
        store("posthoc", b, "exhaustive", ordered(c, query(c, "UDLR").mean(1))[:b])
    if task in MAIN[4:]:
        for seed in SUBSETS:
            rng = np.random.Generator(np.random.PCG64(seed))
            subset = np.sort(rng.choice(len(g), 8000, replace=False))
            baseline(ordered(subset, -g[subset]), 300, seed)
    return records


def verify(records):
    actual = {}
    for k, pair in records.items():
        if k[0] == "posthoc":
            continue
        for stage, ids in zip(("selected", "reviewed"), pair):
            if ids is None or (k[0] == "extra" and stage == "reviewed"):
                continue
            raw = ",".join(map(str, ids)).encode("ascii")
            actual[k + (stage,)] = hashlib.sha256(raw).hexdigest()
    expected = {
        (
            r["section"],
            r["task"],
            int(r["B"]),
            int(r["seed"]),
            r["method"],
            r["stage"],
        ): r["sha256"]
        for r in rows(ROOT / "reference/ordered_ids.csv")
    }
    failed = [
        k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)
    ]
    if failed:
        raise ValueError(
            f"{len(failed)} archived ID checks failed: {sorted(failed)[:5]}"
        )
    print(f"Matched {len(actual)} ordered selection and review lists.")


def wtl(values):
    a = np.asarray(values)
    return f"{(a > 0).sum()}/{(a == 0).sum()}/{(a < 0).sum()}"


def discrimination(risk, errors):
    """Tie-aware AUROC and non-interpolated AP, grouping equal thresholds."""
    idx = np.argsort(-risk, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(risk[idx])), len(idx) - 1]
    tp = np.cumsum(errors[idx])[ends]
    fp = ends + 1 - tp
    if not tp[-1] or not fp[-1]:
        raise ValueError("Both classes are required")
    dt = np.diff(np.r_[0, tp])
    auc = np.sum(dt * (fp[-1] - fp + 0.5 * np.diff(np.r_[0, fp]))) / (tp[-1] * fp[-1])
    ap = np.sum(dt * tp / (ends + 1)) / tp[-1]
    return auc, ap


def analyze(records, pools, err):
    tables = {
        k: []
        for k in (
            "T4",
            "T5",
            "T6",
            "T7",
            "T8",
            "S1",
            "S2",
            "S3",
            "S4",
            "S5",
            "S6",
            "S7",
            "directions",
            "deciles",
            "costs",
        )
    }
    sensitivity = {j: [] for j in range(6, 11)}
    for task in MAIN + EXTRA:
        scores, query = pools[task]
        errors = err[task]
        for b in BUDGETS if task in MAIN else (300,):

            def get(section, name, seed=0):
                return records[section, task, b, seed, name]

            def count(section, name, seed=0):
                return int(errors[get(section, name, seed)[0]].sum())

            def gap_summary(section, name):
                s, r = get(section, name)
                u, v = get("posthoc" if task in MAIN else "extra", "gap")
                return dict(
                    task=task,
                    B=b,
                    k=b - len(set(v) & set(u)),
                    shared_reviews=len(set(r) & set(v)),
                    shared_selections=len(set(s) & set(u)),
                    rank_only=int(errors[np.setdiff1d(s, u)].sum()),
                    gap_only=int(errors[np.setdiff1d(u, s)].sum()),
                    rank_F=int(errors[s].sum()),
                    gap_F=int(errors[u].sum()),
                )

            if task in EXTRA:
                tables["T8"].append(gap_summary("extra", "split"))
                continue
            key = dict(task=task, B=b)
            base = {
                m: count("baselines", m)
                if ("baselines", task, b, 0, m) in records
                else ""
                for m in (
                    "DeepGini",
                    "LC",
                    "SETS",
                    "NNS-DG",
                    "FAST-adapt",
                    "LR",
                    "Uniform-3",
                    "MSR-6B",
                    "RankSplit",
                )
            }
            tables["T4"].append(
                {**key, **{k: v for k, v in base.items() if k not in ("LR", "LC")}}
            )
            tables["S1"].append({**key, **base})
            if task in MAIN[4:]:
                for m, cost in (
                    ("LR", 4 * b),
                    ("Uniform-3", 6 * b),
                    ("MSR-6B", 6 * b),
                    ("RankSplit", 6 * b),
                    ("Full-MSR", (39 if task == MAIN[4] else 23) * len(errors)),
                ):
                    val = base[m] if m in base else count("full", m)
                    tables["costs"].append(
                        dict(**key, method=m, extra_queries=cost, F=val)
                    )
            if task in MAIN[4:] and b == 300:
                for left, right in [
                    ("RankSplit", "Uniform-3"),
                    ("RankSplit", "MSR-6B"),
                    ("updated", "fixed"),
                ]:
                    a = [
                        count("stability", left, j) - count("stability", right, j)
                        for j in SUBSETS
                    ]
                    tables["T5"].append(
                        dict(
                            **key,
                            left=left,
                            right=right,
                            mean=np.mean(a),
                            sd=np.std(a, ddof=1),
                            WTL=wtl(a),
                            p025=np.percentile(a, 2.5),
                            p975=np.percentile(a, 97.5),
                        )
                    )
            for first in ("LR", "UD", "LU"):
                vals = {
                    m: count("direction", first + "-" + m)
                    for m in ("fixed", "updated", "split")
                }
                tables["directions"].append(dict(**key, first=first, **vals))
            for j in sensitivity:
                vals = [
                    count("sensitivity", f"{j / 4:.2f}-{m}")
                    for m in ("fixed", "updated", "split")
                ]
                sensitivity[j].append(
                    [
                        100 * vals[-1] / b,
                        vals[-1] - base["RankSplit"],
                        vals[1] - vals[0],
                    ]
                )
            section = "random_review"
            s, rev = get(section, "Updated")
            f, fixed = get(section, "Fixed")
            gain = errors[s].sum() - np.array(
                [count(section, "Random", j) for j in RANDOM]
            )
            tables["S2"].append(
                dict(
                    **key,
                    fixed=errors[f].sum(),
                    updated=errors[s].sum(),
                    rank=base["RankSplit"],
                    delta=errors[s].sum() - errors[f].sum(),
                    over_random=gain.mean(),
                    p025=np.percentile(gain, 2.5),
                    p975=np.percentile(gain, 97.5),
                )
            )
            inc, out = np.setdiff1d(s, f), np.setdiff1d(f, s)
            tables["S5"].append(
                dict(
                    **key,
                    changed=len(inc),
                    incoming_errors=errors[inc].sum(),
                    outgoing_errors=errors[out].sum(),
                )
            )
            cross = set(get("baselines", "LR")[0]) ^ set(
                get("posthoc", "exhaustive")[0]
            )
            tables["S6"].append(
                dict(
                    **key,
                    crossings=len(cross),
                    fixed_covered=len(cross & set(fixed)),
                    updated_covered=len(cross & set(rev)),
                    F6=base["RankSplit"],
                    F8=count("posthoc", "exhaustive"),
                )
            )
            tables["S7"].append(gap_summary("baselines", "RankSplit"))
            g = scores["deepgini"]
            c = ordered(np.arange(len(g)), -g)[: 2 * b]
            for kind, ids in [("shortlist", c), ("review", rev)]:
                v = query(ids, "UDLR")
                risk = {"Two": 1 - v[:, 2:].mean(1), "Four": 1 - v.mean(1)}
                if kind == "shortlist":
                    risk = {
                        "DeepGini": g[ids],
                        "LC": 1 - scores["max_prob"][ids],
                        **risk,
                    }
                for name, q in risk.items():
                    auc, ap = discrimination(q, errors[ids])
                    record = dict(**key, pool=kind, score=name, AUROC=auc, AP=ap)
                    x = ordered(ids, q)
                    if kind == "shortlist":
                        record.update(
                            bottom20=100 * errors[x[: len(x) // 5]].mean(),
                            top20=100 * errors[x[-len(x) // 5 :]].mean(),
                        )
                        for dec, group in enumerate(np.split(x, 10), 1):
                            tables["deciles"].append(
                                dict(
                                    **key,
                                    score=name,
                                    decile=dec,
                                    error_pct=100 * errors[group].mean(),
                                )
                            )
                        tables["S3"].append(record)
                    else:
                        support = v.mean(1) if name == "Four" else v[:, 2:].mean(1)
                        record["F"] = errors[ordered(ids, support)[: b // 2]].sum()
                        tables["S4"].append(record)
    for j, vals in sensitivity.items():
        a = np.asarray(vals)
        tables["T7"].append(
            dict(
                n_B=j / 4,
                r_B=3 - j / 4,
                development=a[:12, 0].mean(),
                evaluation=a[12:, 0].mean(),
                all_tasks=a[:, 0].mean(),
                vs_default=wtl(a[:, 1]),
                updated_vs_fixed=wtl(a[:, 2]),
            )
        )
    for src in ("S3", "S4"):
        for m in dict.fromkeys(r["score"] for r in tables[src]):
            data = [r for r in tables[src] if r["score"] == m]
            agg = {
                k: np.mean([r[k] for r in data]) if k in data[0] else ""
                for k in ("AUROC", "AP", "bottom20", "top20")
            }
            tables["T6"].append(dict(pool=data[0]["pool"], score=m, **agg))
    return tables


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "generated")
    parser.add_argument("--ids", action="store_true", help="Export all ordered IDs")
    args = parser.parse_args()
    check_inputs()
    pools = {t: load(t) for t in MAIN + EXTRA}
    records = {}
    for task, pool in pools.items():
        records.update(select(task, *pool))
    verify(records)
    err = {}
    for t in pools:
        a = np.loadtxt(
            DATA / "evaluation" / (t + ".csv"), delimiter=",", skiprows=1, dtype=int
        )
        if (
            not np.array_equal(a[:, 0], np.arange(len(pools[t][0]["deepgini"])))
            or a.shape[1] != 4
            or not np.array_equal(a[:, 1], a[:, 2] != a[:, 3])
        ):
            raise ValueError(t)
        err[t] = (a[:, 2] != a[:, 3]).astype(int)
    tables = analyze(records, pools, err)
    tables["summary"] = check_paper(tables)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        write(args.out / (name + ".csv"), data)
    if args.ids:
        with (args.out / "ids.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("section task B seed method stage position id".split())
            for k, pair in records.items():
                for stage, seq in zip(("selected", "reviewed"), pair):
                    if seq is not None:
                        w.writerows((*k, stage, i, s) for i, s in enumerate(seq, 1))
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    run()
