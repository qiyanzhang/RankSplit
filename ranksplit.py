"""Budgeted query allocation. All inputs are predictions or sample IDs."""

from dataclasses import dataclass
import numpy as np


def ordered(ids, scores):
    """Ascending score, then ascending original ID."""
    return ids[np.lexsort((ids, scores))]


def screen(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all():
        raise ValueError("Expected a finite matrix with one row per image")
    return 1.0 - np.square(p).sum(axis=1)


@dataclass
class Batch:
    selected: np.ndarray
    reviewed: np.ndarray
    accepted: int
    queries: int


def allocate(candidates, budget, query, mode="split", first="LR", seed=None):
    """Run two stages on a DeepGini-ordered shortlist.

    query(ids, directions) returns one support per (original ID, direction).
    Each support is for the class predicted on the unmodified image.
    """
    c = np.asarray(candidates, dtype=int)
    b, n = budget, len(c)
    r = 3 * b - n
    if b <= 0 or b % 2 or not 0 < r <= n or len(np.unique(c)) != n:
        raise ValueError("Invalid budget, shortlist length or duplicate IDs")
    if mode not in ("split", "gap", "fixed", "updated", "random"):
        raise ValueError(mode)
    if mode in ("gap", "random") and n != 2 * b:
        raise ValueError("Gap and random comparisons require 2B candidates")
    if first not in ("LR", "UD", "LU"):
        raise ValueError(first)
    second = "".join(d for d in "UDLR" if d not in first)

    def ask(ids, directions):
        a = np.asarray(query(ids, directions), dtype=float)
        if a.shape != (len(ids), 2) or not np.isfinite(a).all():
            raise ValueError(f"Missing or invalid scores for {directions}")
        return a

    pair = ask(c, first)
    means = pair.mean(axis=1)
    order = np.lexsort((c, means))
    a = min(max(0, b - r // 2), n - r)
    review = order[a : a + r]
    keep = order[:a]
    if mode == "fixed":
        review = np.arange(a, a + r)
    elif mode == "random":
        if seed is None:
            raise ValueError("A seed is required for random review")
        rng = np.random.Generator(np.random.PCG64(seed))
        picks = rng.choice(np.sort(c), b, replace=False)
        review = np.argsort(c)[np.searchsorted(np.sort(c), picks)]
    elif mode == "gap":
        m = means[order]
        gaps = np.r_[m[b] - m[:b], m[b:] - m[b - 1]]
        resolved = np.zeros(n, bool)
        resolved[np.lexsort((c[order], -gaps))[:b]] = True
        review = order[~resolved]
        keep = order[:b][resolved[:b]]

    extra = ask(c[review], second)
    # Use the archived summation order to avoid changing floating point ties.
    four = np.column_stack((pair[review], extra))
    four = np.ascontiguousarray(four[:, [(first + second).index(d) for d in "UDLR"]])
    means[review] = four.mean(axis=1)
    if mode in ("split", "gap"):
        winners = ordered(c[review], means[review])[: b - len(keep)]
        selected = np.r_[c[keep], winners]
    else:
        selected = ordered(c, means)[:b]
        keep = []
    calls = pair.size + extra.size
    if len(np.unique(selected)) != b or calls != 6 * b:
        raise RuntimeError("Selection violated its budget")
    return Batch(selected, c[review], len(keep), calls)


def ranksplit(probabilities, budget, query):
    """Algorithm 1 with IDs equal to the original probability matrix row numbers."""
    g = screen(probabilities)
    if budget <= 0 or budget % 2 or 2 * budget > len(g):
        raise ValueError("B must be positive and even, with 2B <= N")
    return allocate(ordered(np.arange(len(g)), -g)[: 2 * budget], budget, query)


def image_query(images, original_classes, predict):
    """Create a query callback for NHWC images at model resolution.

    predict must apply the task's normalization and return class probabilities.
    """

    def query(ids, directions):
        x = images[ids]
        h, w = x.shape[1:3]
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        offsets = {"U": (2, 1), "D": (0, 1), "L": (1, 2), "R": (1, 0)}
        out = []
        for direction in directions:
            y, z = offsets[direction]
            p = predict(padded[:, y : y + h, z : z + w])
            out.append(p[np.arange(len(ids)), original_classes[ids]])
        return np.column_stack(out)

    return query
