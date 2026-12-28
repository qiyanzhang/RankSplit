"""Recompute comparison scores from model outputs. No evaluation labels are used."""

import numpy as np


def nearest(features, k=10, block=128):
    x = features.astype(np.float64)
    norms = np.linalg.norm(x, axis=1)
    zeros = int(np.count_nonzero(norms == 0))
    x /= np.where(norms == 0, 1, norms)[:, None]
    n = len(x)
    ids = np.arange(n)
    out = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, block):
        end = min(start + block, n)
        sim = x[start:end] @ x.T
        sim[np.arange(end - start), ids[start:end]] = -np.inf
        # Partition to locate the kth score, then handle all ties at the cutoff.
        thresholds = np.partition(sim, n - k, axis=1)[:, n - k]
        for j, (row, cut) in enumerate(zip(sim, thresholds), start):
            ahead = np.flatnonzero(row > cut)
            tied = np.flatnonzero(row == cut)[: k - len(ahead)]
            best = np.r_[ahead, tied]
            out[j] = best[np.lexsort((best, -row[best]))]
    if (out == ids[:, None]).any():
        raise ValueError("Self-neighbor detected")
    return out, zeros


def smooth_gini(prob, ids):
    out = np.empty(len(prob))
    for a in range(0, len(prob), 128):
        b = min(a + 128, len(prob))
        p = 0.5 * prob[a:b].astype(np.float64) + 0.5 * prob[ids[a:b]].mean(
            axis=1, dtype=np.float64
        )
        out[a:b] = 1 - np.square(p).sum(axis=1)
    return out


def vgg(images, path):
    import h5py
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import hashlib

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    if sha(path) != "bfe5187d0a272bed55ba430631598124cff8e880b98d38c9e56c8d66032abdc1":
        raise ValueError("Unexpected VGG16 weights")
    torch.set_num_threads(10)
    layers = []
    with h5py.File(path) as h:
        for n in h:
            if "conv" in n:
                w, b = list(h[n].values())
                layers.append(
                    (
                        n,
                        torch.from_numpy(w[:].transpose(3, 2, 0, 1).copy()).contiguous(
                            memory_format=torch.channels_last
                        ),
                        torch.from_numpy(b[:]),
                    )
                )
    assert layers[-1][0] == "block5_conv3" and len(layers) == 13
    values = []
    with torch.inference_mode():
        for i in range(0, len(images), 128):
            x = np.stack(
                [
                    np.asarray(
                        Image.fromarray(a).resize((48, 48), Image.Resampling.BICUBIC)
                    )
                    for a in images[i : i + 128]
                ]
            )
            x = torch.from_numpy(x).float().permute(0, 3, 1, 2) / 255 - 0.5
            for n, w, b in layers:
                if n.endswith("_conv1") and not n.startswith("block1"):
                    x = F.max_pool2d(x, 2)
                x = F.conv2d(x, w, b, padding=1).relu()
            values.append(x.permute(0, 2, 3, 1).numpy().reshape(len(x), 4608))
    return np.concatenate(values)


def softmax(logits, axis=-1):
    p = np.exp(logits - logits.max(axis=axis, keepdims=True))
    return p / p.sum(axis=axis, keepdims=True)


def fast(features, p, calibration):
    """Fit class masks on confident, correct training examples (Round 17)."""
    a, q, y, W, b = (calibration[k] for k in ("feat", "prob", "y", "W", "b"))
    a, W, b = (np.asarray(x, dtype=float) for x in (a, W, b))
    good = (q.argmax(1) == y) & (q.max(1) >= 0.9)
    if np.max(np.abs(softmax(features @ W + b) - p)) > 1e-4:
        raise ValueError("Test features and classifier head are misaligned")
    masks = np.zeros((p.shape[1], len(W)), dtype=bool)
    for c in range(len(masks)):
        examples = a[good & (y == c)]
        if not len(examples):
            raise ValueError("Missing calibration examples for class %d" % c)
        delta = np.zeros(len(W))
        for i in range(0, len(examples), 128):
            x = examples[i : i + 128]
            logits = x @ W + b
            without = softmax(logits[:, None, :] - x[:, :, None] * W[None, :, :])[
                :, :, c
            ]
            delta += (softmax(logits)[:, c, None] - without).sum(0)
        masks[
            c, np.argsort(-delta / len(examples), kind="stable")[: int(0.95 * len(W))]
        ] = True
    masked = softmax((features * masks[p.argmax(1)]) @ W + b)
    return (masked**2).sum(axis=1), masks


def sets_search(p, features, budget):
    """SETS maxp/GD with reduction factor 3, following GIST-NJU/SETS."""
    uncertainty = 1 - p.max(axis=1)
    candidates = np.argsort(-uncertainty, kind="stable")[: 3 * budget]
    chosen = []
    previous = 0.0
    for i in range(budget):
        group = candidates[i::budget]
        volumes = []
        for idx in group:
            matrix = features[chosen + [idx]]
            volumes.append(np.linalg.slogdet(matrix @ matrix.T)[1])
        gain = np.asarray(volumes) - previous
        span = gain.max() - gain.min()
        if not np.isfinite(span):
            raise ValueError("Singular SETS feature Gram matrix")
        objective = uncertainty[group] * ((gain - gain.min()) / (span + 0.5))
        winner = objective.argmax()
        chosen.append(group[winner])
        previous = volumes[winner]
    return np.asarray(chosen)


def full_msr(images, p, predict, chains, batch):
    from .transforms import apply_views

    classes = p.argmax(1)
    total = p.max(1).astype(float)
    for chain in chains:
        for i in range(0, len(images), batch):
            chunk = images[i : i + batch].astype(np.float32) / 255.0
            scores = predict(apply_views(chunk, chain))
            total[i : i + len(chunk)] += scores[
                np.arange(len(chunk)), classes[i : i + len(chunk)]
            ]
    return total / (1 + len(chains))
