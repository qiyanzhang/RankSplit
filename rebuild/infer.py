"""Optional CPU inference. Use a separate interpreter for legacy Keras models."""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / "docs/sources.json").read_text())
TASKS = (
    "cifar10_ResNet20",
    "cifar10_12conv",
    "SVHN_LeNet5",
    "Fashion_mnist_LeNet4",
    "CIFAR100_ResNet32",
    "ImageNetV2_ResNet50",
    "Food-101",
    "DTD",
    "FGVC-Aircraft",
)


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError("File content differs from the experiment: " + str(path))
    return path


def mapping(name):
    with (ROOT / "data/mapping" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cifar(path):
    # Use only the trusted, official Python batches described in the guide.
    with path.open("rb") as f:
        a = pickle.load(f, encoding="bytes")
    return a[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.asarray(
        a.get(b"fine_labels", a.get(b"labels"))
    )


def small(task, folder, train):
    if task.startswith("cifar10_"):
        paths = ["data_batch_%d" % i for i in range(1, 6)] if train else ["test_batch"]
        return tuple(
            np.concatenate(z) for z in zip(*(cifar(folder / k) for k in paths))
        )
    if task == TASKS[4]:
        return cifar(folder / ("train" if train else "test"))
    if task == TASKS[2]:
        from scipy.io import loadmat

        a = loadmat(str(folder / ("train_32x32.mat" if train else "test_32x32.mat")))
        return np.moveaxis(a["X"], -1, 0), a["y"].ravel().astype(int) - 1
    prefix = "train" if train else "t10k"

    def read(suffix, offset):
        with gzip.open(str(folder / (prefix + "-" + suffix + "-ubyte.gz")), "rb") as f:
            return np.frombuffer(f.read()[offset:], dtype=np.uint8)

    return read("images-idx3", 16).reshape(-1, 28, 28, 1), read("labels-idx1", 8)


def keras_model(path):
    from .legacy import load_frozen
    from keras.layers import Dense
    from keras.models import Model
    from keras import backend as K

    K.set_learning_phase(0)
    net = load_frozen(str(path))
    net.trainable = False
    fc = [layer for layer in net.layers if isinstance(layer, Dense)][-1]
    model = Model(net.inputs, [fc.input, net.output])

    def compute(unit):
        f, p = model.predict(unit - np.float32(0.5), batch_size=128, verbose=0)
        return p, f

    return compute, fc.get_weights(), None


def torch_model(task, path, arch):
    import torch

    transform = None
    head = None
    pre = None
    if task in TASKS[4:6]:
        if task == TASKS[4]:
            if not arch:
                raise ValueError("Supply --architecture cifar_resnet.py")
            verify(arch, SOURCES[task]["architecture_sha256"])
            spec = importlib.util.spec_from_file_location("cifar_resnet", arch)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            net = module.cifar100_resnet32(pretrained=False)
            mean, std = (0.507, 0.4865, 0.4409), (0.2673, 0.2564, 0.2761)
        else:
            from torchvision.models import resnet50, ResNet50_Weights
            from torchvision.transforms import functional as F

            net = resnet50(weights=None)
            spec = ResNet50_Weights.IMAGENET1K_V2.transforms()
            mean, std = spec.mean, spec.std

            def pre(im):
                return np.array(
                    F.center_crop(
                        F.resize(
                            im.convert("RGB"),
                            spec.resize_size,
                            spec.interpolation,
                            antialias=spec.antialias,
                        ),
                        spec.crop_size,
                    )
                )

        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.to(memory_format=torch.channels_last)
        head = (net.fc.weight.detach().numpy().T, net.fc.bias.detach().numpy())
        captured = []
        net.fc.register_forward_pre_hook(
            lambda m, x: captured.append(x[0].detach().numpy().copy())
        )
    elif task == TASKS[6]:
        from transformers import ViTConfig, ViTForImageClassification
        from PIL import Image

        cfg = verify(
            path.parent / "config.json",
            "cd32772fee89687d2408c6c98e2b3b61508e2272df4e22c723e7c9ec97380c51",
        )
        net = ViTForImageClassification(ViTConfig.from_json_file(str(cfg)))
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

        def pre(im):
            return np.array(
                im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            )
    else:
        import clip

        net, transform = clip.load(str(path), device="cpu", jit=False)
        net.eval()

        def pre(im):
            for step in transform.transforms[:-1]:
                im = step(im)
            return im.permute(1, 2, 0).numpy()

        with torch.inference_mode():
            text = net.encode_text(
                clip.tokenize([r["prompt"] for r in mapping(task + "_prompts")])
            )
            text = text / text.norm(dim=1, keepdim=True)
    net.eval().requires_grad_(False)

    @torch.inference_mode()
    def compute(unit):
        x = torch.from_numpy(np.ascontiguousarray(unit)).permute(0, 3, 1, 2)
        if transform is not None:
            f = net.encode_image(transform.transforms[-1](x))
            logits = (
                net.logit_scale.exp() * (f / f.norm(dim=1, keepdim=True))
            ) @ text.T
            return logits.softmax(1).numpy(), None
        if task == TASKS[6]:
            return net(((x - 0.5) / 0.5).contiguous()).logits.softmax(1).numpy(), None
        x = (x - torch.tensor(mean)[None, :, None, None]) / torch.tensor(std)[
            None, :, None, None
        ]
        prob = net(x.contiguous(memory_format=torch.channels_last)).softmax(1).numpy()
        return prob, captured.pop()

    return compute, head, pre


def batches(images, compute, batch):
    probs, features = [], []
    for i in range(0, len(images), batch):
        x = images[i : i + batch]
        p, f = compute(x.astype(np.float32) / 255 if x.dtype == np.uint8 else x)
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise ValueError("Invalid model probabilities")
        probs.append(p)
        if f is not None:
            features.append(f)
    return np.concatenate(probs), np.concatenate(features) if features else None


def views(images, compute, p, batch, count):
    # Collect the union needed for diagnostics. Online RankSplit only queries 6B.
    gini = 1 - np.square(p.astype(float)).sum(1)
    ids = np.lexsort((np.arange(len(p)), -gini))[:count]
    support = np.full((len(p), 4), np.nan)
    for i in range(0, len(ids), batch):
        idx = ids[i : i + batch]
        x = images[idx]
        if x.dtype == np.uint8:
            x = x.astype(np.float32) / 255
        h, w = x.shape[1:3]
        pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        for j, (y, z) in enumerate(((2, 1), (0, 1), (1, 2), (1, 0))):
            probs, _ = compute(pad[:, y : y + h, z : z + w])
            support[idx, j] = probs[np.arange(len(idx)), p[idx].argmax(1)]
    if not np.isfinite(support[ids]).all():
        raise ValueError("Non-finite support")
    return support


def mapped_images(task, folder, pre, out):
    from PIL import Image

    keys = mapping(task)
    for i, r in enumerate(keys):
        key = r["source_key"] + (".jpg" if task == TASKS[6] else "")
        if int(r["id"]) != i or Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError(key)
        with Image.open(folder / key) as im:
            image = pre(im)
        if i == 0:
            result = np.lib.format.open_memmap(
                str(out / "pixels.npy"),
                mode="w+",
                dtype=image.dtype,
                shape=(len(keys),) + image.shape,
            )
        result[i] = image
    result.flush()
    return result


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=TASKS)
    for key in ["images", "weights", "out", "architecture", "original"]:
        ap.add_argument(
            "--" + key, type=Path, required=key in ("images", "weights", "out")
        )
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--full-msr", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    task = a.task
    meta = SOURCES[task]
    legacy = task in TASKS[:4]
    if (
        a.batch < 1
        or (a.calibrate and task not in TASKS[:5])
        or (a.full_msr and task not in TASKS[4:6])
        or (a.original and not legacy)
    ):
        ap.error("Invalid option for the specified task")
    verify(
        a.weights,
        meta.get("weights_sha256")
        or meta.get("observed_weight_sha256")
        or meta["weight_sha256"],
    )
    if legacy:
        file = (
            "test_batch"
            if task.startswith("cifar")
            else ("test_32x32.mat" if task == TASKS[2] else "t10k-images-idx3-ubyte.gz")
        )
        verify(a.images / file, meta["test_sha256"])
    compute, head, pre = (
        keras_model(a.weights)
        if legacy
        else torch_model(task, a.weights, a.architecture)
    )
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "task.txt").write_text(task)
    if pre is None:
        images, _ = small(task, a.images, False)
        if not legacy:
            np.save(str(out / "pixels.npy"), images)
    else:
        images = mapped_images(task, a.images, pre, out)
    p, f = batches(images, compute, a.batch)
    if a.original:
        source = np.load(
            str(verify(a.original, meta["output_probability_sha256"])),
            allow_pickle=False,
        )
        if (
            source.shape != p.shape
            or not np.array_equal(p.argmax(1), source.argmax(1))
            or np.max(abs(source - p)) > 1e-4
        ):
            raise ValueError("Original predictions and local model disagree")
        p = source
    np.save(str(out / "probabilities.npy"), p)
    if f is not None:
        np.save(str(out / "features.npy"), f)
    support = views(images, compute, p, a.batch, 1250 if task in TASKS[:6] else 600)
    np.save(str(out / "views.npy"), support)
    if a.calibrate:
        x, y = small(task, a.images, True)
        q, train = batches(x, compute, a.batch)
        np.savez(
            str(out / "calibration.npz"), feat=train, prob=q, y=y, W=head[0], b=head[1]
        )
    if a.full_msr:
        from .baselines import full_msr
        from .transforms import CIFAR_VIEWS, IMAGENET_VIEWS

        scores = full_msr(
            images,
            p,
            lambda x: compute(x)[0],
            CIFAR_VIEWS if task == TASKS[4] else IMAGENET_VIEWS,
            a.batch,
        )
        np.save(str(out / "full_msr.npy"), scores)
    print("Saved predictions for", len(p), "images in", out)


if __name__ == "__main__":
    run()
