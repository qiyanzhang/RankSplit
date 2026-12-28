"""The pinned author transform schedules and their RGB [0,1] operators."""

import numpy as np
from PIL import Image
from scipy.ndimage import rotate

CIFAR_VIEWS = (
    ("shift-1_0",),
    ("shift-1_-1",),
    ("shift0_1",),
    ("shift0_-1",),
    ("shift0_-2",),
    ("horFlip", "shift2_0"),
    ("horFlip", "shift1_0"),
    ("horFlip", "shift2_1"),
    ("horFlip",),
    ("horFlip", "shift2_2"),
    ("horFlip", "shift0_2"),
    ("shift-1_-2",),
    ("shift0_-3",),
    ("horFlip", "shift0_-2"),
    ("shift1_2",),
    ("horFlip", "shift1_-3"),
    ("shift2_1",),
    ("horFlip", "shift4_0"),
    ("horFlip", "shift0_-3"),
    ("horFlip", "shift2_-3"),
    ("shift1_3",),
    ("horFlip", "shift-3_0"),
    ("horFlip", "shift6_0"),
    ("horFlip", "shift0_-5"),
    ("horFlip", "shift4_4"),
    ("horFlip", "shift0_5"),
    ("horFlip", "shift-5_-3"),
    ("shift0_5",),
    ("horFlip", "shift7_0"),
    ("horFlip", "shift5_-5"),
    ("rotate3",),
    ("shift10_10",),
    ("horFlip", "shift5_-11"),
    ("shift9_11",),
    ("shift-11_-9",),
    ("horFlip", "shift11_-11"),
    ("horFlip", "shift12_12"),
    ("shift14_14",),
    ("horFlip", "shift14_14"),
)
IMAGENET_VIEWS = (
    ("gamma9",),
    ("gamma8",),
    ("shift0_1",),
    ("shift0_2",),
    ("rotate1",),
    ("rotate4",),
    ("horFlip", "shift0_1"),
    ("shift-3_0",),
    ("gamma6",),
    ("horFlip", "shift1_0"),
    ("zoomin92",),
    ("zoomin95", "gamma8"),
    ("horFlip", "shift-1_2"),
    ("horFlip", "shift0_5"),
    ("horFlip", "shift2_0"),
    ("rotate5",),
    ("horFlip", "shift-5_1"),
    ("horFlip", "shift0_10"),
    ("horFlip", "shift0_-10"),
    ("shift0_-10",),
    ("horFlip", "zoomin90"),
    ("rotate7",),
    ("horFlip", "rotate-10"),
)


def legacy_resize(image, size):
    """scipy.misc.imresize's uint8 RGB conversion followed by Pillow bicubic."""
    low, high = image.min(), image.max()
    scale = 255 / (high - low if high != low else 1)
    byte_pixels = ((image - low) * scale).clip(0, 255)
    byte_pixels = (byte_pixels + 0.5).astype(np.uint8)
    return np.asarray(
        Image.fromarray(byte_pixels).resize(size, Image.Resampling.BICUBIC)
    )


def apply_views(images, chain):
    import cv2

    cv2.setNumThreads(1)
    x = images.astype(np.float32, copy=True)
    h, w = x.shape[1:3]
    for op in chain:
        if op == "horFlip":
            x = x[:, :, ::-1, :]
        elif op.startswith("shift"):
            dx, dy = map(int, op[5:].split("_"))
            # This is OpenCV's integer affine with a constant zero border.
            src_y = slice(max(0, -dy), min(h, h - dy))
            src_x = slice(max(0, -dx), min(w, w - dx))
            dst_y = slice(max(0, dy), min(h, h + dy))
            dst_x = slice(max(0, dx), min(w, w + dx))
            y = np.zeros_like(x)
            y[:, dst_y, dst_x] = x[:, src_y, src_x]
            x = y
        elif op.startswith("gamma"):
            # The author's float64 exponent promotes the intermediate before final casting.
            x = np.clip(x, 0, 1).astype(np.float64) ** (0.1 * int(op[5:]))
        elif op.startswith("zoomin"):
            scale = 100 / int(op[6:])
            affine = np.array(
                [
                    [scale, 0, (1 - scale) * (w // 2)],
                    [0, scale, (1 - scale) * (h // 2)],
                ],
                dtype=np.float32,
            )
            x = np.stack(
                [
                    cv2.warpAffine(
                        a,
                        affine,
                        (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT,
                    )
                    for a in x
                ]
            ).astype(np.float32)
        elif op.startswith("rotate"):
            angle = int(op[6:])
            x = rotate(x, angle=angle, axes=(1, 2), reshape=True)
            theta = np.deg2rad(angle % 90)
            rows, cols = x.shape[1:3]
            remove = 2 * rows * h * np.sin(theta) / (rows + cols * np.tan(theta))
            length = int(np.ceil(h / (rows - remove) * rows / 2) * 2)
            x = np.stack([legacy_resize(a, (length, length)) for a in x]) / 255
            off_y, off_x = (length - h) // 2, (length - w) // 2
            x = x[:, off_y : off_y + h, off_x : off_x + w]
        else:
            raise ValueError(op)
    result = x.astype(np.float32, copy=False)
    if result.shape != images.shape or not np.isfinite(result).all():
        raise ValueError("Invalid full-MSR transformed batch")
    return result


def fixed_support(prob, classes):
    return prob[np.arange(len(prob)), classes]


def msr(original, transformed):
    """Original-support counted once; transformed columns already use the fixed class."""
    return (original.astype(np.float64) + transformed.sum(axis=1, dtype=np.float64)) / (
        transformed.shape[1] + 1
    )
