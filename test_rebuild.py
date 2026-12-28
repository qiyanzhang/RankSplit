"""Small deterministic tests for the optional reconstruction tools."""

import unittest
import numpy as np
from ranksplit import image_query
from rebuild import infer
from rebuild.baselines import nearest, smooth_gini, fast, sets_search, softmax


class RebuildTests(unittest.TestCase):
    def test_support(self):
        images = np.arange(48, dtype=np.uint8).reshape(4, 3, 4, 1)

        def predict(x):
            s = x[:, 0, 0, 0]
            return np.stack((s, 1 - s), axis=1)

        def compute(x):
            return predict(x), None

        p, _ = infer.batches(images, compute, 3)
        q = image_query(images.astype(np.float32) / 255, p.argmax(1), predict)
        np.testing.assert_allclose(
            infer.views(images, compute, p, 3, 4), q(np.arange(4), "UDLR")
        )

    def test_neighbors(self):
        x = np.array([[1, 0], [1, 0], [1, 0], [0, 0]])
        ids, zeros = nearest(x, 2, 2)
        self.assertEqual(zeros, 1)
        np.testing.assert_array_equal(ids, [[1, 2], [0, 2], [0, 1], [0, 1]])
        np.testing.assert_allclose(smooth_gini(np.eye(4), ids), 0.625)

    def test_calibration(self):
        x = np.array([[4.0, 0.0], [0.0, 4.0]])
        w = np.eye(2)
        p = softmax(x)
        score, mask = fast(
            x, p, dict(feat=x, prob=p, y=np.arange(2), W=w, b=np.zeros(2))
        )
        np.testing.assert_array_equal(mask, np.eye(2, dtype=bool))
        np.testing.assert_allclose(score, (p**2).sum(1))

    def test_sets(self):
        p = np.tile([0.6, 0.4], (6, 1))
        chosen = sets_search(p, np.diag(np.arange(1, 7, dtype=float)), 2)
        np.testing.assert_array_equal(chosen, [4, 5])
