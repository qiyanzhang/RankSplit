import unittest
import numpy as np
from ranksplit import screen, ranksplit, allocate, image_query
from replay import discrimination


class SelectionTests(unittest.TestCase):
    def test_exact_query_scope(self):
        p = np.full((10, 2), 0.5)
        calls = []

        def query(ids, directions):
            calls.append((list(ids), directions))
            return np.full((len(ids), 2), 0.5)

        b = ranksplit(p, 4, query)
        self.assertEqual(calls, [(list(range(8)), "LR"), ([2, 3, 4, 5], "UD")])
        self.assertEqual(b.selected.tolist(), [0, 1, 2, 3])
        self.assertEqual(b.queries, 24)
        self.assertEqual(b.accepted, 2)

    def test_rank_update(self):
        v = np.array(
            [
                [0.1, 0.1, 0.2, 0.2],
                [0.9, 0.9, 0.3, 0.3],
                [0.1, 0.1, 0.8, 0.8],
                [0.8, 0.8, 0.1, 0.1],
            ]
        )

        def query(ids, dr):
            return v[np.ix_(ids, ["UDLR".index(d) for d in dr])]

        result = allocate(np.arange(4), 2, query)
        self.assertEqual(result.reviewed.tolist(), [0, 1])
        self.assertEqual(result.selected.tolist(), [3, 0])
        self.assertEqual(
            allocate(np.arange(4), 2, query, "fixed").reviewed.tolist(), [1, 2]
        )

    def test_masks_and_budget(self):
        for b in [0, 1, 6]:
            with self.assertRaises(ValueError):
                ranksplit(np.ones((8, 1)), b, None)
        with self.assertRaises(ValueError):
            allocate(np.arange(4), 2, lambda x, d: np.full((len(x), 2), np.nan))
        with self.assertRaises(ValueError):
            allocate([0, 0, 1, 3], 2, None)
        np.testing.assert_allclose(screen([[0.25, 0.75]]), [0.375])

    def test_transform_and_class(self):
        images = np.arange(9).reshape(1, 3, 3, 1) / 10

        def predict(x):
            p = x[:, 1, 1, 0]
            return np.column_stack((1 - p, p))

        q = image_query(images, np.array([1]), predict)
        np.testing.assert_allclose(q(np.array([0]), "UDLR"), [[0.7, 0.1, 0.5, 0.3]])

    def test_tied_scores(self):
        self.assertEqual(
            discrimination(np.ones(4), np.array([1, 0, 0, 0])), (0.5, 0.25)
        )


if __name__ == "__main__":
    unittest.main()
