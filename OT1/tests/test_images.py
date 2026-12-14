import unittest

import numpy as np

from ot1 import images, load_data, midpoint


class ImageTests(unittest.TestCase):
    def test_grids(self):
        for r, shape in [(16, (137, 154)), (32, (412, 456))]:
            frames = images(r)
            self.assertEqual(frames.shape, (3, r, r))
            self.assertTrue(np.all(np.isfinite(frames)) and np.all(frames >= 0))
            np.testing.assert_allclose(frames.sum(axis=(1, 2)), 1., atol=1e-14)
            a, b, x, y, c = load_data(r)
            self.assertEqual((len(a), len(b)), shape)
            np.testing.assert_array_equal(c, frames[1])
            for w, centers, image in [(a, x, frames[0]), (b, y, frames[2])]:
                self.assertTrue(np.all(w > 0))
                np.testing.assert_allclose(w.sum(), 1.)
                np.testing.assert_array_equal(centers * r - 0.5, np.argwhere(image > 0)[:, ::-1])
                np.testing.assert_array_equal(w, image[image > 0])

    def test_consistent_resolution(self):
        blocks = images(32).reshape(3, 16, 2, 16, 2)
        np.testing.assert_allclose(blocks.sum(axis=(2, 4)), images(16), atol=1e-15)

    def test_midpoint_between_four_cells(self):
        x, y = np.array([[0.125, 0.125]]), np.array([[0.875, 0.375]])
        expected = np.zeros((4, 4))
        expected[:2, 1:3] = 0.25
        np.testing.assert_array_equal(midpoint(np.ones((1, 1)), x, y, 4), expected)

    def test_midpoints_at_boundary_and_shared_cell(self):
        x = np.array([[0.25, 0.75], [0.75, 0.75]])
        P = np.array([[0., 0.2], [0.4, 0.4]])
        result = midpoint(P, x, x, 2)
        np.testing.assert_allclose(result, [[0., 0.], [0.3, 0.7]])
        self.assertAlmostEqual(result.sum(), P.sum())
