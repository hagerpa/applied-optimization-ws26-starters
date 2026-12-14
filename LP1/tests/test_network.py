import unittest

import numpy as np

from lp1 import grid


class NetworkTests(unittest.TestCase):
    def test_directed_edges_and_draw_order(self):
        net = grid(4, 0, 10, 100, 704)
        arcs = [tuple(edge) for edge in net.edges[net.grid]]
        self.assertEqual(len(arcs), 48)
        self.assertEqual(arcs, sorted(set(arcs)))
        for v, w in arcs:
            self.assertEqual(abs(v // 4 - w // 4) + abs(v % 4 - w % 4), 1)
            self.assertIn((w, v), arcs)

        tail, head = net.edges.T
        unit = np.eye(17)
        np.testing.assert_array_equal(net.B.toarray().T, unit[tail] - unit[head])
        self.assertEqual(net.positions.shape, (17, 2))
        self.assertTrue(np.all((5 <= net.u[net.grid]) & (net.u[net.grid] <= 15)))
        self.assertTrue(np.all((1 <= net.c[net.grid]) & (net.c[net.grid] <= 5)))
        rng = np.random.Generator(np.random.PCG64(704))
        for e in net.grid[:4]:
            self.assertEqual(net.u[e], rng.integers(5, 16))
            self.assertEqual(net.c[e], rng.integers(1, 6))

    def test_nested_closures_and_feasible_flow(self):
        base = grid(4, 0, 7, 85, 704)
        np.testing.assert_array_equal(base.b, [0] * 12 + [-7] * 4 + [28])
        np.testing.assert_array_equal(base.edges[-8:, 0], 16)
        np.testing.assert_array_equal(base.edges[-8:, 1], [0, 1, 2, 3, 12, 13, 14, 15])
        np.testing.assert_array_equal(base.c[-8:], [0] * 4 + [85] * 4)
        np.testing.assert_array_equal(base.u[-8:], 7)
        order = np.random.Generator(np.random.PCG64(1704)).permutation(base.grid)
        for p, count in [(0, 0), (0.05, 2), (0.10, 4)]:
            net = grid(4, p, 7, 85, 704)
            np.testing.assert_array_equal(net.B.toarray(), base.B.toarray())
            np.testing.assert_array_equal(net.b, base.b)
            np.testing.assert_array_equal(net.c, base.c)
            expected = base.u.copy()
            expected[order[:count]] = 0
            np.testing.assert_array_equal(net.u, expected)
            np.testing.assert_array_equal(net.x0[net.direct], 7)
            np.testing.assert_array_equal(net.B @ net.x0, base.b)
            self.assertTrue(np.all((0 <= net.x0) & (net.x0 <= net.u)))
            self.assertEqual(net.c @ net.x0, 28 * 85)
