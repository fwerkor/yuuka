import unittest

from probe import evaluate, make_tree, select, synthetic


class SparseProbeTest(unittest.TestCase):
    def test_full_budget_matches_dense(self):
        data = synthetic(129, 8, 'diffuse')
        result = evaluate(*data, page=16, pages=20, visits=100, recent=1)
        self.assertEqual(result['selected'], 129)
        self.assertAlmostEqual(result['retained_softmax_mass'], 1.)
        self.assertAlmostEqual(result['output_l2_error'], 0.)

    def test_budget_and_recent(self):
        q, keys, _ = synthetic(1025, 8, 'needle')
        positions, visits = select(make_tree(keys, 16), q, 4, 32, 7)
        self.assertLessEqual(visits, 32)
        self.assertLessEqual(len(positions), 4 * 16 + 7)
        self.assertTrue(set(range(1018, 1025)).issubset(positions))
        self.assertEqual(positions, sorted(set(positions)))

    def test_distant_needle(self):
        result = evaluate(*synthetic(2048, 64, 'needle'), pages=8, visits=256)
        self.assertGreater(result['retained_softmax_mass'], .99)
        self.assertLess(result['selected'], 512)

    def test_flat_full_budget_matches_dense(self):
        result = evaluate(*synthetic(129, 8, "diffuse"), page=16, pages=20, recent=1, selector="flat")
        self.assertEqual(result["selected"], 129)
        self.assertAlmostEqual(result["output_l2_error"], 0.)

    def test_diffuse_not_equivalent(self):
        result = evaluate(*synthetic(2048, 32, 'diffuse'), pages=2, visits=64)
        self.assertLess(result['retained_softmax_mass'], .9)
        self.assertGreater(result['output_l2_error'], 0.)


if __name__ == '__main__':
    unittest.main()
