import itertools
import unittest

from layer_budget import allocate


class LayerBudgetTest(unittest.TestCase):
    def test_exact_optimum(self):
        scores={3:{1:.1,2:.3,4:.9},7:{1:.4,2:.5,4:.6},11:{1:.3,2:.4,4:.5}}
        selected,value=allocate(scores,(1,2,4),6)
        brute=max(sum(scores[k][b] for k,b in zip(sorted(scores),choice))/len(scores)
                  for choice in itertools.product((1,2,4),repeat=3) if sum(choice)==6)
        self.assertAlmostEqual(value,brute)
        self.assertEqual(sum(selected.values()),6)

    def test_impossible_budget(self):
        with self.assertRaises(ValueError):
            allocate({3:{1024:.5,2048:.6}},(1024,2048),3072)


if __name__=='__main__':unittest.main()
