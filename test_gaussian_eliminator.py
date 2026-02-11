import unittest
import numpy as np
from elim import GaussianEliminator


class TestGaussianEliminator(unittest.TestCase):
    def setUp(self):
        self.matrix = """
        2 1
        4 3
        """

    def test_swap(self):
        ge = GaussianEliminator(self.matrix)
        ge.swap(0, 1)
        expected = np.array([[4.0, 3.0], [2.0, 1.0]])
        np.testing.assert_array_equal(ge.matrix, expected)

    def test_scale(self):
        ge = GaussianEliminator(self.matrix)
        ge.scale(0, 0.5)
        expected = np.array([[1.0, 0.5], [4.0, 3.0]])
        np.testing.assert_array_equal(ge.matrix, expected)

    def test_add(self):
        ge = GaussianEliminator(self.matrix)
        ge.add(-2, 0, 1)
        expected = np.array([[2.0, 1.0], [0.0, 1.0]])
        np.testing.assert_array_equal(ge.matrix, expected)

    def test_undo_redo(self):
        ge = GaussianEliminator(self.matrix)
        ge.swap(0, 1)
        after_swap = ge.matrix.copy()

        ge.undo()
        np.testing.assert_array_equal(ge.matrix, np.array([[2.0, 1.0], [4.0, 3.0]]))

        ge.redo()
        np.testing.assert_array_equal(ge.matrix, after_swap)

    def test_replay(self):
        ge = GaussianEliminator(self.matrix)
        ge.swap(0, 1)
        ge.scale(0, 0.5)

        snapshots = ge.replay()
        self.assertEqual(len(snapshots), 3)

    def test_save_load(self):
        ge = GaussianEliminator(self.matrix)
        ge.swap(0, 1)
        ge.scale(0, 0.5)
        ge.save("testcase")

        ge2 = GaussianEliminator(self.matrix)
        ge2.load("testcase")

        np.testing.assert_array_equal(ge.matrix, ge2.matrix)


if __name__ == "__main__":
    unittest.main()
