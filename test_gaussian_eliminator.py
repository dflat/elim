import unittest
import numpy as np
import os

from elim import GaussianEliminator


class TestGaussianEliminator(unittest.TestCase):
    def setUp(self):
        self.matrix = """
        2 1
        4 3
        """

    # ---------------------------------------------------------
    # Basic Row Operations
    # ---------------------------------------------------------

    def test_swap(self):
        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)

        expected = np.array([[4.0, 3.0], [2.0, 1.0]])
        np.testing.assert_array_equal(m.matrix, expected)

    def test_scale(self):
        m = GaussianEliminator(self.matrix)
        m.scale(0, 0.5)

        expected = np.array([[1.0, 0.5], [4.0, 3.0]])
        np.testing.assert_array_equal(m.matrix, expected)

    def test_add(self):
        m = GaussianEliminator(self.matrix)
        m.add(-2, 0, 1)

        expected = np.array([[2.0, 1.0], [0.0, 1.0]])
        np.testing.assert_array_equal(m.matrix, expected)

    # ---------------------------------------------------------
    # Timeline Invariants
    # ---------------------------------------------------------

    def test_undo_reduces_replay_length(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        m.scale(0, 0.5)

        full_length = len(m.history.replay())
        self.assertEqual(full_length, 3)

        m.undo()

        reduced_length = len(m.history.replay())
        self.assertEqual(reduced_length, 2)

    def test_redo_restores_state(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        after_swap = m.matrix.copy()

        m.undo()
        m.redo()

        np.testing.assert_array_equal(m.matrix, after_swap)

    def test_undo_does_not_delete_forward_history(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        m.scale(0, 0.5)

        m.undo()

        # redo should still exist
        m.redo()

        expected = np.array([[2.0, 1.0], [4.0, 3.0]])
        expected[[0, 1]] = expected[[1, 0]]
        expected[0] *= 0.5

        np.testing.assert_array_equal(m.matrix, expected)

    def test_new_operation_after_undo_truncates_forward_branch(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        m.scale(0, 0.5)

        m.undo()  # remove scale from active timeline

        # New branch
        m.add(-2, 0, 1)

        replay_len = len(m.history.replay())
        self.assertEqual(replay_len, 3)

        # Ensure redo no longer works
        redo_result = m.history.redo()
        self.assertFalse(redo_result)

    def test_replay_respects_cursor(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        m.scale(0, 0.5)

        m.undo()

        snapshots = m.history.replay()

        # Replay should NOT include scale step
        self.assertEqual(len(snapshots), 2)

    # ---------------------------------------------------------
    # Matrix Consistency Invariant
    # ---------------------------------------------------------

    def test_matrix_equals_last_replay_snapshot(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        m.scale(0, 0.5)

        snapshots = m.history.replay()
        last_snapshot = snapshots[-1]

        np.testing.assert_array_equal(m.matrix, last_snapshot)

    # ---------------------------------------------------------
    # Persistence Invariants
    # ---------------------------------------------------------

    def test_save_and_load_preserves_active_timeline(self):
        filename = "unit_test_history"

        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)
        m.scale(0, 0.5)
        m.undo()  # active timeline length = 2

        active_len = len(m.history.replay())

        m.save(filename)

        m2 = GaussianEliminator(self.matrix)
        m2.load(filename)

        loaded_len = len(m2.history.replay())

        self.assertEqual(active_len, loaded_len)
        np.testing.assert_array_equal(m.matrix, m2.matrix)

        # Cleanup file after test
        path = f"./history/{filename}.json"
        if os.path.exists(path):
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
