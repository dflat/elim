import unittest
import numpy as np
import os

from elim import GaussianEliminator, format_command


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

    def test_pivot(self):
        m = GaussianEliminator(self.matrix)
        m.pivot(0, 0)

        expected = np.array([[1.0, 0.5], [4.0, 3.0]])
        np.testing.assert_array_equal(m.matrix, expected)

    def test_pivot_zero_raises(self):
        m = GaussianEliminator(self.matrix)
        m.add(-2, 0, 1)  # row 1 becomes [0, 1]
        with self.assertRaises(ValueError):
            m.pivot(1, 0)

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

        entries = m.history.replay()

        # Replay should NOT include scale step
        self.assertEqual(len(entries), 2)

    def test_undo_at_start_returns_false(self):
        m = GaussianEliminator(self.matrix)
        self.assertFalse(m.history.undo())

    def test_redo_at_end_returns_false(self):
        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)
        self.assertFalse(m.history.redo())

    # ---------------------------------------------------------
    # Matrix Consistency Invariant
    # ---------------------------------------------------------

    def test_matrix_equals_last_replay_snapshot(self):
        m = GaussianEliminator(self.matrix)

        m.swap(0, 1)
        m.scale(0, 0.5)

        entries = m.history.replay()
        last_snapshot, _ = entries[-1]

        np.testing.assert_array_equal(m.matrix, last_snapshot)

    # ---------------------------------------------------------
    # Replay Command Annotations
    # ---------------------------------------------------------

    def test_replay_initial_entry_has_no_command(self):
        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)

        entries = m.history.replay()
        _, cmd = entries[0]
        self.assertIsNone(cmd)

    def test_replay_entries_have_commands(self):
        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)
        m.scale(0, 0.5)

        entries = m.history.replay()
        self.assertEqual(len(entries), 3)

        _, cmd1 = entries[1]
        self.assertEqual(cmd1["op"], "swap")

        _, cmd2 = entries[2]
        self.assertEqual(cmd2["op"], "scale")

    def test_format_command_swap(self):
        self.assertEqual(format_command({"op": "swap", "r1": 0, "r2": 1}), "R1 <-> R2")

    def test_format_command_scale(self):
        desc = format_command({"op": "scale", "row": 0, "scalar": 0.5})
        self.assertEqual(desc, "R1 := 0.5*R1")

    def test_format_command_add(self):
        desc = format_command({"op": "add", "scalar": -2, "src": 0, "target": 1})
        self.assertEqual(desc, "R2 := -2*R1 + R2")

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

    def test_save_and_load_preserves_cursor(self):
        """Cursor position must survive serialization round-trip."""
        filename = "unit_test_cursor"

        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)
        m.scale(0, 0.5)
        m.add(-2, 0, 1)
        m.undo()
        m.undo()  # cursor at step 1 (after swap only)

        saved_cursor = m.history._cursor
        saved_matrix = m.matrix.copy()

        m.save(filename)

        m2 = GaussianEliminator(self.matrix)
        m2.load(filename)

        self.assertEqual(m2.history._cursor, saved_cursor)
        np.testing.assert_array_equal(m2.matrix, saved_matrix)

        # Redo should still work after load
        self.assertTrue(m2.history.redo())

        path = f"./history/{filename}.json"
        if os.path.exists(path):
            os.remove(path)

    def test_save_and_load_preserves_redo_after_undo(self):
        """Forward history must survive save/load so redo works."""
        filename = "unit_test_redo"

        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)
        m.scale(0, 0.5)
        m.undo()

        m.save(filename)

        m2 = GaussianEliminator(self.matrix)
        m2.load(filename)

        # redo should restore the scale
        self.assertTrue(m2.history.redo())
        expected = np.array([[2.0, 1.5], [2.0, 1.0]])
        np.testing.assert_array_equal(m2.matrix, expected)

        path = f"./history/{filename}.json"
        if os.path.exists(path):
            os.remove(path)

    def test_save_and_load_preserves_commands(self):
        """Commands must survive serialization for replay annotations."""
        filename = "unit_test_commands"

        m = GaussianEliminator(self.matrix)
        m.swap(0, 1)
        m.add(-0.5, 0, 1)

        m.save(filename)

        m2 = GaussianEliminator(self.matrix)
        m2.load(filename)

        entries = m2.history.replay()
        self.assertEqual(len(entries), 3)
        self.assertIsNone(entries[0][1])
        self.assertEqual(entries[1][1]["op"], "swap")
        self.assertEqual(entries[2][1]["op"], "add")

        path = f"./history/{filename}.json"
        if os.path.exists(path):
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
