from __future__ import annotations
import numpy as np
from typing import List, Dict, Any


class GaussianEliminator:
    """
    Interactive Gaussian Elimination with command buffering,
    undo/redo capability, and replay support.

    Parameters
    ----------
    matrix_str : str
        Space-delimited, newline-separated matrix.
    epsilon : float
        Threshold for floating-point zeroing.
    """

    # ==============================================================
    # Initialization
    # ==============================================================

    def __init__(self, matrix_str: str, epsilon: float = 1e-10) -> None:
        self.epsilon: float = float(epsilon)
        self.matrix: np.ndarray = self._parse_matrix(matrix_str)
        self.rows, self.cols = self.matrix.shape

        self._clean()

        # Command system
        self._history: List[np.ndarray] = [self.matrix.copy()]
        self._commands: List[Dict[str, Any]] = []
        self._cursor: int = 0

        print("Initialized Matrix:")
        print(self)

    # ==============================================================
    # Internal Utilities
    # ==============================================================

    def _parse_matrix(self, matrix_str: str) -> np.ndarray:
        try:
            rows = [
                [float(x) for x in line.split()]
                for line in matrix_str.strip().split("\n")
                if line.strip()
            ]
        except ValueError as exc:
            raise ValueError(
                "Invalid matrix format. Use space-separated numbers."
            ) from exc

        if not rows:
            raise ValueError("Matrix cannot be empty.")

        lengths = {len(r) for r in rows}
        if len(lengths) != 1:
            raise ValueError("All rows must have same column count.")

        return np.array(rows, dtype=np.float64)

    def _validate_row(self, row: int) -> None:
        if not (0 <= row < self.rows):
            raise IndexError(f"Row index {row} out of bounds.")

    def _validate_col(self, col: int) -> None:
        if not (0 <= col < self.cols):
            raise IndexError(f"Column index {col} out of bounds.")

    def _clean(self) -> None:
        mask = np.abs(self.matrix) <= self.epsilon
        self.matrix[mask] = 0.0
        self.matrix[self.matrix == -0.0] = 0.0

    def _truncate_forward_history(self) -> None:
        if self._cursor < len(self._history) - 1:
            self._history = self._history[: self._cursor + 1]
            self._commands = self._commands[: self._cursor]

    def _record(self, command: Dict[str, Any]) -> None:
        self._truncate_forward_history()
        self._history.append(self.matrix.copy())
        self._commands.append(command)
        self._cursor += 1

    def _print_step(self, message: str) -> None:
        print(f"\n--- {message} ---")
        print(self)

    # ==============================================================
    # Public Row Operations (No Chaining)
    # ==============================================================

    def swap(self, r1: int, r2: int) -> None:
        self._validate_row(r1)
        self._validate_row(r2)

        if r1 == r2:
            return

        self.matrix[[r1, r2]] = self.matrix[[r2, r1]]
        self._clean()

        cmd = {"op": "swap", "r1": r1, "r2": r2}
        self._record(cmd)
        self._print_step(f"Swap: R{r1} <-> R{r2}")

    def scale(self, row: int, scalar: float) -> None:
        self._validate_row(row)

        if abs(scalar) <= self.epsilon:
            raise ValueError("Cannot scale by zero or near-zero scalar.")

        self.matrix[row] *= scalar
        self._clean()

        cmd = {"op": "scale", "row": row, "scalar": scalar}
        self._record(cmd)
        self._print_step(f"Scale: R{row} = {scalar:.4g} * R{row}")

    def add(self, scalar: float, src_row: int, target_row: int) -> None:
        self._validate_row(src_row)
        self._validate_row(target_row)

        if abs(scalar) <= self.epsilon:
            return

        self.matrix[target_row] += scalar * self.matrix[src_row]
        self._clean()

        cmd = {
            "op": "add",
            "scalar": scalar,
            "src": src_row,
            "target": target_row,
        }
        self._record(cmd)
        self._print_step(f"Add: R{target_row} = {scalar:.4g}R{src_row} + R{target_row}")

    def pivot(self, row: int, col: int) -> None:
        self._validate_row(row)
        self._validate_col(col)

        pivot_val = self.matrix[row, col]

        if abs(pivot_val) <= self.epsilon:
            raise ValueError("Pivot element is zero within epsilon.")

        print(f"\n(Pivoting on entry ({row}, {col}) = {pivot_val:.4g})")
        self.scale(row, 1.0 / pivot_val)

    # ==============================================================
    # Undo / Redo / Replay
    # ==============================================================

    def undo(self) -> None:
        if self._cursor == 0:
            print("\nNothing to undo.")
            return

        self._cursor -= 1
        self.matrix = self._history[self._cursor].copy()

        print("\n--- Undo ---")
        print(self)

    def redo(self) -> None:
        if self._cursor >= len(self._history) - 1:
            print("\nNothing to redo.")
            return

        self._cursor += 1
        self.matrix = self._history[self._cursor].copy()

        print("\n--- Redo ---")
        print(self)

    def replay(self) -> None:
        print("\n=== Replaying Command History ===")
        self.matrix = self._history[0].copy()
        print("\nInitial State:")
        print(self)

        for i, cmd in enumerate(self._commands):
            self.matrix = self._history[i + 1].copy()
            print(f"\nStep {i + 1}: {cmd}")
            print(self)

        self._cursor = len(self._history) - 1
        print("\n=== Replay Complete ===")

    # ==============================================================
    # Pretty Printing
    # ==============================================================

    def __str__(self) -> str:
        formatted = [[f"{val:.4f}" for val in row] for row in self.matrix]

        col_widths = [
            max(len(formatted[r][c]) for r in range(self.rows))
            for c in range(self.cols)
        ]

        lines = []
        for r in range(self.rows):
            row_str = "  ".join(
                formatted[r][c].rjust(col_widths[c]) for c in range(self.cols)
            )
            lines.append(f"[ {row_str} ]")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.__str__()
