from __future__ import annotations
import numpy as np


class GaussianEliminator:
    """
    Interactive Gaussian Elimination helper using NumPy.

    Supports manual row operations and automatic RREF reduction.

    Parameters
    ----------
    matrix_str : str
        Space-delimited, newline-separated matrix representation.
    epsilon : float, optional
        Threshold below which floating-point values are treated as zero.
    """

    def __init__(self, matrix_str: str, epsilon: float = 1e-10) -> None:
        self.epsilon: float = float(epsilon)

        self.matrix: np.ndarray = self._parse_matrix(matrix_str)
        self.rows, self.cols = self.matrix.shape

        self._clean()
        print("Initialized Matrix:")
        print(self)

    # ------------------------------------------------------------------
    # Internal Utilities
    # ------------------------------------------------------------------

    def _parse_matrix(self, matrix_str: str) -> np.ndarray:
        """Parse string input into a rectangular NumPy array."""
        try:
            rows = [
                [float(x) for x in line.split()]
                for line in matrix_str.strip().split("\n")
                if line.strip()
            ]
        except ValueError as exc:
            raise ValueError(
                "Invalid matrix format. Use space-separated numbers and newline-separated rows."
            ) from exc

        if not rows:
            raise ValueError("Matrix cannot be empty.")

        row_lengths = {len(r) for r in rows}
        if len(row_lengths) != 1:
            raise ValueError("All rows must have the same number of columns.")

        return np.array(rows, dtype=np.float64)

    def _validate_row(self, row: int) -> None:
        if not (0 <= row < self.rows):
            raise IndexError(f"Row index {row} out of bounds (0–{self.rows - 1}).")

    def _validate_col(self, col: int) -> None:
        if not (0 <= col < self.cols):
            raise IndexError(f"Column index {col} out of bounds (0–{self.cols - 1}).")

    def _clean(self) -> None:
        """Apply epsilon threshold and eliminate negative zeros."""
        mask = np.abs(self.matrix) <= self.epsilon
        self.matrix[mask] = 0.0
        self.matrix[self.matrix == -0.0] = 0.0

    def _print_step(self, message: str) -> None:
        print(f"\n--- {message} ---")
        print(self)

    # ------------------------------------------------------------------
    # Public Row Operations
    # ------------------------------------------------------------------

    def swap(self, r1: int, r2: int) -> GaussianEliminator:
        """
        Swap two rows.

        Parameters
        ----------
        r1 : int
            First row index.
        r2 : int
            Second row index.
        """
        self._validate_row(r1)
        self._validate_row(r2)

        if r1 == r2:
            return self

        self.matrix[[r1, r2]] = self.matrix[[r2, r1]]
        self._print_step(f"Swap: R{r1} <-> R{r2}")
        return self

    def scale(self, row: int, scalar: float) -> GaussianEliminator:
        """
        Scale a row by a nonzero scalar.

        Parameters
        ----------
        row : int
            Row index.
        scalar : float
            Multiplicative factor.
        """
        self._validate_row(row)

        if abs(scalar) <= self.epsilon:
            raise ValueError("Cannot scale by zero or near-zero scalar.")

        self.matrix[row] *= scalar
        self._clean()
        self._print_step(f"Scale: R{row} = {scalar:.4g} * R{row}")
        return self

    def add(self, scalar: float, src_row: int, target_row: int) -> GaussianEliminator:
        """
        Perform row addition:

            R_target = scalar * R_src + R_target

        Parameters
        ----------
        scalar : float
            Multiplicative factor for source row.
        src_row : int
            Source row index.
        target_row : int
            Target row index.
        """
        self._validate_row(src_row)
        self._validate_row(target_row)

        if abs(scalar) <= self.epsilon:
            return self  # No-op

        self.matrix[target_row] += scalar * self.matrix[src_row]
        self._clean()

        self._print_step(f"Add: R{target_row} = {scalar:.4g}R{src_row} + R{target_row}")
        return self

    def pivot(self, row: int, col: int) -> GaussianEliminator:
        """
        Normalize the pivot entry at (row, col) to 1.

        Parameters
        ----------
        row : int
            Row index of pivot.
        col : int
            Column index of pivot.
        """
        self._validate_row(row)
        self._validate_col(col)

        pivot_val = self.matrix[row, col]

        if abs(pivot_val) <= self.epsilon:
            raise ValueError(
                f"Pivot at ({row}, {col}) is zero (within epsilon). Cannot pivot."
            )

        print(f"\n(Pivoting on entry ({row}, {col}) = {pivot_val:.4g})")
        return self.scale(row, 1.0 / pivot_val)

    # ------------------------------------------------------------------
    # Automatic RREF
    # ------------------------------------------------------------------

    def solve_auto(self) -> GaussianEliminator:
        """
        Perform automatic Reduced Row Echelon Form (RREF)
        using partial pivoting.
        """
        print("\n=== Starting Automatic Elimination ===")

        pivot_row = 0

        for col in range(self.cols):
            if pivot_row >= self.rows:
                break

            column_slice = self.matrix[pivot_row:, col]
            max_idx = np.argmax(np.abs(column_slice))
            candidate_row = int(pivot_row + max_idx)

            if abs(self.matrix[candidate_row, col]) <= self.epsilon:
                continue

            if candidate_row != pivot_row:
                self.swap(pivot_row, candidate_row)

            self.pivot(pivot_row, col)

            # Vectorized elimination
            for r in range(self.rows):
                if r == pivot_row:
                    continue
                factor = self.matrix[r, col]
                if abs(factor) > self.epsilon:
                    self.add(-factor, pivot_row, r)

            pivot_row += 1

        print("\n=== Elimination Complete ===")
        return self

    # ------------------------------------------------------------------
    # Pretty Printing
    # ------------------------------------------------------------------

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
