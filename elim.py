from __future__ import annotations
import json
import os
from typing import List, Dict, Any
import numpy as np


# ==============================================================
# CommandHistory
# ==============================================================


class CommandHistory:
    """
    Stores command buffer and matrix snapshots.

    Provides undo/redo, replay, and JSON persistence.
    """

    def __init__(self, initial_snapshot: np.ndarray) -> None:
        self._snapshots: List[np.ndarray] = [initial_snapshot.copy()]
        self._commands: List[Dict[str, Any]] = []
        self._cursor: int = 0

    # ----------------------------------------------------------

    def record(self, snapshot: np.ndarray, command: Dict[str, Any]) -> None:
        """Record a new command and snapshot."""
        # Truncate forward history if rewound
        if self._cursor < len(self._snapshots) - 1:
            self._snapshots = self._snapshots[: self._cursor + 1]
            self._commands = self._commands[: self._cursor]

        self._snapshots.append(snapshot.copy())
        self._commands.append(command)
        self._cursor += 1

    # ----------------------------------------------------------

    def undo(self) -> np.ndarray | None:
        if self._cursor == 0:
            return None

        self._cursor -= 1
        return self._snapshots[self._cursor].copy()

    def redo(self) -> np.ndarray | None:
        if self._cursor >= len(self._snapshots) - 1:
            return None

        self._cursor += 1
        return self._snapshots[self._cursor].copy()

    def replay(self) -> List[np.ndarray]:
        """Return list of snapshots in order."""
        return [snap.copy() for snap in self._snapshots]

    # ----------------------------------------------------------
    # Persistence
    # ----------------------------------------------------------

    def save(self, name: str) -> None:
        os.makedirs("./history", exist_ok=True)
        path = f"./history/{name}.json"

        data = {
            "commands": self._commands,
            "snapshots": [snap.tolist() for snap in self._snapshots],
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"\nHistory saved to {path}")

    def load(self, name: str) -> np.ndarray:
        path = f"./history/{name}.json"

        if not os.path.exists(path):
            raise FileNotFoundError(f"No history file found at {path}")

        with open(path, "r") as f:
            data = json.load(f)

        self._commands = data["commands"]
        self._snapshots = [np.array(s, dtype=np.float64) for s in data["snapshots"]]
        self._cursor = len(self._snapshots) - 1

        print(f"\nHistory loaded from {path}")
        return self._snapshots[self._cursor].copy()


# ==============================================================
# GaussianEliminator
# ==============================================================


class GaussianEliminator:
    """
    Gaussian Elimination engine with externalized command history.
    """

    def __init__(self, matrix_str: str, epsilon: float = 1e-10) -> None:
        self.epsilon: float = float(epsilon)
        self.matrix: np.ndarray = self._parse_matrix(matrix_str)
        self.rows, self.cols = self.matrix.shape

        self._clean()

        self.history = CommandHistory(self.matrix)

        print("Initialized Matrix:")
        print(self)

    # ----------------------------------------------------------
    # Parsing & Validation
    # ----------------------------------------------------------

    def _parse_matrix(self, matrix_str: str) -> np.ndarray:
        rows = [
            [float(x) for x in line.split()]
            for line in matrix_str.strip().split("\n")
            if line.strip()
        ]

        if not rows:
            raise ValueError("Matrix cannot be empty.")

        if len({len(r) for r in rows}) != 1:
            raise ValueError("All rows must have equal column count.")

        return np.array(rows, dtype=np.float64)

    def _validate_row(self, row: int) -> None:
        if not (0 <= row < self.rows):
            raise IndexError(f"Row {row} out of bounds.")

    def _validate_col(self, col: int) -> None:
        if not (0 <= col < self.cols):
            raise IndexError(f"Column {col} out of bounds.")

    def _clean(self) -> None:
        mask = np.abs(self.matrix) <= self.epsilon
        self.matrix[mask] = 0.0
        self.matrix[self.matrix == -0.0] = 0.0

    def _record(self, command: Dict[str, Any]) -> None:
        self.history.record(self.matrix, command)

    def _print_step(self, msg: str) -> None:
        print(f"\n--- {msg} ---")
        print(self)

    # ----------------------------------------------------------
    # Row Operations
    # ----------------------------------------------------------

    def swap(self, r1: int, r2: int) -> None:
        self._validate_row(r1)
        self._validate_row(r2)

        if r1 == r2:
            return

        self.matrix[[r1, r2]] = self.matrix[[r2, r1]]
        self._clean()

        self._record({"op": "swap", "r1": r1, "r2": r2})
        self._print_step(f"Swap: R{r1} <-> R{r2}")

    def scale(self, row: int, scalar: float) -> None:
        self._validate_row(row)

        if abs(scalar) <= self.epsilon:
            raise ValueError("Cannot scale by zero.")

        self.matrix[row] *= scalar
        self._clean()

        self._record({"op": "scale", "row": row, "scalar": scalar})
        self._print_step(f"Scale: R{row} = {scalar:.4g} * R{row}")

    def add(self, scalar: float, src: int, target: int) -> None:
        self._validate_row(src)
        self._validate_row(target)

        if abs(scalar) <= self.epsilon:
            return

        self.matrix[target] += scalar * self.matrix[src]
        self._clean()

        self._record(
            {
                "op": "add",
                "scalar": scalar,
                "src": src,
                "target": target,
            }
        )

        self._print_step(f"Add: R{target} = {scalar:.4g}R{src} + R{target}")

    def pivot(self, row: int, col: int) -> None:
        self._validate_row(row)
        self._validate_col(col)

        val = self.matrix[row, col]
        if abs(val) <= self.epsilon:
            raise ValueError("Pivot element is zero.")

        print(f"\n(Pivoting on ({row},{col}) = {val:.4g})")
        self.scale(row, 1.0 / val)

    # ----------------------------------------------------------
    # Undo / Redo / Replay
    # ----------------------------------------------------------

    def undo(self) -> None:
        snap = self.history.undo()
        if snap is None:
            print("\nNothing to undo.")
            return

        self.matrix = snap
        print("\n--- Undo ---")
        print(self)

    def redo(self) -> None:
        snap = self.history.redo()
        if snap is None:
            print("\nNothing to redo.")
            return

        self.matrix = snap
        print("\n--- Redo ---")
        print(self)

    def replay(self) -> None:
        print("\n=== Replay ===")
        snapshots = self.history.replay()
        for i, snap in enumerate(snapshots):
            self.matrix = snap
            print(f"\nStep {i}:")
            print(self)

    # ----------------------------------------------------------
    # Persistence API
    # ----------------------------------------------------------

    def save(self, name: str) -> None:
        self.history.save(name)

    def load(self, name: str) -> None:
        self.matrix = self.history.load(name)
        print("\n--- Loaded State ---")
        print(self)

    # ----------------------------------------------------------
    # Pretty Print
    # ----------------------------------------------------------

    def __str__(self) -> str:
        formatted = [[f"{v:.4f}" for v in row] for row in self.matrix]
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
