from __future__ import annotations
import json
import os
from typing import List, Dict, Any
import numpy as np


class CommandHistory:
    """
    Authoritative matrix state timeline.
    """

    def __init__(self, initial_snapshot: np.ndarray) -> None:
        self._snapshots: List[np.ndarray] = [initial_snapshot.copy()]
        self._commands: List[Dict[str, Any]] = []
        self._cursor: int = 0

    # ---------------------------------------------------------

    @property
    def current(self) -> np.ndarray:
        return self._snapshots[self._cursor].copy()

    # ---------------------------------------------------------

    def record(self, new_snapshot: np.ndarray, command: Dict[str, Any]) -> None:
        # Truncate forward branch if rewound
        if self._cursor < len(self._snapshots) - 1:
            self._snapshots = self._snapshots[: self._cursor + 1]
            self._commands = self._commands[: self._cursor]

        self._snapshots.append(new_snapshot.copy())
        self._commands.append(command)
        self._cursor += 1

    # ---------------------------------------------------------

    def undo(self) -> bool:
        if self._cursor == 0:
            return False
        self._cursor -= 1
        return True

    def redo(self) -> bool:
        if self._cursor >= len(self._snapshots) - 1:
            return False
        self._cursor += 1
        return True

    # ---------------------------------------------------------

    def replay(self) -> List[np.ndarray]:
        """
        Return snapshots from initial state up to the current cursor.
        """
        return [snap.copy() for snap in self._snapshots[: self._cursor + 1]]

    # ---------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------

    def save(self, name: str) -> None:
        os.makedirs("./history", exist_ok=True)
        path = f"./history/{name}.json"

        data = {
            "commands": self._commands,
            "snapshots": [s.tolist() for s in self._snapshots],
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, name: str) -> None:
        path = f"./history/{name}.json"
        if not os.path.exists(path):
            raise FileNotFoundError(path)

        with open(path, "r") as f:
            data = json.load(f)

        self._commands = data["commands"]
        self._snapshots = [np.array(s, dtype=np.float64) for s in data["snapshots"]]
        self._cursor = len(self._snapshots) - 1


class GaussianEliminator:
    def __init__(self, matrix_str: str, epsilon: float = 1e-10) -> None:
        self.epsilon = float(epsilon)
        matrix = self._parse_matrix(matrix_str)
        self.rows, self.cols = matrix.shape
        self._clean(matrix)

        self.history = CommandHistory(matrix)

    # ---------------------------------------------------------

    @property
    def matrix(self) -> np.ndarray:
        return self.history.current

    # ---------------------------------------------------------

    def _parse_matrix(self, s: str) -> np.ndarray:
        rows = [
            [float(x) for x in line.split()]
            for line in s.strip().split("\n")
            if line.strip()
        ]
        if not rows:
            raise ValueError("Empty matrix.")
        if len({len(r) for r in rows}) != 1:
            raise ValueError("Non-rectangular matrix.")
        return np.array(rows, dtype=np.float64)

    def _clean(self, mat: np.ndarray) -> None:
        mask = np.abs(mat) <= self.epsilon
        mat[mask] = 0.0
        mat[mat == -0.0] = 0.0

    # ---------------------------------------------------------
    # Row Operations
    # ---------------------------------------------------------

    def swap(self, r1: int, r2: int) -> None:
        mat = self.matrix
        mat[[r1, r2]] = mat[[r2, r1]]
        self._clean(mat)
        self.history.record(mat, {"op": "swap", "r1": r1, "r2": r2})

    def scale(self, row: int, scalar: float) -> None:
        if abs(scalar) <= self.epsilon:
            raise ValueError("Scale by zero.")
        mat = self.matrix
        mat[row] *= scalar
        self._clean(mat)
        self.history.record(mat, {"op": "scale", "row": row, "scalar": scalar})

    def add(self, scalar: float, src: int, target: int) -> None:
        if abs(scalar) <= self.epsilon:
            return
        mat = self.matrix
        mat[target] += scalar * mat[src]
        self._clean(mat)
        self.history.record(
            mat, {"op": "add", "scalar": scalar, "src": src, "target": target}
        )

    def pivot(self, row: int, col: int) -> None:
        val = self.matrix[row, col]
        if abs(val) <= self.epsilon:
            raise ValueError("Zero pivot.")
        self.scale(row, 1.0 / val)

    # ---------------------------------------------------------
    # Timeline Controls
    # ---------------------------------------------------------

    def undo(self) -> None:
        self.history.undo()

    def redo(self) -> None:
        self.history.redo()

    def replay(self) -> None:
        """
        Pretty-print the entire timeline from initial state
        to current state.
        """
        print("\nReplay snapshots:")

        snapshots = self.history.replay()

        for step, snap in enumerate(snapshots):
            print(f"\nStep {step}")
            # Temporarily format snapshot using same pretty logic
            rows, cols = snap.shape
            formatted = [[f"{v:.4f}" for v in row] for row in snap]

            col_widths = [
                max(len(formatted[r][c]) for r in range(rows)) for c in range(cols)
            ]

            for r in range(rows):
                row_str = "  ".join(
                    formatted[r][c].rjust(col_widths[c]) for c in range(cols)
                )
                print(f"[ {row_str} ]")

    # ---------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------

    def save(self, name: str) -> None:
        self.history.save(name)

    def load(self, name: str) -> None:
        self.history.load(name)

    # ---------------------------------------------------------
    # Pretty Printing
    # ---------------------------------------------------------

    def __str__(self) -> str:
        mat = self.matrix
        rows, cols = mat.shape

        formatted = [[f"{v:.4f}" for v in row] for row in mat]

        col_widths = [
            max(len(formatted[r][c]) for r in range(rows)) for c in range(cols)
        ]

        lines = []
        for r in range(rows):
            row_str = "  ".join(
                formatted[r][c].rjust(col_widths[c]) for c in range(cols)
            )
            lines.append(f"[ {row_str} ]")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.__str__()
