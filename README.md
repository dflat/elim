# GaussianEliminator

An interactive Gaussian Elimination engine with:

* Manual row operations (`swap`, `scale`, `add`, `pivot`)
* Full undo / redo support
* Deterministic replay
* Persistent command history (`save` / `load`)
* Numerically robust floating-point handling
* Clean NumPy-backed implementation

The system stores complete matrix snapshots to guarantee exact rewind behavior.

---

## Installation

Requires Python ≥ 3.9 and NumPy.

```bash
pip install numpy
```

---

## Quick Start (Copy-Paste Example)

You can copy and paste this entire block into a Python REPL or script.

```python
from elim import GaussianEliminator

matrix = """
2  1 -1  8
-3 -1  2 -11
-2  1  2 -3
"""

# Short name for convenience
m = GaussianEliminator(matrix)

# Perform row operations
m.swap(0, 1)
m.pivot(0, 0)
m.add(-2, 0, 1)
m.add(3, 0, 2)

print("\nCurrent matrix:")
print(m.matrix)

# Undo last step
m.undo()
print("\nAfter undo:")
print(m.matrix)

# Redo
m.redo()
print("\nAfter redo:")
print(m.matrix)

# Save history
m.save("chap2-prob3")

# Load into new instance
m2 = GaussianEliminator(matrix)
m2.load("chap2-prob3")

print("\nLoaded state in new instance:")
print(m2.matrix)

# Replay entire timeline
print("\nReplay snapshots:")
for step, snap in enumerate(m2.replay()):
    print(f"\nStep {step}")
    print(snap)
```

---

## Available Operations

### `swap(r1, r2)`

Swap two rows.

```
R_r1 <-> R_r2
```

---

### `scale(row, scalar)`

Multiply a row by a nonzero scalar.

```
R_row = scalar * R_row
```

---

### `add(scalar, src, target)`

Add a scaled row to another row.

```
R_target = scalar * R_src + R_target
```

---

### `pivot(row, col)`

Normalize pivot element to 1.

Internally calls `scale(row, 1 / matrix[row, col])`.

---

## Timeline Controls

### `undo()`

Rewind one operation.

### `redo()`

Move forward one operation.

### `replay()`

Return a list of all matrix snapshots from initial state through final state.

---

## Persistence

### `save(name)`

Saves history to:

```
./history/<name>.json
```

The directory is created automatically if it does not exist.

### `load(name)`

Loads history from disk and restores full timeline state.

This allows:

* Tweaking the starting matrix
* Replaying identical operation sequences
* Sharing elimination steps

---

## Numerical Robustness

The system applies:

* Global epsilon threshold (default `1e-10`)
* Automatic zero-cleaning after every operation
* Removal of negative zero (`-0.0`)
* Exact rewind via stored snapshots

Undo/redo is deterministic and drift-free.

---

## Running the Test Suite

If you included the provided test file:

```bash
python -m unittest test_gaussian_eliminator.py
```

The suite verifies:

* All row operations
* Undo / redo correctness
* Replay consistency
* Save/load equivalence

---

## Design Notes

* Matrix state is owned by the command history.
* Snapshots are stored to guarantee exact reversibility.
* Commands are serialized for inspection and replay.
* No chaining is used to avoid redundant IPython printing.

---

## Example Workflow (Linear Algebra Course Style)

1. Perform elimination interactively.
2. Save as `"chapter3-problem5"`.
3. Submit the JSON file along with your solution.
4. Reload later to review each step.
5. Replay to study pivot strategy.

---

If you would like extensions, possible directions include:

* Memory-optimized delta encoding
* Branching timelines
* Symbolic rational arithmetic backend
* GUI visualization layer
* Deterministic replay from commands only (without snapshots)

---

**Authoritative matrix access:**

```python
m.matrix
```

Always reflects the current timeline state.
