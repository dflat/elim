# GaussianEliminator

Interactive Gaussian elimination with undo/redo, annotated replay, and persistent command history.

Requires Python 3.9+ and NumPy.

## Usage

```python
from elim import GaussianEliminator

m = GaussianEliminator("""
 2  1 -1   8
-3 -1  2 -11
-2  1  2  -3
""")
```

### Row operations

All operations use 1-based row/column numbers and print what they did.

```python
m.swap(1, 2)        # R1 <-> R2
m.pivot(1, 1)       # R1 := -0.333*R1  (normalizes entry to 1)
m.scale(2, 2)       # R2 := 2*R2
m.add(-2, 1, 2)     # R2 := -2*R1 + R2
```

Read the current matrix at any time with `m.matrix` or `print(m)`.

### Undo / redo

```python
m.undo()
m.redo()
```

Undo moves the cursor back; the forward history is preserved until a new operation branches off.

### Replay

```python
m.replay()
```

Prints every step from the initial matrix to the current cursor position, annotated with the operation that produced it:

```
Step 0  (initial)
[  2.0000   1.0000  -1.0000   8.0000 ]
[ -3.0000  -1.0000   2.0000 -11.0000 ]
[ -2.0000   1.0000   2.0000  -3.0000 ]

Step 1  R1 <-> R2
[ -3.0000  -1.0000   2.0000 -11.0000 ]
[  2.0000   1.0000  -1.0000   8.0000 ]
[ -2.0000   1.0000   2.0000  -3.0000 ]
```

The underlying `m.history.replay()` returns a list of `(snapshot, command)` tuples for programmatic access. The first entry's command is `None` (initial state).

### Persistence

```python
m.save("hw3-prob2")

m2 = GaussianEliminator("1 0\n0 1")  # dummy, will be overwritten
m2.load("hw3-prob2")
```

Saves to `./history/<name>.json`. The cursor position, all snapshots, and all commands (including forward redo history) are preserved across save/load.

### Numerical handling

Entries within `epsilon` (default `1e-10`) of zero are cleaned to `0.0` after every operation. Pass a custom epsilon to the constructor:

```python
m = GaussianEliminator(matrix_str, epsilon=1e-12)
```

## Tests

```bash
python -m unittest test_gaussian_eliminator -v
```
