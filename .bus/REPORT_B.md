# Report B — GuardSet (Ciclo 7)

## Implementazione
- `src/exactmpc/interface/guard_set.py`: GuardSet H-polytope con contains, support, intersect, sample, bounding_box, from_box.
- Export in `interface/__init__.py`; re-export in `feasible_set.py`.
- `tests/test_guard_set.py`: 6 test.

## Verifica
- `pytest -q` → 44 passed.

## Commit
- `0626199` on main.
