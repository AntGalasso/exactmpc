# Report B — TOPP (Ciclo 8)

## Implementazione
- `src/exactmpc/baselines/topp.py`: `solve_topp` (scipy SLSQP) con variabili b_i, vincoli velocità/accelerazione, ottimizzazione tempo totale.
- Export in `baselines/__init__.py`.
- `tests/test_topp.py`: 4 test.

## Verifica
- `pytest -q` → 48 passed.

## Commit
- `ddec410` on main.
