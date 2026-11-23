# Report B — Benchmark suite (Ciclo 6)

## Implementazione
- `src/exactmpc/data/benchmark_suite.py`: LEVELS L1..L4, `generate_instance`, `generate_level`.
- Export in `src/exactmpc/data/__init__.py`.
- `tests/test_benchmark_suite.py`: 3 test leggeri (L1, 2 istanze).
- CLI: `python -m exactmpc.data.benchmark_suite --level L1 --instances ...`.

## Verifica
- `pytest -q` → 38 passed.
- CLI L1 2 istanze n_jobs=2 → file npz creato con forme corrette.

## Commit
- `28496d8` on main.
