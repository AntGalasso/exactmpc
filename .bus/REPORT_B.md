# Report B — Sobol / Hit-and-Run data (Ciclo 3)

## Implementazione
- Creato `src/exactmpc/data/__init__.py` e `src/exactmpc/data/sobol_walk.py`.
- Funzioni: `sobol_points`, `chebyshev_center`, `hit_and_run`, `sample_polytope`.
- `tests/test_sobol_walk.py`: 6 nuovi test.

## Verifica
- `PYTHONPATH=src python -m pytest -q` (via .venv): 35 passed, 0 failed (29 esistenti + 6 nuovi).
- Import verificato: `from exactmpc.data import sobol_points, sample_polytope`.
- Test n_jobs=2 produce 40 punti validi e fattibili.

## Note
- Uso scipy.stats.qmc.Sobol, scipy.optimize.linprog (HiGHS), multiprocessing spawn.
- Nessuna modifica al core (`exact/`, `mpc/`, `interface/`).

## Commit
- `c86a2ee` on main
