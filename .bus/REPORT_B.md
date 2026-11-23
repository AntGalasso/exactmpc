# Report B — H5 singular case (Ciclo 5)

## Implementazione
- `experiments/h5_singular_case.py`: sostituito stub con CLI completo.
- Usa `ExactSingularQP`/`solve_exact_singular`, baselines `solve_daqp`/`solve_osqp` warm-started.
- Output CSV `results/data/h5_singular_case.csv`, figura opzionale.

## Verifica
- Run `--samples 100 --seed 0`: exit 0, found_exact=75/100, daqp_solved=100, osqp_solved=2.
- null_diff mean=9.861e-13, frac warm-start sensitive=1.000 → SUPPORT.
- Determinismo verificato.
- `pytest -q` → 35 passed.

## Commit
- `804adf8` on main.
