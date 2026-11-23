# Report B — QP solver wrappers (Ciclo 2)

## Implementazione
- `src/exactmpc/baselines/qp_solvers.py`: implementati `solve_osqp` e `solve_daqp` con API uniforme `(u, elapsed, iterations, status)`.
- `src/exactmpc/baselines/__init__.py`: esporta `solve_slsqp`, `solve_osqp`, `solve_daqp`.
- `tests/test_qp_solvers.py`: nuovi test (random convex QP, unconstrained, infeasible, warm-start, timing/iterazioni).
- qpOASES non disponibile nell'ambiente: non implementato (documentato in docstring), nessuno stub.

## Specifiche rispettate
- Input float64, P simmetrizzato.
- Vincoli `G @ u <= h`, gestione `m=0`.
- OSQP: matrici sparse CSC per P e G, `l=-inf`, `u=h`, warm-start via `solver.warm_start(x=x0)`.
- DAQP: `daqp.solve(P, q, G, h, blower=-inf array, primal_start=x0, ...)`.
- Timing con `time.perf_counter()` su setup+solve.
- Stato `"solved"` o status originale; soluzione nan se non solved.
- Iterazioni int (0 se non disponibili).

## Verifica
- `PYTHONPATH=src python -m pytest -q` (via .venv): 29 passed, 0 failed (25 esistenti + 4 nuovi).
- Import verificato: `from exactmpc.baselines import solve_osqp, solve_daqp, solve_slsqp`.

## Note
- Avvisi di deprecazione osqp (`polish`/`raise_error`) non bloccanti; API richiesta usa `polish=True`.
- Nessuna modifica al core numerico (`exact/`, `mpc/`).
- Nessuna nuova dipendenza installata.

## Commit
- `52ce8af` on main
