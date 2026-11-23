# TASK A -> B (Ciclo 2)

## Ruolo e vincoli
Agente B (Builder): implementa integralmente questo task in `src/`, `tests/`.
Nessun stub, TODO o `pass`. Float64. Esegui `pytest` (tutti i test passano). Documenta in
`.bus/REPORT_B.md`, git commit & push, scrive `.bus/PROMPT_FOR_A.md`, poi `touch .bus/ready_for_a`.

## Obiettivo
Sostituire lo stub `src/exactmpc/baselines/qp_solvers.py` con wrapper robusti per OSQP e DAQP
(available nell'ambiente) con API uniforme, timing, gestione warm-start e casi infeasibili.
qpOASES non è disponibile: non implementare stub; documentare l'assenza.

## File da modificare / creare
- `src/exactmpc/baselines/qp_solvers.py` (rimpiazza stub)
- `src/exactmpc/baselines/__init__.py` (esporta le nuove funzioni)
- `tests/test_qp_solvers.py` (nuovo)

## API richiesta
```python
def solve_osqp(P, q, G, h, *, x0=None, eps_abs=1e-8, eps_rel=1e-8,
               max_iter=10000, polish=True, verbose=False) -> tuple[np.ndarray, float, int, str]: ...

def solve_daqp(P, q, G, h, *, x0=None, primal_tol=1e-8, dual_tol=1e-12,
               iter_limit=10000, verbose=False) -> tuple[np.ndarray, float, int, str]: ...
```
Ritorno: `(u, elapsed_seconds, iterations, status)`.

## Specifiche
1. Input float64; `P` simmetrizzato (`0.5*(P+P.T)`). Forme: P `(n,n)`, q `(n,)`, G `(m,n)`, h `(m,)`.
2. Vincoli: `G @ u <= h`. Gestire `m=0` (nessun vincolo) senza crash.
3. OSQP: usare matrici sparse CSC per P e G; `l=-inf`, `u=h`. Warm-start: se `x0` fornito, `solver.warm_start(x=x0)` prima di `solve()`.
4. DAQP: chiamare `daqp.solve(P, q, G, h, blower=-inf, primal_start=x0, ...)`; passare `primal_tol`, `dual_tol`, `iter_limit`.
5. Tempo: misurare con `time.perf_counter()` l'intera chiamata (setup + solve).
6. Stato: stringa `"solved"` se convergenza; altrimenti status originale (es. `"primal infeasible"`, exitflag).
7. Soluzione: array float64 se solved; altrimenti `np.full(n, np.nan)`.
8. Iterazioni: int (0 per caso non vincolato o se non disponibile).
9. Nessun uso di qpOASES; documentare in docstring che non è disponibile nell'ambiente.
10. Esportare da `baselines/__init__.py`: `solve_osqp`, `solve_daqp`, `solve_slsqp`.

## Test richiesti (`tests/test_qp_solvers.py`)
- QP convesso casuale (n=4, m=6): soluzione di entrambi i solver entro 1e-6 da `solve_slsqp` su istanze fattibili.
- Caso non vincolato (m=0): soluzione `-P^{-1} q`.
- Caso infeasible: ritorno nan e status != "solved".
- Warm-start con `x0` non genera eccezioni e ritorna solved.
- `elapsed >= 0`, `iterations >= 0`.

## Verifica
- `PYTHONPATH=src python -m pytest -q` passa (test esistenti + nuovi).
- Import: `from exactmpc.baselines import solve_osqp, solve_daqp, solve_slsqp`.

## Note
- Non modificare il core numerico (`exact/`, `mpc/`).
- Non installare nuove dipendenze (osqp e daqp già presenti).
- Float64 ovunque.
