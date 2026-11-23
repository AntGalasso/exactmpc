# TASK A -> B (Ciclo 3)

## Ruolo e vincoli
Agente B (Builder): implementa integralmente questo task in `src/`, `tests/`.
Nessun stub, TODO o `pass`. Float64. Esegui `pytest` (tutti i test passano). Documenta in
`.bus/REPORT_B.md`, git commit & push, scrive `.bus/PROMPT_FOR_A.md`, poi `touch .bus/ready_for_a`.

## Obiettivo
Creare il pacchetto `src/exactmpc/data/` e implementare `sobol_walk.py`: generatore di punti
quasi-casuali (Sobol) e campionatore Hit-and-Run con centro di Chebyshev per politopi
`{A x <= b}`, con supporto multiprocessing e senza leak di memoria. Base del Modulo C (Scaling).

## File da creare / modificare
- `src/exactmpc/data/__init__.py`
- `src/exactmpc/data/sobol_walk.py`
- `tests/test_sobol_walk.py`

## API richiesta
```python
def sobol_points(n: int, d: int, *, seed: int = 0, scramble: bool = True,
                 bounds: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray: ...

def chebyshev_center(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]: ...

def hit_and_run(A: np.ndarray, b: np.ndarray, x0: np.ndarray, n_samples: int, *,
               burnin: int = 100, thin: int = 1, seed: int = 0) -> np.ndarray: ...

def sample_polytope(A: np.ndarray, b: np.ndarray, n_samples: int, *,
                   x0: np.ndarray | None = None, burnin: int = 100, thin: int = 1,
                   seed: int = 0, n_jobs: int = 1) -> np.ndarray: ...
```

## Specifiche
1. `sobol_points`: usa `scipy.stats.qmc.Sobol`; ritorna shape `(n, d)` in `[0,1]^d` (o bounds se forniti).
   Scalatura bounds: `lo + pts*(hi-lo)`.
2. `chebyshev_center`: risolve LP (scipy.optimize.linprog, HiGHS) massimizzando il raggio
   inscritto; ritorna `(centro, raggio)`. Errore chiaro se politopo vuoto.
3. `hit_and_run`: campiona uniformemente in `{A x <= b}` partendo da `x0` fattibile.
   - Direzione uniforme su sfera (normalizzata).
   - Calcolo λ_min/λ_max lungo la retta; campionamento λ uniforme.
   - burn-in e thinning.
   - Ritorna `(n_samples, d)`.
4. `sample_polytope`: se `x0 is None`, usa `chebyshev_center` come punto iniziale.
   - `n_jobs > 1`: suddividere i campioni tra worker (multiprocessing), chiudere il pool.
   - Deterministico per seed.
   - Nessun leak: usare context manager / `pool.close(); pool.join()`.
5. Float64 ovunque. Validare forme e fattibilità iniziale.

## Test richiesti (`tests/test_sobol_walk.py`)
- `sobol_points(16, 3)` shape e range [0,1].
- `chebyshev_center` su quadrato [-1,1]^2: centro ~0, raggio ~1.
- `hit_and_run` / `sample_polytope` su quadrato: tutti i punti soddisfano `A x <= b + 1e-9`.
- Determinismo: stesso seed => stesso output.
- `n_jobs=2` produce `n_samples` punti validi.
- Politopo vuoto: `chebyshev_center` solleva ValueError.

## Verifica
- `PYTHONPATH=src python -m pytest -q` passa (test esistenti + nuovi).
- Import: `from exactmpc.data import sobol_points, sample_polytope`.

## Note
- Non modificare core (`exact/`, `mpc/`, `interface/`).
- Usare solo numpy/scipy (già disponibili).
- Multiprocessing: preferire `multiprocessing.get_context("spawn")` per portabilità.
