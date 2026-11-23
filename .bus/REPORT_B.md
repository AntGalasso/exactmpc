# Report B — H6 pruning experiment (Ciclo 1)

## Commit
- `1abc38c` on main

## Implementazione
- `experiments/h6_pruning.py`: sostituito stub con CLI completo (argparse, chunking, CSV, figura opzionale, riepilogo H6).
- `src/exactmpc/exact/__init__.py`: esportato `solve_exact_pruned_batch`.
- Import da `exactmpc.exact.pruning` (come richiesto).

## Comandi eseguiti
- `PYTHONPATH=src python experiments/h6_pruning.py --samples 500 --seed 0` -> exit 0, crea `results/data/h6_pruning.csv` e `results/figures/h6_pruning.png`.
- `PYTHONPATH=src python -m pytest -q` -> 25 passed, 0 failed.
- Controllo manuale: `visited <= total` per tutte le 1000 righe; frazione in [0,1].

## Parametri run di verifica
- samples=500, seed=0, plants=[feed_drive, double_integrator], chunk=256.

## Risultati (500 campioni per pianta)
- feed_drive: found=500/500, kappa=3, visited_mean=3.742, frac_mean=0.5346, frac_median=0.4286, frac_max=0.8571 -> verdetto H6: KILL.
- double_integrator: found=500/500, kappa=4, visited_mean=4.010, frac_mean=0.2673, frac_median=0.2667, frac_max=0.3333 -> verdetto H6: SUPPORT.

## Determinismo
- Riesecuzione con stesso --seed produce CSV identico (diff vuoto).

## Note
- Hessian P > 0 (w3 > 0) per entrambe le piante; nessun uso di ExactSingularQP.
- Nessun stub/TODO/pass residuo.
- pyarrow non disponibile nell'ambiente: output parquet saltato (non bloccante).
- matplotlib disponibile: figura generata.
