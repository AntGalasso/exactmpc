# TASK A -> B (Ciclo 1)

## Ruolo e vincoli
Agente B (Builder): implementa integralmente questo task in `src/`, `experiments/`, `tests/`.
Non modificare altri moduli core se non strettamente necessario. Nessun stub, TODO o `pass`.
Esegui `pytest` garantendo 100% pass in float64. Documenta in `.bus/REPORT_B.md`,
fa git commit & push, scrive `.bus/PROMPT_FOR_A.md`, poi `touch .bus/ready_for_a`.

## Obiettivo
Sostituire lo stub `experiments/h6_pruning.py` con un esperimento CLI completo e riproducibile
che misura l'efficienza del pruning sonoro (`exact.pruning`) rispetto all'enumerazione completa,
su impianti con Hessiana positiva definita, e genera dati + figura (ipotesi H6).

## File da modificare / creare
- `experiments/h6_pruning.py` (rimpiazza stub)
- (opzionale, consigliato) `src/exactmpc/exact/__init__.py`: esportare `solve_exact_pruned_batch`
- Nessun altro file core.

## Specifiche funzionali
1. CLI con `argparse`:
   - `--samples` (int, default 2000)
   - `--seed` (int, default 0)
   - `--plants` (choices: `feed_drive`, `double_integrator`; default entrambi)
   - `--outdir` (str, default `results`)
   - `--chunk` (int, default 256)
   - `--no-plot` (flag)
2. Per ogni pianta selezionata costruire un `CondensedMPC` con `P > 0` (w3 > 0) e un numero di vincoli
   kappa <= 6, senza vincoli dipendenti dal riferimento (band) per mantenere fattibilità.
   - `double_integrator`: f=6, Limits(u_max=2.0, u_steps=(0,), z_hi=1.0, z_steps=(3,6)).
   - `feed_drive`: f=20, w3 calibrato come in H1, Limits(u_max, u_steps=(0,), z_hi, z_steps=(f,)).
3. Campionamento stati:
   - `x` shape `(nx, N)`, `r` shape `(f, N)`; theta via `mpc.theta(x, r)`.
   - Segnali piccoli (ordine 1e-2 per feed_drive; 0.1 per double_integrator) per avere istanze fattibili.
   - Processare in chunk di `--chunk` campioni per evitare picchi di memoria.
4. Per ogni chunk:
   - `q, h = mpc.qh(theta_chunk)`
   - `u, nu, active, visited, total = solve_exact_pruned_batch(mpc.P, q, mpc.G, h)`
   - Calcolare `found = ~np.isnan(u[0])` (o equivalente), `n_active = active.sum(axis=0)`.
   - Salvare righe con colonne:
     `plant, seed, sample_idx, kappa, visited, total, fraction, found, n_active`.
5. Output dati:
   - Creare `results/data/` se assente.
   - Scrivere `results/data/h6_pruning.csv` (header incluso) in float64/int.
   - Se `pyarrow` disponibile, scrivere anche `results/data/h6_pruning.parquet` (opzionale, non bloccante).
6. Output figura:
   - Se non `--no-plot` e matplotlib disponibile, creare `results/figures/h6_pruning.png`
     con istogramma della frazione `visited/total` per pianta (subplot o overlay con legenda).
   - Se matplotlib non disponibile, stampare warning e continuare (exit 0).
7. Stampa a stdout un riepilogo per pianta:
   - campioni totali, fattibili (found), kappa, visited medio, frazione media/mediana/max.
   - Verdetto H6: `KILL` se frazione media > 0.5 altrimenti `SUPPORT`.
8. Determinismo: stesso `--seed` => stesso CSV (a meno dell'ordine delle righe, che deve essere deterministico).
9. Nessun `pass`, `TODO`, stub. Gestire errori di import opzionali (matplotlib/pyarrow) con messaggi chiari.

## Verifica
- `PYTHONPATH=src python experiments/h6_pruning.py --samples 500 --seed 0` termina con exit 0
  e crea `results/data/h6_pruning.csv` e `results/figures/h6_pruning.png`.
- `PYTHONPATH=src python -m pytest -q` passa (25 test esistenti; nessuna regressione).
- Controllo manuale: `visited <= total` per ogni riga; frazione in [0,1].

## Note
- Il pruning vale solo per `P > 0`; non usare `ExactSingularQP`.
- `solve_exact_pruned_batch` va importato da `exactmpc.exact.pruning`.
- Non modificare il core numerico.
