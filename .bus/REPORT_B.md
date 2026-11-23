# Report B — H7 capability maps (Ciclo 4)

## Implementazione
- `experiments/h7_capability_maps.py`: sostituito stub con CLI completo.
- Argomenti: `--samples`, `--seed`, `--plant`, `--outdir`, `--eps`, `--no-plot`.
- Usa `CondensedMPC` (P>0), `ExactQP`, `price_gradient` da `exactmpc.exact.price`.
- Finite difference per ogni dimensione theta; vincolo limitante = attivo con moltiplicatore max.
- Output CSV `results/data/h7_capability_maps.csv`, figura opzionale.

## Verifica
- `PYTHONPATH=src python experiments/h7_capability_maps.py --samples 200 --seed 0` → exit 0.
- Risultati (double_integrator, 200 campioni): found=200/200, errore gradiente medio=4.435e-15, mediano=0.0, max=3.571e-13 → SUPPORT.
- Determinismo verificato (CSV identico).
- `PYTHONPATH=src python -m pytest -q` → 35 passed.

## Commit
- `b4df478` on main.
