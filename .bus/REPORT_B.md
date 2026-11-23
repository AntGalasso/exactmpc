# Report B — Ciclo 12: H3 TOPP baselines

## Implementazione
- Rimpiazzato stub `experiments/h3_planner_vs_scheduling.py` con CLI.
- Output CSV `results/data/h3_topp_baselines.csv`, figura `results/figures/h3_topp_baselines.png`.

## Verifica
- `python experiments/... --points 50` exit 0; CSV/figura creati.
- `pytest -q` → 52 passed.

## Risultati (50 pt, v_max=a_max=1)
- circle: 3.7150
- square: 4.4854
- lemniscate: 4.2034

## Commit
- `5e655dd` on main. Push non riuscito (credenziali).
