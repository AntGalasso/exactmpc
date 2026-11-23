# Report B — H4 safety by construction (revised) (Ciclo 10)

## Implementazione
- `experiments/h4_safety_by_construction.py`: campionamento regione fattibile F (qp_feasible), scale più ampie.
- Verdetto ora SUPPORT.

## Verifica
- Run `--samples 200 --seed 0`: exit 0, exact_violations=0, naive_violation_rate=0.8150 → SUPPORT.
- Determinismo verificato.
- `pytest -q` → 48 passed.

## Commit
- `981c85e` on main.
