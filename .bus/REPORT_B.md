# Report B — H4 safety by construction (Ciclo 9)

## Implementazione
- `experiments/h4_safety_by_construction.py`: sostituito stub con CLI.
- Guard set A0 via `no_limit_polyhedron` + `GuardSet`; campionamento dentro A0.
- ExactQP vs naive unconstrained; CSV e figura.

## Verifica
- Run `--samples 200 --seed 0`: exit 0, exact_violations=0, naive_violation_rate=0.0 → KILL (per spec: naive violations >0 richiesto per SUPPORT; qui 0 per costruzione).
- Determinismo verificato.
- `pytest -q` → 48 passed.

## Commit
- `f6e96e9` on main.
