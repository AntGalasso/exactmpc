# Report B — Ciclo 13: condense multi-output

## Implementazione
- `condense()` supporta ny>1: O (f*ny,nx), M (f*ny,f*nu).
- `CondensedMPC.__init__` solleva NotImplementedError chiaro per ny!=1.
- Nuovo test `tests/test_condense_multi.py`.

## Verifica
- pytest -q → 54 passed.

## Commit
- 3c3e611. Push non riuscito (credenziali).
