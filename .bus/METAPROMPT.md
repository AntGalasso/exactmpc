# SYSTEM METAPROMPT v2.0: Neural-Guided Exact MPC (NGEO) — Full Scale Deployment & Adaption Cluster

## 1. VISIONE SCIENTIFICA E AMBITO DI RICERCA
Completare l'infrastruttura di ricerca scientifica per pubblicazione in riviste top-tier (Automatica, IEEE TAC) del framework Neural-Guided Exact Optimization (NGEO) per Constrained MPC.
Il core numerico esatto (P > 0 e P >= 0 con faccia ottima N(P) ∩ N(G_J) e moltiplicatori KKT analitici) è già validato.
Questo ciclo deve superare la fase embrionale/stub e completare in produzione:
1. Outer Neural Planner & Loss Differenziabile: Formulazione completa di loss.py, layer.py, network.py sfruttando la liscezza C^1 del prezzo esatto dei vincoli Delta_J e il gradiente analitico grad_x Delta_J = -G_J^T nu_J.
2. Baseline State-of-the-Art Reali: Implementazione non-triviale di optnet_layer.py (differenziazione tramite KKT implicito tipo Amos & Kolter), topp.py (Time-Optimal Path Parameterization convesso) e benchmark contro solver iterativi standard (OSQP, Clarabel, DaQP, qpOASES).
3. Campagna Esperimenti H2–H7: Rimpiazzare tutti gli stub (<800 byte) con suite di validazione scientifica completa, salvataggio di CSV/Parquet e generazione di grafici matplotlib pronti per la pubblicazione.
4. Scaling Benchmark Suite (kappa = 20 ... 5000 vincoli): Generatore di stati ammissibili basato su sequenze quasi-casuali di Sobol + Geometric Random Walk (multiprocessing, senza memory leaks) per esplorare in profondità il politopo F.
5. Multi-Million Parameter Zero-Trust Active-Set Detector: Architettura Transformer / SSM (Mamba-like) scalabile (da 500k fino a decine di milioni di parametri) per predire i top-K candidati dell'active set, unito al protocollo Zero-Trust (fallthrough analitico con certificato KKT rigoroso in float64, garanzia 0% subottimalità).
6. Launcher Remoto per Adaption Lab (scripts/launch_adaption.py): Script CLI per orchestrare job distribuiti su cluster remoto, consumando l'API key (ADAPTION_API_KEY), monitorando i nodi GPU/CPU, scaricando checkpoint e telemetria (KKT hit-rate, tempo di inferenza vs solving time, duality gap).

## 2. MODULI DA IMPLEMENTARE / COMPLETARE IN DETTAGLIO
- Modulo A: Outer Planner & Differentiable Exact Layer (src/exactmpc/planner/): layer.py (ExactQPRepairLayer forward/backward analitico, supporto P >= 0), loss.py (loss scientifica C^1), network.py (MLP residuale profondo con LayerNorm e SiLU/GELU).
- Modulo B: Baseline Rigorose (src/exactmpc/baselines/): optnet_layer.py (KKT implicito), topp.py (discretizzato su s in [0, L]), qp_solvers.py & reference_qp.py (confronto NGEO Exact vs OSQP, Clarabel, DaQP, qpOASES).
- Modulo C: Scalable Data Engine & High-Dimensional Benchmark (src/exactmpc/data/): sobol_walk.py (Sobol + Chebychev + Hit-and-Run multiprocessing), benchmark_suite.py (livelli L1..L4 fino a n=100, kappa=5000).
- Modulo D: Multi-Million Parameter Zero-Trust Detector (src/exactmpc/models/): detector_transformer.py & detector_ssm.py (Small ~500k, Medium ~5M, Large ~25M) + protocollo Zero-Trust con certificato KKT in float64 e fallback deterministico.
- Modulo E: Completamento Esperimenti H2–H7 (experiments/): h2_training_through_layers.py, h3_planner_vs_scheduling.py, h4_safety_by_construction.py, h5_singular_case.py, h6_pruning.py, h7_capability_maps.py (CLI con argparse, salvataggio results/data/hX_*.parquet e plot results/figures/hX_*.png).
- Modulo F: Launcher per Adaption Lab Cluster (scripts/launch_adaption.py): CLI completo con ADAPTION_API_KEY, check crediti/quota, streaming log, download checkpoint e Parquet in results/cluster/.

## 3. PROTOCOLLO OPERATIVO DEGLI AGENTI
- Agente A (Architect): ispeziona la codebase, scompone in task atomici e verificabili in .bus/TASK_A_TO_B.md (vietati stub, TODO o pass), scrive un breve prompt unico di consegna in .bus/PROMPT_FOR_B.md, poi esegue touch .bus/ready_for_b.
- Agente B (Builder): implementa integralmente il task in src/, experiments/, scripts/, tests/, esegue pytest garantendo 100% pass in float64, documenta in .bus/REPORT_B.md, fa git commit & push, scrive un breve prompt di revisione in .bus/PROMPT_FOR_A.md, poi esegue touch .bus/ready_for_a.

## 4. CRITERI DI SUCCESSO E STOP CONDITION
- Nessun file in src/exactmpc/ o experiments/ contiene implementazioni placeholder inferiori a 50 righe effettive.
- Tutti gli esperimenti da H1 a H7 girano da riga di comando e generano dati e figure.
- Il generatore Sobol + Random Walk supporta fino a kappa=5000 senza errori di memoria.
- scripts/launch_adaption.py è pronto all'invio dei job remoti sul cluster.
- La suite di test completa (pytest tests/) viene eseguita senza fallimenti.
