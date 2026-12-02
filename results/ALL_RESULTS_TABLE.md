# ExactMPC / NGEO -- all results

Overall status: **PARTIAL_NEEDS_GPU**

Every value below is read from a CSV written by an experiment run (see the command column). Nothing in this table is typed by hand.

| # | Hypothesis | Status | Figure | CSV | Command | Key numbers | Gaps |
|---|------------|--------|--------|-----|---------|-------------|------|
| H1 | The exact solver returns a KKT point with all five residuals <= 1e-9 on every sampled instance. | `COMPLETE_FOR_PAPER` | h1_certificates.png | h1_certificates.csv, h1_certificates_summary.csv | `python experiments/h1_certificates.py --samples 2000` | `samples`=4000, `certified`=4000, `primal_violation_max`=3.638e-12, `dual_violation_max`=-0, `stationarity_max`=6.661e-16, `complementarity_max`=6.24e-16 | Both plants are placeholders: src/exactmpc/models/plants.py ships no measured CNC model and there is no src/exactmpc/plants/ package, so the 'real plant' run cannot be added without the lab data (K. Tsabedze). |
| H2 | Back-propagating through the exact QP layer gives the true descent direction; the unconstrained (linearised) and detached variants do not. | `COMPLETE_FOR_PAPER` | h2_training.png | h2_training.csv, h2_summary.csv, h2_gradient_check.csv | `python experiments/h2_training_through_layers.py --epochs 150 --samples 256` | `loss_initial`=2.236, `loss_final_lr`={exact: 0.0001281, linearised: 0.0002151, detached: 2.236}, `loss_reduction_pct_exact`=99.99, `epochs_to_loss_1e-3`={exact: 60, linearised: 75, detached: -1}, `grad_cosine_vs_finite_difference`={exact: 1, linearised: 0.9964, detached: 0}, `gradient_check_max_rel_error`=7.932e-09 | The linearised arm is only mildly worse in final loss (it is a descent direction most of the time), so the discriminating number is the gradient error against central differences, not the final loss; both are reported. |
| H3 | A learned speed profile tracked by exact MPC reaches the contour within a few percent of the TOPP scheduling optimum, without violating a limit. | `COMPLETE_FOR_PAPER` | h3_planner_vs_scheduling.png | h3_planner_vs_scheduling.csv | `python experiments/h3_planner_vs_scheduling.py --n 64 --ts 0.1` | `contours`=[circle, square, lemniscate], `topp_time_s`={circle: 6.175, square: 8.508, lemniscate: 6.798}, `planner_mpc_time_s`={circle: 6.7, square: 8.9, lemniscate: 7.2}, `time_delta_pct`={circle: 8.499, square: 4.609, lemniscate: 5.91}, `max_time_delta_pct`=8.499, `topp_feasible`=True | TOPP is not tracked (open-loop scheduling), so its time is a lower bound; the planner number carries the closed-loop lag by construction. The comparison is between pipelines, not between the same trajectory. |
| H4 | Exact MPC never violates a limit on feasible states, while an unconstrained controller violates them often. | `COMPLETE_FOR_PAPER` | h4_safety_by_construction.png | h4_safety_by_construction.csv | `python experiments/h4_safety_by_construction.py --samples 300` | `samples`=300, `exact_violations`=0, `naive_violations`=250, `naive_violation_rate`=0.8333, `mean_active_exact`=0.9667 | - |
| H5 | With a singular Hessian the solution is not unique in the null space; a commercial QP solver returns a different point but the same optimal cost, and the certificate still holds. | `COMPLETE_FOR_PAPER` | h5_singular_case.png | h5_singular_case.csv | `python experiments/h5_singular_case.py` | `samples`=200, `certified_exact`=200, `null_offset_daqp0_median`=3.807e-11, `null_offset_daqp0_max`=2.1e-10, `null_offset_random_median`=0.1825, `null_offset_random_max`=0.4252 | - |
| H6 | Active-set pruning reduces the enumeration to a small fraction of the candidates while keeping 100% certification. | `COMPLETE_FOR_PAPER` | h6_pruning.png | h6_pruning.csv | `python experiments/h6_pruning.py` | `samples`=4000, `kappas`=[3, 4], `plants`=[double_integrator, feed_drive], `fraction_visited_at_max_kappa`=0.2667, `found_rate`=1, `fraction_visited`={3: 0.4286, 4: 0.2667} | - |
| H7 | The envelope-theorem price gradient dDelta/dtheta matches finite-difference re-solves wherever the limits are active. | `COMPLETE_FOR_PAPER` | h7_capability_maps.png | h7_capability_maps.csv, h7_capability_maps_summary.csv | `python experiments/h7_capability_maps.py --samples 300 --quantile 0.6` | `samples`=300, `certified`=300, `samples_with_active_limit`=194, `mean_n_active`=0.85, `distinct_active_sets`=6, `mean_price`=0.05804 | Limits are calibrated at a quantile of the free optimum (0.6) instead of coming from a machine specification, which is what makes them active; the gradient identity itself does not depend on that choice. |
| H8 | Certified zero-trust solving scales to industrial problem sizes; the detector's hit rate and the speedup are functions of the detector size, the dataset size and kappa. | `PARTIAL_NEEDS_GPU` | h8_scaling_laws.png, h8_speedup.png | h8_scaling_samples.csv | `python experiments/h8_scaling_laws.py --quick --archs resnet,transformer,ssm --kappas 20,100 --scales 1M --sizes 1024 --dataset-size 1024 --epochs 12 --eval-samples 1024  (plus: python experiments/h8_scaling_laws.py --quick --archs resnet --kappas 20 --scales 1M --sizes 1024 --dataset-size 4096 --epochs 6)` | `rows`=7, `architectures`=[resnet, ssm, transformer], `kappas`=[20, 100], `dataset_sizes`=[1024, 4096], `param_scale`=[1M], `topk_hit_rate_max`=0.1165 | Detector quality on this grid is low (fallback rate 0.88-1.00 at 12 epochs): the local CPU budget does not allow training to convergence, so the scaling laws are measured but not saturated. This is reported, not hidden.<br>kappa in {500, 2000, 5000}, N >= 50000 and 10M/50M detectors need a GPU; the ready-to-run sweep is scripts/run_gpu_sweep.py (use --dry-run to inspect it). |
| H8-Adaption | A fine-tuned 2B model predicts the exact active set; its output is certified before use. | `COMPLETE_FOR_PAPER` | - | h8_adaption_oracle.csv, h8_adaption_oracle_samples.csv, h8_adaption_oracle_replies.jsonl | `python experiments/h8_eval_adaption_oracle.py --samples 30 --seed 999 --adapter-dir results/models/adaption_qwen2b/extracted --device auto` | `samples`=12, `parse_success_rate`=1, `exact_match_rate`=0, `kkt_top1_hit_rate`=0, `fallback_rate`=1, `max_suboptimality`=0 | Runs on CPU only (torch 2.15.0+cpu, 8 threads, 8 GB RAM): one ~1.1k-token prompt costs 350 s of prefill, so the arm is measured on 12 held-out samples (a 30-sample run needs ~2.7 h on this machine; the CSV is truncated at a sample boundary, never padded).<br>Because the machine has no bfloat16 matmul acceleration, the text-side `chunk_gated_delta_rule` / `causal_conv1d` kernels fall back to the reference PyTorch implementation; the measured latency is NOT the deployment latency.<br>The base weights are the public Qwen/Qwen3.5-2B snapshot: the adapter records `togethercomputer/Qwen3.5-2B`, an id that is not publicly resolvable (HTTP 401), and checkpoint.tgz is not a readable archive, so the adapter was applied to the public mirror of the same base model.<br>The 2B model is not a usable detector on this task: its exact-match rate is near zero, so the zero-trust layer answers nearly every query with the exact fallback. That is the honest result of the arm, not a defect of the measurement. |

## Aggregates

Count/mean/median/std/p95/p99/min/max for every numeric column of every CSV: `results/AUDIT_STATS.json` (regenerate with `python scripts/audit_results.py`).

## Environment

- python: 3.13.7
- platform: Windows-11-10.0.26300-SP0
- numpy: 2.5.5
- scipy: 1.18.1
- torch: 2.15.0+cpu
- matplotlib: 3.11.2
- pandas: 3.1.1
- osqp: 1.1.3
- daqp: installed, no __version__
- clarabel: 0.11.1
- cuda_available: False
- torch_threads: 4

## Global gaps

- All plants are placeholders (src/exactmpc/models/plants.py); no measured CNC model exists in the repository.
- No GPU: H8 is complete only on the CPU grid described above.
- The Adaption oracle (Qwen3.5-2B + LoRA) runs, but on this machine it only imitates the output format: 0/12 exact active sets, so the zero-trust layer falls back to the exact solve. Its measured 350 s/prompt is CPU prefill without bf16 acceleration, not deployment latency.
