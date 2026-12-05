# ExactMPC: Zero-Trust Active-Set Detection & KKT Certification for Parametric Quadratic Programming

**ExactMPC** is a framework for accelerating **parametric Quadratic Programming (pQP)** in **Model Predictive Control (MPC)** via neural active-set detection paired with **post-hoc exact Karush–Kuhn–Tucker (KKT) certification** (*Zero-Trust*) and **deterministic fallback** to classical exact QP solvers.

The core motivation stems from a practical bottleneck in real-time optimal control:
- Standard QP solvers (such as OSQP, DAQP, Clarabel, or active-set / interior-point methods) spend most of their runtime searching combinatorially over candidate constraint subsets to identify the optimal active set $\mathcal{W}^*(\theta)$.
- A neural network trained to predict control inputs $u^*(\theta)$ or active sets $\mathcal{W}^*(\theta)$ directly can run rapidly at inference time, but **provides no formal guarantees** on primal/dual feasibility or global optimality—especially out of distribution or at high constraint counts.
- **ExactMPC** enforces a **Zero-Trust** design: the neural model proposes an ordered beam of combinatorial active-set candidates (**Top-$K$**), but **no prediction is trusted blindly**. Every candidate is checked against exact **KKT** conditions; if no candidate in the beam passes certification, execution deterministically falls back to an exact solver.

---

## 1. Conceptual Architecture & Zero-Trust Pipeline

At each control step, given parameter vector $\theta$, consider the parametric quadratic program:

$$\min_{u} \; \frac{1}{2} u^T P u + q(\theta)^T u \quad \text{s.t.} \quad G u \le h(\theta)$$

where:
- $P \succeq 0$ is the quadratic cost matrix,
- $q(\theta)$ and $h(\theta)$ are parameterized by $\theta$,
- $\kappa$ denotes the constraint count / detector output dimension.

### Four-Stage Execution Flow
1. **Constraint Feature Construction (`ConstraintFeatureBuilder`):** builds per-constraint input features from the QP instance $(P, G)$ and parameter-dependent vectors $(q(\theta), h(\theta))$.
2. **Logit Prediction & Top-$K$ Beam Generation:** a neural detector (`resnet`, `transformer`, or `ssm`) outputs per-constraint logits, from which up to $K$ active-set candidates are ranked (`topk`, set to `8` in the current sweep).
3. **Exact KKT Certification:** candidates are verified for primal feasibility, non-negativity of active dual multipliers, and KKT stationarity/complementarity within tight numerical tolerances.
4. **Deterministic Fallback:** if a candidate passes KKT certification, it is returned with machine-precision optimality ($\sim 10^{-13}\text{–}10^{-11}$). Otherwise (`zt_fallback_rate`), control falls back to a reference exact solver, preserving safety and exactness.

---

## 2. Experimental Evolution & Systems Engineering (2× Tesla T4)

During the experimental campaign on **Kaggle (2× NVIDIA Tesla T4)**, several critical bottlenecks affecting **throughput**, **training stability**, and **result aggregation** were identified and resolved.

### 2.1 From Disk Streaming to RAM Feature Caching (`FeatureDataset`)
- **Initial bottleneck:** `FeatureDataset.__getitem__` read sharded samples from disk and recomputed constraint features via `ConstraintFeatureBuilder.build(...)` on every epoch using a single worker (`num_workers=0`), leaving GPUs underutilized and pushing epoch times to **25–40 seconds**.
- **Fix:** preloaded `train` and `val` splits into **RAM** with a tensor cache file (`_feat_cache_<split>_<n>.pt`) and `pin_memory=True` when CUDA is available.
- **Impact:** epoch durations on $\kappa=20$ and $\kappa=100$ dropped to **`0.6–3.0 s`** (up to $\sim 30\times$ faster than early slow phases), making multi-architecture and multi-scale sweeps practical.

### 2.2 Mixed Precision (`fp16` + `GradScaler`) & Disjoint Dual-GPU Execution
- **Tesla T4** GPUs do not natively accelerate `bf16` like newer architectures, so runs were configured with **`fp16`** autocasting and `torch.amp.GradScaler("cuda", enabled=...)` to keep gradient updates numerically stable.
- To utilize both T4 GPUs concurrently without port collisions or resource contention, the sweep was split across two parallel scripts (`CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`) invoked via `torch.distributed.run --standalone`.

### 2.3 Hard-Negative Mining (DAgger) & Best-Checkpoint Restoration (`best_state`)
- **Failure mode in early mining tests:** concatenating the entire hard-negative buffer onto every mini-batch inflated effective batch size (causing multi-second slowdowns per epoch and OOM risk), while assigning placeholder `slack` and `nu` values could push `val_f1` down toward `0.0000` in later epochs. In addition, final Zero-Trust evaluation ran on the last epoch weights rather than the best validation checkpoint.
- **Fix:**
  - capped the hard-negative buffer at **512** samples;
  - subsampled at most `1/8` of the batch size (minimum `4`) per training step;
  - tracked `best_state` in memory whenever `val_f1` improved and reloaded those weights prior to `evaluate_zero_trust`.

### 2.4 Device Alignment in `detector.py` & Resilient Sweep CSV Writing
- In `detector.py`, input tensor `x` is explicitly moved to the model's device and dtype (`_p0 = next(model.parameters())`) and brought back to CPU for evaluation/certification.
- In `run_gpu_sweep.py`, `sweep_summary.csv` writing was updated to take the union of keys (`all_fields` with `extrasaction="ignore"`), preventing a single failed run (e.g., due to OOM) from crashing summary serialization for completed runs.

---

## 3. Prior Results Trajectory & Baseline Progression

Before the multi-scale 2× T4 sweep, preliminary runs and high-dimensional probes established key reference points:

- **Initial CPU baseline:** high fallback rate (**88%–100%**), `Top-K hit rate` around **11.6%**, and `p50` latencies around **5.0–10.0 ms**.
- **GPU smoke test (`ResNet 1M`, $\kappa=20$, 10 epochs):** `zt_fallback_rate` dropped to **69.5%**, `zt_topk_hit_rate` rose to **30.5%**, `p50` latency reached **2.63 ms**, and max KKT suboptimality was **`2.37e-13`**.
- **Extended GPU run (`ResNet 100K`, $\kappa=20$, 30 epochs):** `zt_topk_hit_rate` reached **35.2%**, `zt_fallback_rate` was **64.8%**, and `p50` latency was **2.02 ms**.
- **High-scale probe ($\kappa=5000$, $n=60$, horizon $320$, 256 certified QPs):** dataset generation took **6.6 s**, KKT certification held at **`4.31e-12`** suboptimality, and reference solver latency was around **45.8 ms**.

---

## 4. H8 Scaling Laws Sweep: Analysis of the 29 Completed Runs

The **H8** sweep evaluates active-set detection across four axes:
1. **Constraint count ($\kappa$):** `20`, `100`, `500`, `2000`, `5000`
2. **Architecture:** `resnet`, `transformer`, `ssm`
3. **Parameter scale:** `100K`, `1M`, `10M`
4. **Dataset size:** `2048`, `8192`, `16384` (reduced to `4096` for $\kappa=5000$)

Out of **31 planned runs**, **29 runs completed** and wrote `summary.csv`. The remaining 2 runs at $\kappa=5000$ did not finish because `xxl-k5000-resnet-10M-n4096` hit a **CUDA Out of Memory** error (`Tried to allocate 978.00 MiB`), and GPU1's script (`set -e`) exited before launching `xxl-k5000-transformer-10M-n4096`.

### 4.1 Full Summary Table of the 29 Completed Runs

| `run_id` | $\kappa$ | Arch | Scale | `best_f1` | `top1` | `topk` | `fallb` | `p50ms` | `subopt` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny-k20-resnet-100K-n16384` | 20 | `resnet` | `100K` | 0.611 | 0.082 | 0.211 | 0.789 | 2.38 | `2.37e-13` |
| `tiny-k20-resnet-1M-n2048` | 20 | `resnet` | `1M` | 0.620 | 0.090 | 0.250 | 0.750 | 2.52 | `2.37e-13` |
| `tiny-k20-resnet-1M-n8192` | 20 | `resnet` | `1M` | 0.620 | 0.090 | 0.250 | 0.750 | 2.48 | `2.37e-13` |
| `tiny-k20-resnet-1M-n16384` | 20 | `resnet` | `1M` | 0.620 | 0.090 | 0.250 | 0.750 | 2.48 | `2.37e-13` |
| `tiny-k20-resnet-10M-n16384` | 20 | `resnet` | `10M` | 0.621 | 0.078 | 0.223 | 0.777 | 2.45 | `2.37e-13` |
| `tiny-k20-transformer-1M-n16384` | 20 | `transformer` | `1M` | 0.454 | 0.023 | 0.066 | 0.934 | 3.38 | `2.37e-13` |
| `tiny-k20-transformer-10M-n16384` | 20 | `transformer` | `10M` | 0.464 | 0.031 | 0.070 | 0.930 | 4.70 | `2.37e-13` |
| `tiny-k20-ssm-1M-n16384` | 20 | `ssm` | `1M` | 0.433 | 0.008 | 0.055 | 0.945 | 5.33 | `2.37e-13` |
| `tiny-k20-ssm-10M-n16384` | 20 | `ssm` | `10M` | 0.410 | 0.016 | 0.055 | 0.945 | 9.00 | `2.37e-13` |
| `medium-k100-resnet-100K-n16384` | 100 | `resnet` | `100K` | 0.502 | 0.004 | 0.016 | 0.984 | 3.60 | `2.39e-13` |
| `medium-k100-resnet-1M-n2048` | 100 | `resnet` | `1M` | 0.506 | 0.004 | 0.016 | 0.984 | 3.35 | `2.39e-13` |
| `medium-k100-resnet-1M-n8192` | 100 | `resnet` | `1M` | 0.506 | 0.004 | 0.016 | 0.984 | 3.41 | `2.39e-13` |
| `medium-k100-resnet-1M-n16384` | 100 | `resnet` | `1M` | 0.506 | 0.004 | 0.016 | 0.984 | 3.42 | `2.39e-13` |
| `medium-k100-resnet-10M-n16384` | 100 | `resnet` | `10M` | 0.505 | 0.004 | 0.016 | 0.984 | 3.76 | `2.39e-13` |
| `medium-k100-transformer-1M-n16384` | 100 | `transformer` | `1M` | 0.364 | 0.000 | 0.000 | 1.000 | 4.20 | `2.39e-13` |
| `medium-k100-transformer-10M-n16384` | 100 | `transformer` | `10M` | 0.373 | 0.000 | 0.000 | 1.000 | 5.63 | `2.39e-13` |
| `medium-k100-ssm-1M-n16384` | 100 | `ssm` | `1M` | 0.387 | 0.000 | 0.000 | 1.000 | 9.08 | `2.39e-13` |
| `medium-k100-ssm-10M-n16384` | 100 | `ssm` | `10M` | 0.351 | 0.000 | 0.000 | 1.000 | 15.16 | `2.39e-13` |
| `large-k500-resnet-1M-n16384` | 500 | `resnet` | `1M` | 0.426 | 0.000 | 0.000 | 1.000 | 4.35 | `6.31e-13` |
| `large-k500-resnet-10M-n16384` | 500 | `resnet` | `10M` | 0.429 | 0.000 | 0.000 | 1.000 | 6.22 | `6.31e-13` |
| `large-k500-transformer-1M-n16384` | 500 | `transformer` | `1M` | 0.303 | 0.000 | 0.000 | 1.000 | 5.20 | `6.31e-13` |
| `large-k500-transformer-10M-n16384` | 500 | `transformer` | `10M` | 0.289 | 0.000 | 0.000 | 1.000 | 6.31 | `6.31e-13` |
| `large-k500-ssm-1M-n16384` | 500 | `ssm` | `1M` | 0.290 | 0.000 | 0.000 | 1.000 | 21.62 | `6.31e-13` |
| `large-k500-ssm-10M-n16384` | 500 | `ssm` | `10M` | 0.291 | 0.000 | 0.000 | 1.000 | 39.64 | `6.31e-13` |
| `xl-k2000-resnet-1M-n8192` | 2000 | `resnet` | `1M` | 0.405 | 0.000 | 0.000 | 1.000 | 9.76 | `8.68e-12` |
| `xl-k2000-resnet-10M-n8192` | 2000 | `resnet` | `10M` | 0.406 | 0.000 | 0.000 | 1.000 | 17.68 | `8.68e-12` |
| `xl-k2000-transformer-1M-n8192` | 2000 | `transformer` | `1M` | 0.269 | 0.000 | 0.000 | 1.000 | 9.41 | `8.68e-12` |
| `xl-k2000-transformer-10M-n8192` | 2000 | `transformer` | `10M` | 0.258 | 0.000 | 0.000 | 1.000 | 11.13 | `8.68e-12` |
| `xxl-k5000-resnet-1M-n4096` | 5000 | `resnet` | `1M` | 0.399 | 0.000 | 0.000 | 1.000 | 41.07 | `4.31e-12` |

### 4.2 Key Takeaways Across the 29 Runs

1. **Consistent advantage of `resnet` over `transformer` and `ssm`:**
   - Across matching $\kappa$ and scale settings, `resnet` achieves the highest `best_f1` (e.g., at $\kappa=20$, `1M`, `n=16384`: `0.620` for `resnet` vs. `0.454` for `transformer` and `0.433` for `ssm`; at $\kappa=500$, `1M`: `0.426` vs. `0.303` and `0.290`; at $\kappa=2000$, `1M`: `0.405` vs. `0.269`).
   - It is also the only architecture achieving `zt_topk_hit_rate > 0` at $\kappa=100$ (`0.016`, `fallb = 0.984` vs. `1.000` for `transformer` and `ssm`), while reaching `topk = 0.250` and `top1 = 0.090` (`fallb = 0.750`) at $\kappa=20$ (`1M`).
   - In median latency (`zt_latency_ms_p50`), `resnet` outperforms `ssm` across every tested regime (e.g., at $\kappa=500$, `1M`: `4.35 ms` vs. `21.62 ms`; `10M`: `6.22 ms` vs. `39.64 ms`) and stays faster than or competitive with `transformer`.

2. **Gap between per-constraint `best_f1` and combinatorial `zt_topk_hit_rate` as $\kappa$ grows:**
   - Per-constraint `best_f1` degrades gradually as $\kappa$ increases: for `resnet` (`1M`), it moves from `0.620` ($\kappa=20$) to `0.506` ($\kappa=100$), `0.426` ($\kappa=500$), `0.405` ($\kappa=2000$), and `0.399` ($\kappa=5000$).
   - By contrast, hitting the **exact full active set** within `topk=8` certifiable candidates drops sharply: `0.250` at $\kappa=20$, `0.016` at $\kappa=100$, and `0.000` for $\kappa \in \{500, 2000, 5000\}$.
   - **Methodological takeaway:** a per-constraint $F_1$ of `0.40–0.62` does not translate into high exact combinatorial hit rates at large $\kappa$ under a narrow beam (`topk=8`). Without KKT certification, unverified neural predictions would suffer undetected active-set mismatches; with Zero-Trust certification, maximum suboptimality stays between `2.37e-13` and `8.68e-12` across all 29 runs.

3. **Plateau across dataset sizes (`2048`, `8192`, `16384`) and model scales (`100K`, `1M`, `10M`) in the tested setup:**
   - On `tiny-k20-resnet-1M` and `medium-k100-resnet-1M`, varying dataset size across `2048`, `8192`, and `16384` yields virtually identical metrics (`0.620` / `topk=0.250` / `fallb=0.750` at $\kappa=20$; `0.506` / `topk=0.016` / `fallb=0.984` at $\kappa=100$).
   - Scaling from `100K` to `1M` and `10M` shows only minor changes or plateaus under fixed training schedules, while median inference latency increases with $\kappa$ and model size (up to `41.07 ms` on `xxl-k5000-resnet-1M-n4096`).

---

## 5. Generated Artifacts, Known Limitations & Next Steps

### Artifacts & Aggregation Status
- Running `experiments/h8_scaling_laws.py` produced `results/data/h8_scaling_samples.csv` and `results/tables/h8_scaling_summary.tex`, and `/kaggle/working/h8_kaggle_results.tar.gz` was packaged.
- Figure generation in `scripts/make_figures.py` exited with `KeyError: 'osqp_p50_ms'` because `osqp_p50_ms` was absent from the aggregated rows in that step.

### Known Limitations & Follow-Up Work
1. **Complete the two remaining $\kappa=5000$, `10M` runs:** re-run `xxl-k5000-resnet-10M-n4096` and `xxl-k5000-transformer-10M-n4096` with a smaller `batch-size` (e.g., `16`) to stay within Tesla T4 VRAM.
2. **Fix `make_figures.py` key handling & solver benchmark fields:** guard missing `osqp_p50_ms` keys (or populate reference solver latency metrics) so `h8_scaling_laws.png` and comparative tables render cleanly.
3. **Wider Top-$K$ beams & closed-loop MPC persistence:** test larger `topk` values (`16`, `32`, `64`) at higher $\kappa$ and evaluate on sequential closed-loop MPC trajectories where active-set persistence across consecutive steps can lower fallback rates.
