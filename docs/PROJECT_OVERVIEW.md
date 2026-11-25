# IFD-PART2: Project Overview

**IFD-PART2** — Federated Learning Fraud Detection Research System

A research codebase implementing a **three-layer defense against Byzantine attacks in Federated Learning (FL)**. The system combines norm-based anomaly detection, spectral analysis, and temporal modeling to identify malicious clients, while providing adaptive aggregation and reputation management.

---

## 1. Problem Domain

- **Federated Learning (FL)**: Distributed ML where clients train locally and share model updates without sharing raw data.
- **Byzantine Attacks**: Malicious clients that submit corrupted model updates to poison the global model.
- **Defense Stack** — Three complementary layers:
  1. **Layer 1: Norm/Cosine Filtering** — Robust (median/MAD) z-score on L2 norms and cosine similarities of update deltas (Δw = w - w_prev).
  2. **Layer 2: Spectral LOO Anomaly Detection** — Leave-One-Out PCA reconstruction residuals, MAD-normalized.
  3. **Layer 3: Dual-Channel Temporal CUSUM** — Local trajectory + global consensus EMA with sigmoid scoring.
- **Adaptive Threshold Escalation** — EMA-based rejection-rate tracking that escalates thresholds under attack.
- **Reputation System** — EWMA with steady-state damping (R_SS = 0.85, fixed design constant).

---

## 2. Architecture at a Glance

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Client    │────▶│    Server        │────▶│  Global Model   │
│  (Local)    │     │  (CascadeRouter) │     │  (Updated)      │
└─────────────┘     └──────────────────┘     └─────────────────┘
       │                    │                        │
       ▼                    ▼                        ▼
  ┌─────────┐        ┌──────────────┐        ┌──────────────┐
  │  Data   │        │  Defense     │        │  Metrics     │
  │Partition│        │  Layers      │        │  & Provenance│
  └─────────┘        └──────────────┘        └──────────────┘
```

---

## 3. Repository Map

```
IFD/
├── train.py                  # Main FL training entry point
├── run_experiments.py        # 22-experiment orchestrator (calls train.py)
├── run_baselines.py          # 9-baseline comparison orchestrator
├── run_seed_sweep.py         # Reproducibility seed sweep
├── config/                   # Config system (dataclasses + TOML, stdlib only)
│   ├── schema.py             #   ExperimentConfig and nested dataclasses
│   ├── loader.py             #   load_config() — TOML + CLI override merging
│   ├── rng.py                #   RNGManager — SeedSequence-based RNG streams
│   ├── defaults.toml         #   Single source of truth for all defaults
│   ├── provenance.py         #   Save resolved config + git info per run
│   └── cli.py                #   argparse → override dict converter
├── attacks/                  # Byzantine attack implementations
│   ├── a1_oracle_whitebox.py #   Oracle White-Box PGD (sign_flip)
│   ├── a2_grinding.py        #   Temporal Grinding (label_flip)
│   └── a3_spectral_matching.py # Spectral Matching (model_replace)
├── baselines/                # 9 aggregation baselines (B1–B9)
│   ├── adapter.py            #   Unified BaselineAdapter interface
│   ├── b1_fedavg.py          #   FedAvg
│   ├── b2_krum.py            #   Krum / Multi-Krum
│   ├── b3_median.py          #   Coordinate-wise Median
│   ├── b4_trimmed_mean.py    #   Trimmed Mean
│   ├── b5_bulyan.py          #   Bulyan
│   ├── b6_fltrust.py         #   FLTrust
│   ├── b7_foolsgold.py       #   FoolsGold
│   ├── b8_dpfl.py            #   DPFL (DP + FL)
│   └── b9_fldetector.py      #   FLDetector
├── layers/                   # 3-layer defense (core contribution)
│   ├── layer1_norm_cosine.py    # Layer 1: Median/MAD norm + cosine
│   ├── layer2_spectral.py       # Layer 2: LOO SVD + MAD residuals
│   └── layer3_temporal.py       # Layer 3: Dual-channel CUSUM
├── experiment/               # FL simulation, client, metrics, ablation
│   ├── client.py             #   Flower NumPyClient + FraudMLP
│   ├── simulation.py         #   FL simulation harness
│   ├── metrics.py            #   Fraud & defense evaluation metrics
│   └── ablation.py           #   Ablation study configurations
├── orchestration/            # Flower strategy, reputation, thresholds
│   ├── flower_strategy.py    #   CascadeRouter (FedAvg subclass)
│   ├── reputation.py         #   ReputationTracker (EWMA + streak)
│   └── threshold_controller.py # Adaptive ThresholdController
├── data/                     # Loader + partitioners
│   ├── loader.py             #   IEEE-CIS loader + synthetic fallback
│   └── partitioner.py        #   Random + Dirichlet (non-IID) partitioners
├── tests/                    # pytest suite (35 verification tests)
├── examples/                 # Demo configuration
├── results/                  # Run outputs (gitignored)
├── .planning/                # Internal planning docs (gitignored)
├── AGENTS.md                 # Agent behavior rules
├── pyproject.toml            # Project metadata + tool config
├── uv.lock                   # Locked dependencies
├── Dockerfile                # CUDA 12.1 GPU image
└── docker-compose.yml        # Compose for Docker runs
```

---

## 4. Core Components

### 4.1 Configuration System (`config/`)

| File | Purpose |
|------|---------|
| `defaults.toml` | Single source of truth for all experiment parameters |
| `schema.py` | Dataclass definitions: `ExperimentConfig`, `DataConfig`, `TrainingConfig`, `FLConfig`, `AttackConfig`, `DefenseConfig`, `BaselineConfig`, `OutputConfig` |
| `loader.py` | `load_config(config_path?, overrides?)` — merges TOML + CLI overrides |
| `rng.py` | `RNGManager(seed)` — deterministic RNG streams via `SeedSequence` |
| `provenance.py` | `save_provenance(config, dir, metrics?)` — saves config + git hash + metrics |
| `cli.py` | `args_to_overrides(args)` — argparse namespace → nested override dict |

**Key invariant**: All randomness derives from a single master `seed` (default 44). `RNGManager` creates independent streams per subsystem.

### 4.2 Data Pipeline (`data/`)

| File | Purpose |
|------|---------|
| `loader.py` | `load_ieee_cis_data(data_dir, nrows?, synthetic_fallback, clip_value)` → `(train_ds, test_ds)`. Chronological 80/20 split, train-only median imputation + StandardScaler, clipping. Falls back to synthetic Gaussian if CSVs missing. |
| `partitioner.py` | `RandomPartitioner` (IID, shuffled) + `DirichletPartitioner` (non-IID, class-aware, retry until min samples/class per client). Both use local RNG, no global state. |

### 4.3 Defense Layers (`layers/`)

| Layer | File | Core Mechanism |
|-------|------|----------------|
| **Layer 1** | `layer1_norm_cosine.py` | Median/MAD z-scores on L2 norms & cosine-to-median. `a1 = min(s_norm, s_cos)`, `c1 = 2|a1-0.5|`. **Critical fix**: uses median/MAD (unbounded) not mean/std (Laguerre-Samuelson bounded). |
| **Layer 2** | `layer2_spectral.py` | LOO Gram-matrix SVD → reconstruction residuals → MAD z-score. Falls back to std if MAD collapses. **Critical fix**: fail-closed (c2=0) not fail-open (c2=1). |
| **Layer 3** | `layer3_temporal.py` | Dual-channel CUSUM: local trajectory EMA + global consensus EMA. `d = 1 - cos`, `S = max(0, S + d - mu0)`, `a3 = 1 - sigmoid(slope*(S - h))`. **Critical fix**: slope=6.0 (was 2.0) gives real single-round detection margin. Warmup calibration estimates `mu0` from data. |

### 4.4 Orchestration (`orchestration/`)

| File | Purpose |
|------|---------|
| `flower_strategy.py` | `CascadeRouter(FedAvg)` — runs cascade layers sequentially, gates by confidence thresholds, reputation-weighted aggregation. |
| `reputation.py` | `ReputationTracker` — EWMA: `R_new = (1-α)R + α·a + γ(R_SS - R)·1{a>0.5}`. Streak tracking zeros weight after K consecutive rounds below `min_reputation`. `R_SS = 0.85` is a **fixed design constant**. |
| `threshold_controller.py` | `ThresholdController` — EMA of rejection rates per layer. Escalates threshold if EMA > 0.15, decays otherwise. Guards against empty-input NaN. |

### 4.5 Attacks (`attacks/`)

| Attack | File | Target Layer |
|--------|------|--------------|
| **A1: Oracle White-Box PGD** | `a1_oracle_whitebox.py` | Layer 1 (norm/cosine) | Standalone reference implementation |
| **A2: Temporal Grinding** | `a2_grinding.py` | Layer 3 (temporal) | Standalone reference implementation |
| **A3: Spectral Matching** | `a3_spectral_matching.py` | Layer 2 (spectral) | Standalone reference implementation |

### 4.6 Baselines (`baselines/`)

| ID | Name | File |
|----|------|------|
| B1 | FedAvg | `b1_fedavg.py` |
| B2 | Krum / Multi-Krum | `b2_krum.py` |
| B3 | Coordinate Median | `b3_median.py` |
| B4 | Trimmed Mean | `b4_trimmed_mean.py` |
| B5 | Bulyan | `b5_bulyan.py` |
| B6 | FLTrust | `b6_fltrust.py` | Robust median fallback when server_gradient is None |
| B7 | FoolsGold | `b7_foolsgold.py` |
| B8 | DPFL | `b8_dpfl.py` |
| B9 | FLDetector | `b9_fldetector.py` |

Unified via `baselines.adapter.BaselineAdapter`.

### 4.7 Experiment & Client (`experiment/`)

| File | Purpose |
|------|---------|
| `client.py` | `IFDClient(flwr.client.NumPyClient)` — wraps `FraudMLP`, handles 4 attack types (sign_flip, label_flip, model_replace, gaussian_noise), pos-weighted BCE loss. |
| `simulation.py` | `run_simulation(num_clients, num_rounds, strategy)` — starts Flower simulation. |
| `metrics.py` | Fraud detection metrics (AUC, precision, recall, F1) + defense metrics. |
| `ablation.py` | Ablation configs: full cascade, no-L1, no-L2, no-L3, etc. |

---

## 5. Experiment Matrix (from `run_experiments.py`)

**22 experiments:**

| Section | Count | Description |
|---------|-------|-------------|
| A | 1 | Clean baseline (no attack) |
| B | 9 | 3 attacks × 3 adversary ratios (10%, 20%, 40%) |
| C | 12 | 3 layers × 4 conditions (full, -L1, -L2, -L3) |

**Orchestrator features:** Experiment-level resume, seed-level completion markers, per-experiment logs, timeout (180 min), process-group termination, Ray cleanup, atomic checkpoints.

### Baselines Suite (`run_baselines.py`)
- 10 experiments per baseline = 20 total (B1 + B2, each: 1 clean + 9 attack)
- Skip logic: skips if output JSON exists with non-empty metrics

### Seed Sweep (`run_seed_sweep.py`)
- Runs `run_experiments.py` for seeds 45–55
- Shared Dirichlet partition (seed 43, alpha 0.5) across all seeds
- Seed-level resume + timeout

---

## 6. Entry Points & Commands

```bash
# Install dependencies (once)
uv sync

# Run test suite (ruff + pyrefly + pytest)
uv run pytest
uv run ruff check .
uv run pyrefly check .

# Single training run
uv run python train.py --num-rounds 5 --epochs-per-round 10 --nrows 500 --seed 42

# Full 22-experiment suite
uv run python run_experiments.py

# Baseline comparison (B1 + B2)
uv run python run_baselines.py

# Seed sweep (45-55)
uv run python run_seed_sweep.py
```

**Environment variables** (used by orchestrators):
- `NUM_CLIENTS` (default 10)
- `NUM_ROUNDS` (default 50)
- `NROWS` (default 150000)
- `SEED` (default 44)
- `RESULTS_DIR` (default ./results)
- `EXPERIMENT_TIMEOUT_MINUTES` (default 180)

---

## 7. Key Defaults (from `config/defaults.toml`)

```toml
seed = 44

[data]
data_dir = "./data/raw"
num_clients = 10
partition_method = "dirichlet"
partition_alpha = 0.5
min_samples_per_client = 10
min_class_samples_per_client = 2

[training]
batch_size = 512
epochs_per_round = 10
lr = 0.001
hidden_dim = 128
dropout = [0.2, 0.1]

[fl]
num_rounds = 20

[attack]
num_adversaries = 0

[defense]
z_thresh_l1 = 15.19        # Calibrated for N=10 (see Layer 1)
gamma_l2 = 0.95
slope_l3 = 6.0             # Corrected from 2.0
h_local_l3 = 1.2
h_global_l3 = 1.2
mu0_local_l3 = 0.33        # Estimated during warmup if warmup_rounds > 0
mu0_global_l3 = 0.28
warmup_rounds_l3 = 5

[baseline]
# baseline = None  # IFD cascade; or b1-b9

[output]
results_dir = "./results"
```

---

## 8. Critical Design Decisions & Fixes

### Layer 1: Median/MAD not Mean/Std
The original mean/std z-score is bounded by Laguerre-Samuelson: `z_max ≤ (N-1)/√N`. At N=10, `z_max ≈ 2.85` — **impossible to exceed Z_THRESH=3.3**. Fixed by using median/MAD, which is unbounded in N. `Z_THRESH_L1` has been calibrated to 15.19 for $N=10$ using `calibrate_z_threshold(10, 20000)`.

### Layer 2: Fail-Closed not Fail-Open
When MAD collapses (≥50% tied residuals), original returned `a2=1, c2=1` (blind accept with high confidence). Fixed: fall back to sample std; if both collapse, return `a2=1, c2=0` (accept but zero confidence — honest "no information" state).

### BatchNorm Buffer Filtering & Safe Sourcing
Non-floating integer parameter buffers (e.g. `num_batches_tracked`) are excluded from flattening before defense scoring and baseline aggregation to prevent integer counters from skewing norms and similarity metrics. In `CascadeRouter`, non-float buffers are preserved and copied from the first non-rejected client rather than client 0.

### Layer 3: Slope=6.0 for Real Detection Margin
Original slope=2.0 gave single-round floor `a3 ≈ 0.269` (only 0.03 below 0.3 threshold). Slope=6.0 gives floor `≈0.047`. Warmup rounds now estimate `mu0_local/global` from actual data instead of hardcoded values.

### Reputation: R_SS = 0.85 is a Design Constant
Not derived — hardcoded. Guarantees `liminf R_i ≥ 0.1417` under honest behavior, enabling recovery within ~15 rounds.

---

## 9. Reproducibility

- **Single master seed** controls all randomness (data split, partitioning, model init, attack sampling).
- `RNGManager` creates independent `SeedSequence` streams per subsystem.
- `config/provenance.py` saves resolved config + git commit hash + metrics per run.
- `results/` directory stores experiment logs, metrics, model checkpoints.
- `run_seed_sweep.py` uses a **shared fixed partition** across all seeds for fair comparison.

---

## 10. Testing

```bash
# Run all tests with coverage
uv run pytest

# Key test files:
tests/test_config.py          # Config loading, validation, provenance
tests/test_data.py            # Loader, partitioners (IID, Dirichlet)
tests/test_layer1.py          # Layer 1 regression (outlier rejection at N=10)
tests/test_layer2.py          # Layer 2 MAD-collapse fail-closed
tests/test_layer3.py          # Layer 3 single-round margin, warmup calibration
tests/test_attacks.py         # Attack gradient generation
tests/test_baselines.py       # B1-B9 aggregation
tests/test_experiment.py      # Client training, evaluation
tests/test_orchestration.py   # Reputation, thresholds, cascade
tests/test_integration.py     # End-to-end simulation
tests/test_flower_strategy.py # CascadeRouter
tests/test_seed_sweep_partition.py # Shared partition validation
```

---

## 11. Dataset

**IEEE-CIS Fraud Detection** (Kaggle):
- `train_transaction.csv` + `train_identity.csv` → place in `./data/raw/`
- ~590k transactions, ~3.5% fraud rate
- Chronological split (80/20), train-only preprocessing
- **Synthetic fallback**: Gaussian data (for smoke tests when CSVs missing)

---

## 12. Paper Mapping

Target: **IEEE TIFS** — "Temporally-Aware Gated Cascade Defense Against Adaptive Poisoning in Cross-Silo Financial Federated Learning"

| Component | Paper Section |
|-----------|---------------|
| Layer 1 (Norm/Cosine) | §3.1 |
| Layer 2 (Spectral LOO) | §3.2 |
| Layer 3 (Temporal CUSUM) | §3.3 |
| CascadeRouter gating | §3.4 |
| ThresholdController | §3.5 |
| ReputationTracker | §3.6 |
| Attacks A1–A3 | §4.1–4.3 |
| Baselines B1–B9 | §5 |
| Ablations | §6 |

---

## 13. Important Invariants (Do Not Break)

| Invariant | Rationale |
|-----------|-----------|
| Single master `seed` for all randomness | Reproducibility |
| `RNGManager` streams per subsystem | No cross-contamination |
| Layer 1 uses median/MAD (not mean/std) | Unbounded outlier detection |
| Layer 2 fails closed (c2=0 when no signal) | No blind acceptance |
| Layer 3 slope ≥ 6.0 | Real detection margin |
| `R_SS = 0.85` hardcoded | Design constant, not derived |
| ThresholdController guards empty input | NaN propagation = silent failure |
| `defaults.toml` = single source of truth | No duplicate defaults in code |
| No Hydra/Pydantic — stdlib only | Zero external config deps |

---

## 14. Known Limitations

- Full FL sim (10 clients × 50 rounds) ≈ 2–3 min on GPU
- Requires CUDA 12.1 + PyTorch ≥2.13 for exact replication
- IEEE-CIS data not in repo (download from Kaggle)
- `Z_THRESH_L1` calibrated to 15.19 for N=10 (via 20,000-trial simulation)
- Reputation α=0.1, γ=0.05 are placeholders needing tuning
- ThresholdController β=0.2, trigger=0.15 are placeholders

---

## 15. Key Files Reference

| File | Role |
|------|------|
| `config/defaults.toml` | All hyperparameters |
| `config/loader.py` | Config resolution |
| `config/rng.py` | Deterministic RNG |
| `layers/layer1_norm_cosine.py` | L1: median/MAD filter |
| `layers/layer2_spectral.py` | L2: LOO SVD + MAD |
| `layers/layer3_temporal.py` | L3: dual CUSUM |
| `orchestration/flower_strategy.py` | CascadeRouter |
| `orchestration/reputation.py` | ReputationTracker |
| `orchestration/threshold_controller.py` | ThresholdController |
| `attacks/a1_oracle_whitebox.py` | Oracle PGD |
| `attacks/a2_grinding.py` | Temporal grinding |
| `attacks/a3_spectral_matching.py` | Spectral matching |
| `baselines/adapter.py` | BaselineAdapter (B1–B9) |
| `experiment/client.py` | IFDClient + FraudMLP |
| `train.py` | Main entry point |
| `run_experiments.py` | 22-exp orchestrator |
| `run_baselines.py` | Baseline suite |
| `run_seed_sweep.py` | Seed sweep |

---

*Last updated: 2025-11-20 (reflects current codebase state)*
