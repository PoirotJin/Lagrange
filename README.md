# Lagrange

**Topology-Aware Compilation, Adaptive Contact-Pool Isolation & Fault-Safe GPU Runtime for Heterogeneous Robot Learning on MuJoCo Warp 4.1+**

Lagrange (`import lagrange`, backward-compatible with `import humalab`) is a framework-decoupled multi-bucket CUDA-Graph physics runtime built directly on **MuJoCo 4.1 + MuJoCo Warp 4.1 + NVIDIA Warp**, with zero hard dependency on `mjlab` or `Isaac Lab`.

## Core Capabilities

- **Multi-Bucket Heterogeneous Execution & Two-Stage Adaptive Contact Budgeting** (`humalab/core/bucketed_env.py`, `humalab/contact/adaptive_budget.py`):
  - Dedicated per-topology CUDA Graphs + 2-phase async multi-stream stepping (`HumaLabBucketedEnv`, `InteractiveBucketedEnv`, `MultiEmbodimentBucketedEnv`).
  - Stage-1 dynamic P99.9 contact calibration + Stage-2 rollout-boundary `MonotonicHighWaterGuard` with $L_\infty(q)=0$ live-state preservation and hard `max_vram_mb` / free-VRAM preflight guardrails.
- **General GPU/CPU Contact Sensor for Manager API** (`humalab/contact/sensor.py`):
  - CUDA-Graph-fused MJWarp 4.1 solver contact forces (uncontaminated by external `xfrc_applied` pushes) with exact CPU `mj_contactForce` parity.
  - Exposes `net_force_w`, `mean_force_w`, `peak_force_norm`, `in_contact`, `air_time`, `last_air_time`, `contact_time`, `first_contact`, and `first_air` directly to `ObservationManager` / `RewardManager` / `TerminationManager` (plus ready-to-use `feet_air_time_reward_fn`, `undesired_contacts_penalty_fn`, `foot_contact_forces_obs_fn`).
- **Complete Training Lifecycle & Config System** (`lagrange/training/`, `lagrange/cli.py`):
  - `lagrange train` with YAML/JSON configs (`--config`), repeatable dot-path overrides (`--set ppo.learning_rate=3e-4`), TensorBoard + `metrics.jsonl` dual logging, atomic periodic full checkpoints (`actor + critic + optimizer + per-bucket normalizer + bucket budgets + Guard + RNG`), `--resume`, and optional periodic CPU MuJoCo evaluation snapshots (`--eval-interval`) with automatic `best.pt` tracking.
- **Declarative 4-Class `SceneSpec` & Custom Task Factory** (`humalab/scene/spec.py`, `examples/custom_scene_task.py`):
  - Compose arbitrary MJCF robots (`RobotSpec.from_mjcf(...)`, `RobotSpec.g1_23dof()`, etc.), rigid objects (`RigidObjectSpec` primitive or XML via `MjSpec.attach`), articulated props (`ArticulatedObjectSpec.drawer` / `hinged_door` / `push_cart` / XML), terrains, and onboard cameras into single-bucket or multi-bucket GPU environments (`build_scene_env`, `build_heterogeneous_scene_env`) without editing `sim_env.py`.
- **Self-Contained Built-in Tasks & Unified Asset Resolution** (`lagrange/tasks/`, `lagrange/assets.py`):
  - 11 package-internal built-in tasks (`g1-flat`, `g1-4topo`, `g1-23dof-flat`, `g1-23dof-3topo`, `casbot02-23dof-flat`, `casbot02-23dof-3topo`, `casbot02-27dof-flat`, `casbot02-27dof-3topo`, `go1-rough`, `franka-clutter`, `multi-embodiment`) with zero dependency on `scripts/`.
  - Single canonical asset environment variable: `LAGRANGE_ASSET_ROOT` (with SHA-256 provenance recorded in `manifest.json` and verified by `lagrange doctor`).
- **Zero-Sync Vision RL, Adapters, Viser Viewer & G1-23DoF / G1-29DoF Deploy**:
  - Branchless GPU-masked `VisionEnvWrapper` (zero per-step host sync) + lightweight `AsymmetricDepthActorCritic` / `VisionPPOTrainer` (`lagrange/training/vision_ppo.py`) with 4-state GAE masking and rollout VRAM estimator.
  - Drop-in wrappers for unmodified `rsl-rl-lib` (v2–v6), `skrl`, `Gymnasium`, plus `PerBucketRunningObsNormalizer`, interactive browser `Viser` 3D viewer (`lagrange play`), and unified G1 (23-DoF EDU & 29-DoF) observation contract exporting TorchScript + NumPy + drop-in `unitree_rl_mjlab` `exported/policy.onnx` & `params/deploy.yaml`.

## Installation & Asset Setup

```bash
# Editable install (core + RL + logging + dev)
pip install -e ".[gpu,rl,viewer,dev]"

# Or pin to the verified RTX 5880 Ada / MJWarp 4.1.0 lockfile:
# pip install -r locks/requirements-gpu-mjw41.txt && pip install -e . --no-deps

# Point Lagrange to your external robot XML asset directory (e.g., Unitree G1 / Go1 / Franka; colon-separated roots supported):
export LAGRANGE_ASSET_ROOT="/path/to/assets"

# Verify environment, GPU, import isolation, and asset SHA-256 hashes:
lagrange doctor
```

## Quickstart CLI

```bash
# List all 7 built-in tasks
lagrange list

# Train deployment-ready Unitree G1-23DoF EDU 3-Topo (80-D pure proprioceptive actor)
lagrange train --config configs/g1_23dof_3topo.yaml

# Export drop-in unitree_rl_mjlab bundle (exported/policy.onnx + params/deploy.yaml) & verify on CPU MuJoCo
lagrange export --ckpt runs/<run_name>/checkpoints/latest.pt --out-dir runs/<run_name>/bundle --real-preset
lagrange sim2sim --bundle runs/<run_name>/bundle --backend numpy --strict-proprio

# Build a brand-new custom robot + drawer/door heterogeneous scene without touching sim_env.py
PYTHONPATH=. python3 examples/custom_scene_task.py

# Train with full lifecycle logging, periodic checkpoints, periodic CPU eval, and hard VRAM cap
lagrange train g1-4topo \
  --num-envs 4096 --iters 200 --seed 42 \
  --save-interval 50 --eval-interval 50 --max-vram-mb 20000 \
  --set ppo.learning_rate=1e-3 --set actor.hidden_dims=[256,256,128]

# Resume seamlessly from a checkpoint or run directory
lagrange train g1-4topo --resume runs/lagrange_cli/<run_name> --iters 400

# Evaluate any checkpoint / run directory on independent CPU MuJoCo
lagrange eval g1-4topo --ckpt runs/lagrange_cli/<run_name> --steps 250

# Interactive 3D browser viewer
lagrange play g1-4topo --topology cart --ckpt runs/lagrange_cli/<run_name>/checkpoints/best.pt --port 8080
```

## Minimal Reproduction & Verification

```bash
# Run the full unit & regression test suite (add LAGRANGE_REQUIRE_ASSETS=1 on asset-equipped GPU hosts)
pytest tests/

# P0-3: Stage-2 MonotonicHighWaterGuard multi-resize curriculum & VRAM refusal stress test
python3 scripts/run_p0_3_multiresize_stress.py --out-json results/p0_3_multiresize_stress.json

# M3: Controlled compiler (Pareto-DP vs greedy_ccd vs dp_no_ccd) & guard (burst/non-monotonic/over-budget) ablations
python3 scripts/run_m3_compiler_and_guard_ablation.py --part all --out-json results/m3_compiler_and_guard_ablation.json

# M4: Three-process real-GPU save -> kill -> resume verification (incl. tight max_vram_mb refusal check)
python3 scripts/verify_m4_gpu_resume.py --out-json results/m4_gpu_resume_verify.json
```

## Reproducibility & Determinism Note

- Every run writes `config.yaml`, `manifest.json` (git SHA, dirty status, package versions, resolved XML paths & SHA-256 hashes), `metrics.jsonl`, `tensorboard/`, `checkpoints/{latest,best,iter_*}.pt`, and `evaluations/`.
- **GPU Non-Determinism**: MuJoCo Warp executes parallel contact and constraint accumulations with GPU atomics. Identical seeds reproduce statistical learning behavior reliably, but trajectories on GPU are **not** bit-for-bit deterministic across runs (typical 20-step atomic ordering divergence is ~`0.085 rad` on dense contact scenes). Use pure-CPU MuJoCo (`lagrange eval` / `lagrange sim2sim`) for deterministic policy refereeing.
