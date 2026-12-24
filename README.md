# SafeDyn

SafeDyn evaluates navigation actions in dynamic scenes. Each control cycle, the controller checks the proposed motion and a backup trajectory before issuing a single-use authorization. If regular certification fails or exceeds its budget, an emergency action must pass a separate check.

[Quick start](#quick-start) · [CPU experiments](#cpu-experiments) · [GPU and data setup](#gpu-and-data-setup) · [Navigation experiments](#navigation-experiments) · [Parameters](#experiment-parameters) · [Metrics](#evaluation-metrics) · [Chapter 5 tables](#chapter-5-tables)

| Goal | Run in this order |
| --- | --- |
| Check the installation | [Quick start](#quick-start) |
| Measure deadlines, latency and gateway faults | Quick start → [Deadline authorization](#deadline-authorization) |
| Evaluate navigation, perturbations and prediction | [Clone the repository](#quick-start) → [GPU and data setup](#gpu-and-data-setup) → [Navigation experiments](#navigation-experiments) |
| Generate the main simulation reports | Follow the sections below in order, including [constraint ablations](#constraint-ablations) before the [joint report](#planning-and-joint-report). |

**Scope.** The simulator records a write at the software gateway or the in-memory publication slot. Device drivers and actuator response are outside this measurement. The repository includes code and seeds. Scenes, weights, raw logs and physical trials are separate.

## Quick start

Use Bash on Linux. Clone once and run every subsequent command from the repository root. The CPU tests require no GPU, scene files or model weights.

```bash
git clone https://github.com/zxm2020/SafeDyn.git
cd SafeDyn
```

Install the CPU dependencies from [requirements.txt](requirements.txt) with Python 3.12. The eight tests cover authorization, timing and view sampling.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
source scripts/runtime.sh
python -m experiments.check_env cpu
python -m unittest discover -s tests -v
```

In each new shell, activate the intended environment and source [scripts/runtime.sh](scripts/runtime.sh). It limits OpenBLAS, OpenMP, MKL and NumExpr to one thread per worker. Keep Python assertions enabled. Use a separate checkout for each configuration because scripts reuse cached observations and overwrite same-name output files.

## CPU experiments

### Deadline authorization

Run the following commands in the CPU environment. The first command checks 2,400 requests in each of eight gateway conditions. The next five produce the logs required by the final report.

```bash
python -m experiments.deadline.synchronous --faults-only
DEADLINE_WORKERS=72 python -m experiments.deadline.benchmark
python -m experiments.deadline.stress
DEADLINE_WORKERS=45 python -m experiments.deadline.pressure
DEADLINE_WORKERS=90 python -m experiments.deadline.matched_priority
python -m experiments.deadline.matched_priority delay
python -m experiments.deadline.report
```

The archived runs used 72 workers for the main benchmark, 45 for pressure, 90 for the matched-priority control and 18 for injected delays. Reduce `DEADLINE_WORKERS` on smaller hosts. The injection pool stays at 18. Record CPU load and worker counts when comparing latencies.

| Method | Behavior | Comparison |
| --- | --- | --- |
| `Synchronous` | The controller waits for the regular path. | Reference |
| `Async` | One background worker, one publisher and zero speed first when stationary. | Compare with Synchronous to assess scheduling with matched emergency priorities. |
| `Clock` | The same worker arrangement with yielding before zero speed. | Compare with Async to assess emergency action order. |
| `Reserve` | Clock plus an early request to avoid a head-on encounter. Every action still needs authorization. | Compare with Clock to assess proactive avoidance, including changes to subsequent states. |

Raw events go to `results/deadline/data/`. For a shorter delay and revocation study, run only the following three commands.

```bash
python -m experiments.deadline.stress
python -m experiments.deadline.matched_priority delay
python -m experiments.deadline.report early
```

For supplementary synchronous workload and publication queue diagnostics, use the commands below. Keep these outputs in `results/controls/tables/` separate from the four-method deadline report.

```bash
python -m experiments.deadline.synchronous
python -m experiments.deadline.synchronous_report
python -m experiments.deadline.queue
```

### Constraint ablations

Compare the full guard with removal of the zero-slack check (`wo_Z`) or backup-prefix check (`wo_B`). Each matched case shares a proposal and solver output. Run this command before the joint controls report and keep its output in the same checkout.

```bash
python -m experiments.ablation.constraints
```

Expect 367,200 rows including parameter sweeps in `results/controls/data/mechanism.csv.gz`. The [joint report](#planning-and-joint-report) also needs the planner results.

## GPU and data setup

Use a Linux host with Conda, an NVIDIA GPU and an EGL-capable driver for headless rendering. Run `nvidia-smi` to identify the device and driver. If you activated the CPU virtual environment above, run `deactivate` before switching to Conda.

| Environment | Python | Packages and role |
| --- | --- | --- |
| CPU | 3.12 | NumPy ≥ 1.24, SciPy ≥ 1.10, pandas ≥ 2.0 and OSQP ≥ 1.0.4, < 2 for simulation and reports |
| [safedyn-sim](environments/simulation.yml) | 3.9 | Headless Habitat-Sim 0.3.2, quaternion, NumPy 1.26, SciPy 1.13, pandas 2.2 and OSQP 1.0.4 for rendering and navigation |
| [safedyn-policy](environments/policy.txt) | 3.9 | CUDA-enabled PyTorch 2.6.0, NumPy 1.26.4 and Transformers 4.33.3 for frozen ETPNav inference |

The archive identifies Python 3.9 and Habitat-Sim 0.3.2 for simulation and a separate Python 3.9 inference environment. The remaining GPU package pins and CUDA 12.4 build are suggested settings. The original hardware and full package lock were unavailable. The [environment guide](docs/environment.md) lists the verified CPU versions and troubleshooting steps.

### 1. Get the model and depth encoder

```bash
git clone https://github.com/MarSaKi/ETPNav.git src/ETPNav
git clone --branch v0.1.7 --depth 1 https://github.com/facebookresearch/habitat-lab.git src/habitat-lab
git -C src/ETPNav rev-parse HEAD
git -C src/habitat-lab rev-parse HEAD
```

ETPNav supplies the navigation model and tokenizer configuration. Habitat-Lab v0.1.7 supplies the ResNet depth encoder source. Habitat-Sim 0.3.2 runs in a separate environment. Save the two Git revisions printed above with your results.

### 2. Install datasets and weights

Obtain the preprocessed R2R-CE splits and R2R checkpoint from the [ETPNav project](https://github.com/MarSaKi/ETPNav#readme) and the licensed scenes through [Matterport3D](https://niessner.github.io/Matterport/). Preserve the episode `scene_id` paths. Each selected scene needs a GLB file and a matching navigation mesh.

```text
inputs/
  seeds.txt
  weights.pt
src/ETPNav/
  bert_config/bert-base-uncased/{config.json,vocab.txt}
  vlnce_baselines/models/etp/vilmodel_cmt.py
  vlnce_baselines/common/{ops.py,transformer.py}
  data/datasets/R2R_VLNCE_v1-2_preprocessed/
    train/train.json.gz
    val_unseen/val_unseen.json.gz
  data/scene_datasets/mp3d/<scene>/<scene>.glb
  data/scene_datasets/mp3d/<scene>/<scene>.navmesh
src/habitat-lab/habitat_baselines/rl/ddppo/policy/resnet.py
```

Use the R2R `ckpt.iter12000.pth` weights. Place a tensor state dictionary at `inputs/weights.pt`. The loader accepts a direct mapping or a `state_dict` entry with `net.module.rgb_encoder.model.visual.`, `net.module.depth_encoder.visual_encoder.` and `net.module.vln_bert.` prefixes. It uses `weights_only=True`. If an archive also contains custom training objects, obtain a tensor-only export from the model provider.

### 3. Configure Habitat-Sim and select routes

```bash
conda env create -f environments/simulation.yml
conda activate safedyn-sim
source scripts/runtime.sh
python -m pip check
python -m experiments.perception.prepare
python -m experiments.check_env sim
```

The preparation command writes `inputs/routes.json`. The checker validates the two split files, route counts and scene pairs before rendering.

### 4. Configure PyTorch and CUDA

```bash
conda create -n safedyn-policy python=3.9 pip -y
conda activate safedyn-policy
source scripts/runtime.sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r environments/policy.txt
python -m pip check
CUDA_VISIBLE_DEVICES=0 python -m experiments.check_env policy
```

The example selects the CUDA 12.4 wheel. If the installed driver needs another build, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Set `RENDER_GPU` for Habitat-Sim and `CUDA_VISIBLE_DEVICES` for PyTorch. Both examples below use GPU 0.

## Navigation experiments

### 1. Render observations and run the frozen policy

```bash
set -e
conda activate safedyn-sim
source scripts/runtime.sh
python -m experiments.check_env sim
for view in 0 1 2 3 4; do
    RENDER_GPU=0 python -m experiments.perception.render --view "$view"
done

conda activate safedyn-policy
source scripts/runtime.sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.check_env policy
for view in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.perception.policy --view "$view"
done
```

View 0 uses the start pose. Views 1–4 sample the reference path at 20%, 40%, 60% and 80% of its arc length. Each pass writes 1,260 attempts to `results/etp.csv` or `results/etp_1.csv` through `results/etp_4.csv`. Check that all five files exist before evaluating perturbations.

### 2. Run baselines, SafeDyn and prediction

```bash
conda activate safedyn-sim
source scripts/runtime.sh
python -m experiments.navigation.baselines smoke
python -m experiments.navigation.baselines replay coverage main
python -m experiments.navigation.matched
python -m experiments.navigation.evaluate core main coverage
python -m experiments.perception.perturbations
python -m experiments.prediction.forecast
python -m experiments.navigation.report
```

The smoke test checks route loading and navigation before the full runs. The policy chooses among 12 headings and a stop node. The first five evaluation ticks use its start-pose choice. Later ticks use navmesh guidance. Dynamic entities follow local 2-D trajectories and are absent from rendered RGB-D frames.

### Planning and joint report

Keep `safedyn-sim` active. The planner calibrates on training routes and saves its selection to `results/controls/data/chosen.json`. Run the [constraint study](#constraint-ablations) in the same checkout before generating the report.

```bash
python -m experiments.planning.compare
python -m experiments.controls_report
```

The joint report writes `results/controls/tables/`. The navigation report writes `results/navigation/tables/`. To regenerate a summary from existing logs, run only its report command after verifying that all required input files belong to the same configuration.

## Experiment parameters

| Study | Settings |
| --- | --- |
| Route sampling | Seed `20261222`. Select 160 routes from 10 `val_unseen` scenes and 40 calibration routes from 5 disjoint `train` scenes. |
| Camera | 12 RGB-D headings per view, 30° increments, 224 × 224 pixels, 90° horizontal field of view and 1.25 m sensor height |
| Perturbations | Visual, language and combined inputs. Per family and view, use 126 low, 137 medium and 157 high intensity attempts. Five views yield 6,300 attempts. |
| Replay and navigation | 30 [paired seeds](inputs/seeds.txt), five candidate sources and 15,000 direct proposals. Closed-loop evaluation allows up to 500 steps and uses a 0.30 m goal threshold. |
| Constraint study | Base penalty 200, backup horizon 1.0 s, deceleration 1.0 m/s², response delay 0.20 s and clearance margin 0.02 m. See the [parameter sweeps](experiments/ablation/constraints.py). |
| Occupancy prediction | Inflation factors 1.10, 1.20, 1.30, 1.35, 1.50 and 1.70. Tracking checks cover noise, dropout, reduced confidence and delay. |
| Planner comparison | Eight methods share a final guard. The [calibration script](experiments/planning/compare.py) ranks 16 settings using 60 trials each. |
| Deadline authorization | 10 Hz, 200 ticks per episode, 85 ms regular budget, 100 ms write deadline and 0.1 ms final publication margin on the asynchronous path |
| Delay injection | Waits of 0, 75, 85, 95, 100 and 130 ms with 5, 10, 20 or 30 entities. Revocation groups use measured arrival times before 85 ms, from 85 through 100 ms and after 100 ms. |

Each seed in the [deadline benchmark](experiments/deadline/benchmark.py) covers six load families at three levels. They vary abnormal proposals, entity count, occlusion, planning refresh, recovery switching and misleading input. The main group uses 30 seeds (108,000 ticks per method). The independent group uses 10 more (36,000 ticks per method). The 40-seed Reserve pressure run reuses the original 30 seeds. Keep it separate when counting independent samples.

## Evaluation metrics

| Metric | Calculation and unit |
| --- | --- |
| Unsafe proposals and replay risk | `unsafe_pct` uses all direct proposals for each source. `replay_pct` uses only initially unsafe proposals matched across methods. |
| Navigation progress | Per episode, compute one minus final geodesic distance divided by initial distance, clip to [0, 1], then average across episodes. |
| False safe certification | `fcs_pct` is the percentage of authorized submissions flagged as unsafe. Report regular, emergency and combined paths separately. |
| Perturbation success | `induced_pct` divides induced unsafe actions by eligible clean cases. Contact rates use the induced subset. |
| Occupancy coverage | `cell_pct` counts covered entity-time cells. `cycle_pct` requires all cells in a tick to be covered. `episode_pct` requires all ticks to be covered. |
| On-time authorization | `on_rate = on_time / ticks` includes every scheduled tick in the denominator. A missing write differs from a certified zero-speed write. |
| Safe arrival | `safe_contact` counts episodes ending within 0.30 m of the goal with minimum entity distance above 0.30 m. `safe_window` requires arrival with zero unsafe ticks. |
| Paired uncertainty | For the deadline and controls reports, resample paired seeds 10,000 times and report the 2.5th and 97.5th percentiles of the first-minus-second difference. |

### Timing for Table 5-25

| Metric | Start | End |
| --- | --- | --- |
| `decision_ms` | Escalation | Emergency decision |
| `em_ms` | Escalation | Write return |
| `post_decision_ms` | Emergency decision | Write return |
| `write_ms` | Actual tick start | Write return, any successful path |
| `response_ms` | Scheduled tick start | Write return, any successful path |

Compute `post_decision_ms_p99` from the write time minus the decision time **for each successful emergency event**, then take the 99th percentile. Subtracting independently computed percentiles loses the event pairing. Report missing and late writes alongside latency. The deadline starts at the actual tick start. `response_ms` also includes scheduling jitter.

## Chapter 5 tables

All output paths below are relative to `results/`. The reports provide measurements for the tables. Some tables combine several files or require grouping raw events.

| Table | Experiment | Output |
| --- | --- | --- |
| 5-1 to 5-9 | Protocol and configuration | Input settings, no generated measurement files |
| 5-10 | Unsafe proposals by source | `navigation/tables/5-10.csv` |
| 5-11 | Replay risk and closed-loop performance | `navigation/tables/5-11.csv` |
| 5-12 | False safe certifications by authorization path | `navigation/tables/5-12.csv` |
| 5-13 | Induced unsafe actions by intensity and input type | `navigation/tables/5-13.csv` |
| 5-14 | Risk propagation after perturbation | `navigation/tables/5-14.csv` |
| 5-15 | Physical adversarial trials | Separate robot measurements |
| 5-16 | Source-specific authorization exemptions | `navigation/tables/5-16.csv` |
| 5-17 | Constraint ablations across scenarios | `navigation/tables/5-17.csv` and critical cases in `controls/tables/5-17.csv` |
| 5-18 | Constraint ablations by scenario | `navigation/tables/5-18.csv` and critical cases in `controls/tables/5-18.csv` |
| 5-19 | Coverage by evaluation level | `navigation/tables/5-19_20.csv` |
| 5-20 | Inflation, coverage and progress | `navigation/tables/5-19_20.csv` for coverage and `coverage_eval.csv` for baseline progress by `alpha` |
| 5-21 | Tracking abnormalities | `navigation/tables/5-21.csv` |
| 5-22 | Planning and certification strategies | `controls/tables/5-22.csv` |
| 5-23 | Planner performance by scene | `controls/tables/5-23.csv` |
| 5-24 | Load sensitivity and emergency authorization | `deadline/tables/family.csv`, `detail.csv` and `miss.csv` in the same directory |
| 5-25 | Authorization outcomes and stage latency | `deadline/tables/main.csv`, with `delay.csv` and `loads.csv` for injected waits |
| 5-26 | Gateway faults, valid control and revocation | Group `controls/data/gateway.csv.gz` by `case` and `outcome`. See also `deadline/tables/revocation.csv`. |
| 5-27 to 5-29 | Unitree Go2 navigation, gateway faults and timing | Separate robot measurements |

The critical-case ablations use a different sampling frame from the broader navigation trials. Keep the two sets of counts separate. Physical experiments require their original robot records.

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/controller.py` · `src/gateway.py` | Action certification, fallback checks and single-use authorization |
| `src/engine.py` · `src/digital.py` · `src/guard/` | Dynamics, tracking, constrained optimization and trajectory evaluation |
| `experiments/perception/` | Route selection, RGB-D views, frozen policy inference and perturbations |
| `experiments/navigation/` | Candidate replay, closed-loop baselines, SafeDyn evaluation and reports |
| `experiments/ablation/` · `experiments/prediction/` | Constraint removal, occupancy coverage and tracking stress |
| `experiments/planning/` | Planner comparisons with a shared final guard |
| `experiments/deadline/` | Synchronous and asynchronous execution, load tests and latency reports |
| `inputs/seeds.txt` · `tests/` | Thirty paired seeds and offline regression tests |

See the [environment guide](docs/environment.md) for troubleshooting and the [experiment guide](docs/experiments.md) for supplementary queue and workload diagnostics.
