# SafeDyn

SafeDyn evaluates whether a robot should execute a proposed navigation action in a dynamic scene. The controller checks the proposed motion, evaluates a backup trajectory and issues a single-use authorization for the current control cycle. If ordinary certification fails or runs out of time, an emergency action must pass its own checks.

The simulator records a write when the software gateway returns or the controller publishes to its in-memory slot. These measurements exclude robot drivers and actuator response. They provide no hard real-time guarantee.

## Start here

| Goal | Requirements | Instructions |
| --- | --- | --- |
| Test the gateway, timing metrics and view sampling | CPU and Python | [Quick start](#quick-start) |
| Measure deadlines, revocation and delay sensitivity | CPU and a monotonic clock | [Deadline protocol](docs/experiments.md#deadline-authorization) |
| Evaluate zero slack and backup feasibility | CPU | [Constraint ablations](docs/experiments.md#constraint-ablations) |
| Reproduce navigation, perturbation, prediction and planning studies | Habitat-Sim, MP3D, R2R-CE, a CUDA GPU and ETPNav weights | [Environment and assets](docs/environment.md) · [Run order](docs/experiments.md#navigation-and-perception) |

## Quick start

Run these commands in Bash on Linux. Use the repository root as the working directory for all subsequent commands.

```bash
git clone https://github.com/zxm2020/SafeDyn.git
cd SafeDyn
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
source scripts/runtime.sh
python -m experiments.check_env cpu
python -m unittest discover -s tests -v
```

The eight tests use synthetic inputs. To check the gateway against eight fault and control conditions, run the following command. It writes 19,200 records to `results/controls/data/gateway.csv.gz` and checks every outcome.

```bash
python -m experiments.deadline.synchronous --faults-only
```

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

The navigation study uses a local ETPNav candidate graph and simulated moving entities. Read the [experiment guide](docs/experiments.md) for table mappings, denominators, timing endpoints and the limits of this reconstruction. The repository contains code and seeds. Obtain licensed scenes and weights separately. Physical trials, raw logs and device drivers are outside the release.

Rerunning an entry point can overwrite its previous outputs. Use a separate checkout for each configuration and keep its `inputs/` and `results/` together.
