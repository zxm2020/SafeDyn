# Experiment environment

[Overview](../README.md) · [Experiment commands](experiments.md)

## Choose a profile

Run every command from the repository root. The CPU studies are independent of the navigation data. Rendering and policy inference exchange files, so each can use its own Python environment.

| Profile | Hardware and software | What the evidence supports |
| --- | --- | --- |
| CPU | Multicore CPU, Python 3.12 and [requirements.txt](../requirements.txt) | The unit tests and archived report checks ran on Windows x86-64 with Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1, pandas 3.0.1 and OSQP 1.1.3. Use Linux for the reference workflow. |
| Simulation | Linux, Python 3.9, Habitat-Sim 0.3.2, headless rendering with EGL, a GPU and its driver | The archived launch scripts identify Python 3.9 and the experiment notes specify Habitat-Sim 0.3.2. The [Conda recipe](../environments/simulation.yml) proposes the remaining pins. |
| Policy | Linux, Python 3.9, a CUDA-capable NVIDIA GPU, PyTorch and Transformers | The archived inference log identifies a separate Python 3.9 environment. The policy script uses the first visible CUDA device. The [dependency file](../environments/policy.txt) provides suggested versions. |

The archive lacks a complete package lock, GPU model, CPU model and driver inventory. The GPU setup below is a starting configuration. It has not been validated end to end on the original server. Record the exact builds and hardware used for new measurements.

## CPU setup

Follow the [quick start](../README.md#quick-start). In every new Bash session, activate your environment and run `source scripts/runtime.sh`. It limits OpenBLAS, OpenMP, MKL and NumExpr to one thread per worker and sets the renderer log level. Leave Python assertions enabled. The code checks record counts, paired samples and gateway invariants with `assert`.

The deadline benchmark defaults to 64 processes. The reference worker counts are in the [run guide](experiments.md#deadline-authorization). On a small machine, reduce `DEADLINE_WORKERS` for the main, pressure and matched-priority entry points. Delay injection uses a separate fixed pool of 18 processes. Process count changes scheduling, so record it with each run.

## Navigation setup

Use a Linux machine with Conda and GPU drivers. Check that `nvidia-smi` lists the intended GPU. An EGL-capable driver is required for headless rendering. Always keep the two environments in the same checkout.

### 1. Prepare source dependencies and assets

```bash
git clone https://github.com/MarSaKi/ETPNav.git src/ETPNav
git clone --branch v0.1.7 --depth 1 https://github.com/facebookresearch/habitat-lab.git src/habitat-lab
git -C src/ETPNav rev-parse HEAD
git -C src/habitat-lab rev-parse HEAD
```

The inference adapter imports the model and its helper modules directly from [ETPNav](https://github.com/MarSaKi/ETPNav) and the depth encoder from [Habitat-Lab](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat_baselines/rl/ddppo/policy/resnet.py). The Habitat-Lab tag supplies the ResNet source. The separate simulation environment uses [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) for RGB-D rendering and navigation meshes.

Obtain the preprocessed R2R-CE splits and R2R checkpoint through the [ETPNav data and checkpoint instructions](https://github.com/MarSaKi/ETPNav#readme). Follow the [Matterport3D access process](https://niessner.github.io/Matterport/) for the licensed scenes. Preserve the paths stored in each episode's `scene_id`.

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

### 2. Select routes and verify scenes

```bash
conda env create -f environments/simulation.yml
conda activate safedyn-sim
source scripts/runtime.sh
python -m pip check
python -m experiments.perception.prepare
python -m experiments.check_env sim
```

Route selection writes `inputs/routes.json` with 160 evaluation routes from ten unseen scenes and 40 calibration routes from five training scenes. The checker verifies counts and the selected scene files. Both the GLB and its matching navmesh must exist.

### 3. Configure inference

```bash
conda create -n safedyn-policy python=3.9 pip -y
conda activate safedyn-policy
source scripts/runtime.sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r environments/policy.txt
python -m pip check
CUDA_VISIBLE_DEVICES=0 python -m experiments.check_env policy
```

The PyTorch command assumes a driver compatible with the CUDA 12.4 build. Select a suitable build from the [PyTorch installation guide](https://pytorch.org/get-started/locally/) if your driver differs. `RENDER_GPU` selects a Habitat renderer device. `CUDA_VISIBLE_DEVICES` controls the GPU visible to the separate inference process. Neither setting installs a driver.

### 4. Record the run

Save the output of the following commands with your logs. Repeat the package inventory in each environment you use. Record the exact launch commands and worker counts as well.

```bash
git rev-parse HEAD
python --version
python -m pip freeze
uname -srmo
lscpu
free -h
df -h .
# GPU profiles only
nvidia-smi
conda list --explicit
sha256sum inputs/weights.pt inputs/routes.json inputs/seeds.txt
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Python cannot find `experiments` or `src` | Start in the repository root and use `python -m` with a module name. |
| Missing episodes or scenes | Check both compressed JSON paths, run route preparation, then run `experiments.check_env sim`. |
| Blank images or EGL initialization errors | Check renderer GPU visibility and the headless driver configuration before launching all views. |
| Missing `etp.csv` | Run policy inference for view 0 before any navigation or planning command. |
| Unexpected checkpoint keys | Verify the R2R checkpoint and compare its prefixes with the list above. |
| Latency differs across machines | Compare CPU load, process counts, solver versions, clock jitter and missed writes alongside P99. |
