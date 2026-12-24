"""Check a SafeDyn environment without running an experiment or downloading assets."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
ETP = ROOT / "src/ETPNav"
DATA = ETP / "data"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def main():
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cpu", "sim", "policy"))
    args = parser.parse_args()
    errors = []

    def require(path):
        if not path.is_file() or not path.stat().st_size:
            errors.append(f"Missing or empty file: {path.relative_to(ROOT)}")
            return False
        return True

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print(f"Logical CPUs: {os.cpu_count()}")
    for key in THREADS:
        print(f"{key}={os.getenv(key, 'unset')}")
    if not __debug__:
        errors.append("Enable assertions. Unset PYTHONOPTIMIZE and omit -O.")
    modules = ["numpy"]
    if args.profile == "policy":
        modules += ["torch", "transformers"]
    else:
        modules += ["scipy", "pandas", "osqp"]
        seed_file = ROOT / "inputs/seeds.txt"
        if require(seed_file):
            seeds = seed_file.read_text().splitlines()
            if len(seeds) != 30 or len(set(seeds)) != 30 or not all(s.isdecimal() for s in seeds):
                errors.append("Expected 30 unique integer seeds.")
    if args.profile == "sim":
        modules += ["habitat_sim", "quaternion"]
        for split in ("train", "val_unseen"):
            require(DATA / "datasets/R2R_VLNCE_v1-2_preprocessed" / split / f"{split}.json.gz")
        routes = ROOT / "inputs/routes.json"
        if require(routes):
            splits = json.loads(routes.read_text())
            scenes = set()
            for split, size in (("eval", 160), ("cal", 40)):
                if len(splits.get(split, [])) != size:
                    errors.append(f"Expected {size} routes in {split}.")
                scenes.update(r["scene_id"] for r in splits.get(split, []))
            for scene in sorted(scenes):
                mesh = DATA / "scene_datasets" / scene
                require(mesh)
                require(mesh.with_suffix(".navmesh"))
            print(f"Scene pairs checked: {len(scenes)}")
        else:
            errors.append("Run python -m experiments.perception.prepare first.")
    if args.profile == "policy":
        for item in ("vlnce_baselines/models/etp/vilmodel_cmt.py",
                     "vlnce_baselines/common/ops.py", "vlnce_baselines/common/transformer.py",
                     "bert_config/bert-base-uncased/config.json", "bert_config/bert-base-uncased/vocab.txt"):
            require(ETP / item)
        require(ROOT / "src/habitat-lab/habitat_baselines/rl/ddppo/policy/resnet.py")
        require(ROOT / "inputs/weights.pt")
        require(ROOT / "inputs/routes.json")
    for name in modules:
        try:
            lib = import_module(name)
            print(name, getattr(lib, "__version__", "(imported)"))
            if name == "torch":
                if not lib.cuda.is_available():
                    errors.append("No CUDA device visible to PyTorch.")
                else:
                    print("CUDA", lib.version.cuda, lib.cuda.get_device_name(0))
            if name == "transformers":
                for attr in ("BertTokenizer", "BertPreTrainedModel", "PretrainedConfig"):
                    getattr(lib, attr)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        raise SystemExit(1)
    print(f"Environment checks passed for {args.profile}.")


if __name__ == "__main__":
    main()
