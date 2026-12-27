"""Offline source, optional input integrity and CPU regression checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-inputs", type=Path)
    parser.add_argument("--augmented-h5", type=Path)
    parser.add_argument("--original-networks", type=Path)
    parser.add_argument("--tests", action="store_true")
    args = parser.parse_args()
    errors = []
    def check(path, expected):
        if not path.is_file() or digest(path) != expected:
            errors.append(str(path))
    locks = [ROOT / (name + "_LOCK.sha256") for name in
             ("MODEL", "DATA", "TRAINING", "EXPERIMENT", "ANALYSIS", "RELEASE")]
    for lock in locks:
        lines = lock.read_text("utf-8-sig").splitlines()
        for line in lines:
            h, rel = line.split(None, 1)
            check(ROOT / rel, h)
        print(lock.name, len(lines), flush=True)
    paper = json.loads((ROOT / "paper/lock.json").read_text("utf-8-sig"))
    for key, h in paper.items():
        if key.startswith("inputs/"):
            if args.paper_inputs:
                check(args.paper_inputs / key[7:], h)
        else:
            check(ROOT / "paper" / key, h)
    if args.original_networks:
        import csv
        with (ROOT/"manifests/original_networks.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                check(args.original_networks/(row["network"]+"_multiomics.h5"), row["sha256"])
    if args.augmented_h5:
        networks = json.loads((ROOT / "preprocessing/data_versions.json").read_text("utf-8-sig"))["networks"]
        for network, h in networks.items():
            print("Checking", network, flush=True)
            check(args.augmented_h5 / (network + "_with_text.h5"), h)
    if args.tests:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
        commands = [[p] for p in sorted((ROOT / "tests").glob("test_*.py"))]
        commands += [[ROOT / p, "--help"] for p in ("run_motag.py","run_analysis.py",
                     "run_experiments.py","paper/reproduce.py","preprocessing/rebuild_text.py")]
        for cmd in commands:
            print("Running", cmd[0].name, flush=True)
            result = subprocess.run([sys.executable, "-B"] + cmd, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode or len(cmd)==1:
                print(result.stdout.decode("utf8", "replace")[-1200:], flush=True)
            if result.returncode:
                errors.append(cmd[0].name)
    if errors:
        sys.exit("FAILED: " + ", ".join(errors))
    print("PASS for requested checks. Paper inputs:", bool(args.paper_inputs),
          "Original:", bool(args.original_networks), "H5:", bool(args.augmented_h5), "CPU tests:", args.tests)


if __name__ == "__main__":
    main()

