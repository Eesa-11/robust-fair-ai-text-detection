"""Run the whole project. Safe to stop and restart: finished work is skipped.

    python run_all.py                 # picks a profile for this machine
    python run_all.py --profile cpu   # or gpu8 / gpu4 / smoke
    python run_all.py --check         # quick test of every step, then stop
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = {
    # full fine-tuning on 512 tokens, as in the proposal (GPU with >= 8 GB)
    "gpu8": dict(MAX_LEN=512, TRAIN_LAYERS=12, LR=2e-5, EPOCHS=2, BATCH=16),
    # smaller GPU: full fine-tuning on 256 tokens
    "gpu4": dict(MAX_LEN=256, TRAIN_LAYERS=12, LR=2e-5, EPOCHS=2, BATCH=8),
    # no GPU: only the top 2 RoBERTa layers are trained, on 256 tokens
    "cpu": dict(MAX_LEN=256, TRAIN_LAYERS=2, LR=5e-5, EPOCHS=2, BATCH=16),
    # code test only: the numbers mean nothing
    "smoke": dict(N_SEEDS=2, N_HOLD_OUT=2, MAX_LEN=64, TRAIN_LAYERS=1, EPOCHS=1, AI_PER_FAMILY=20, NATIVE_TRAIN=60,
                  NATIVE_VAL=100, NATIVE_TEST=100, L2_TRAIN=40, L2_VAL=20, L2_TEST=100),
}


def detect():
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    try:
        (torch.ones(2, 2).cuda() @ torch.ones(2, 2).cuda()).cpu()
    except RuntimeError as e:
        sys.exit(f"A GPU was found but PyTorch cannot use it: {e}\nUpdate the NVIDIA driver, or run with --profile cpu")
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)} ({gb:.1f} GB)")
    return "gpu8" if gb >= 7.5 else "gpu4" if gb >= 3.5 else "cpu"


def run(profile):
    # Each profile has its own data and results folders, so settings never mix.
    env = dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTHONIOENCODING="utf-8",
               DET_RESULTS=f"results/{profile}", DET_WORK=f"data/{profile}",
               **{f"DET_{k}": str(v) for k, v in PROFILES[profile].items()})
    work, results = ROOT / "data" / profile, ROOT / "results" / profile
    steps = [
        ("Build dataset", ["src/data.py"], work / "processed" / "dataset.csv"),
        ("GPT-2 perplexity and style features", ["src/features.py"], work / "processed" / "features.csv"),
        ("TF-IDF, perplexity and stylometric baselines", ["src/experiments.py", "classic"], None),
        ("Cache frozen RoBERTa layers", ["src/transformer.py"], None),
        ("Train RoBERTa variants (long, resumable)", ["src/experiments.py", "transformer"], None),
        ("Metrics, tables and figures", ["src/evaluate.py"], None),
    ]
    for i, (name, command, done) in enumerate(steps, 1):
        print(f"\n=== [{profile}] step {i}/{len(steps)}: {name}", flush=True)
        if done is not None and done.exists():
            print("already done")
            continue
        start = time.time()
        if subprocess.run([sys.executable, *command], cwd=ROOT, env=env).returncode:
            sys.exit(f"\nStep failed: {name}. Fix the error above and run again; "
                     "finished work is kept.")
        print(f"finished in {(time.time() - start) / 60:.1f} min")
    print(f"\nAll done. Tables and figures: {results}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=PROFILES)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        # start from scratch, otherwise finished steps would be skipped and not tested
        for folder in (ROOT / "data" / "smoke", ROOT / "results" / "smoke"):
            shutil.rmtree(folder, ignore_errors=True)
    run("smoke" if a.check else a.profile or detect())
