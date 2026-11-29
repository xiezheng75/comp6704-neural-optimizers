"""Recompute the synthetic comparison, its paired analyses and the Optdigits transfer check."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced",
                        help="new or empty output folder (defaults to reproduced/ beside this script)")
    target = parser.parse_args().out.resolve()
    if target.exists() and any(target.iterdir()):
        parser.error(f"{target} contains files; specify a new or empty output folder")
    target.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    for script, folder in [(ROOT/"experiment.py","synthetic"), (ROOT/"paired_analysis.py","synthetic"),
                           (ROOT/"digits/run_digits.py","digits")]:
        print(f"Running {script.name} -> {target/folder}", flush=True)
        subprocess.run([sys.executable,str(script),"--out",str(target/folder)],env=env,check=True)


if __name__ == "__main__":
    main()
