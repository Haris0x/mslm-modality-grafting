"""Kaggle helper for notebooks/<name>/ folders (each holds the .ipynb and kernel-metadata.json).

Usage (from the repository root):
    python scripts/kaggle/kg.py push   <notebook_dir>            # new version, runs as a background commit
    python scripts/kaggle/kg.py status <notebook_dir>
    python scripts/kaggle/kg.py output <notebook_dir> [regex]    # downloads into results/<cycleN_NN>/
    python scripts/kaggle/kg.py pull   <notebook_dir>            # Kaggle copy -> <notebook_dir>/kaggle_latest.ipynb

Authentication: token in ~/.kaggle/access_token (KGAT_ format).
HF_TOKEN must be attached once per notebook in the Kaggle editor (Add-ons -> Secrets).
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXE = Path.home() / "AppData/Roaming/Python/Python311/Scripts/kaggle.exe"
KAGGLE = shutil.which("kaggle") or str(DEFAULT_EXE)


def kaggle(*args):
    print("kaggle", " ".join(args), flush=True)
    return subprocess.run([KAGGLE, *args], check=True)


def meta(nb_dir):
    return json.load(open(nb_dir / "kernel-metadata.json"))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd, nb_dir = sys.argv[1], (ROOT / sys.argv[2]).resolve()
    ref = meta(nb_dir)["id"]
    if cmd == "push":
        kaggle("kernels", "push", "-p", str(nb_dir))
    elif cmd == "status":
        kaggle("kernels", "status", ref)
    elif cmd == "output":
        dest = ROOT / "results" / "_".join(nb_dir.name.split("_")[:2])   # cycle1_06_harness... -> cycle1_06
        dest.mkdir(parents=True, exist_ok=True)
        args = ["kernels", "output", ref, "-p", str(dest), "-o"]
        if len(sys.argv) > 3:
            args += ["--file-pattern", sys.argv[3]]
        kaggle(*args)
    elif cmd == "pull":
        with tempfile.TemporaryDirectory() as tmp:
            kaggle("kernels", "pull", ref, "-p", tmp)
            src = next(Path(tmp).glob("*.ipynb"))
            shutil.copy2(src, nb_dir / "kaggle_latest.ipynb")
        print("saved", nb_dir / "kaggle_latest.ipynb")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
