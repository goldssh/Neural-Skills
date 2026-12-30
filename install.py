"""One command to install everything: python install.py          (Python 3.12 or newer; an NVIDIA card with 8 GB to ask questions)
Makes .venv, installs the packages and downloads the two models (about 7 GB in ./models). Safe to run again. --no-models leaves the download out.
The Claude Code plugin needs none of this: python -m nskills export TEXT FOLDER --hook works with Python alone."""
import os, subprocess, sys, venv
ROOT = os.path.dirname(os.path.abspath(__file__))
TORCH = "torch==2.14.0"  # as in requirements.txt; on Windows the plain package has no support for the card


def steps(windows, models=True):
    py = os.path.join(ROOT, ".venv", *(("Scripts", "python.exe") if windows else ("bin", "python")))
    pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
    return ([pip + [TORCH, "--index-url", "https://download.pytorch.org/whl/cu126"]] if windows else []) + [pip + ["-r", os.path.join(ROOT, "requirements.txt")]] + ([[py, os.path.join(ROOT, "download_models.py")]] if models else [])


def main():
    if sys.version_info < (3, 12):
        return "Python 3.12 or newer is needed; this is " + sys.version.split()[0]
    if not os.path.exists(os.path.join(ROOT, ".venv", "pyvenv.cfg")):
        venv.create(os.path.join(ROOT, ".venv"), with_pip=True)
    todo = steps(os.name == "nt", "--no-models" not in sys.argv)
    for i, cmd in enumerate(todo, 1):
        print(f"step {i} of {len(todo)}: {' '.join(cmd[1:])}", flush=True)
        if subprocess.call(cmd, cwd=ROOT):
            return "this step failed; run install.py again to go on"
    print("ready. Activate it with " + (r".venv\Scripts\activate" if os.name == "nt" else "source .venv/bin/activate"))


if __name__ == "__main__":
    sys.exit(main())
