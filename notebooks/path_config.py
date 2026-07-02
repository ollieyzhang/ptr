"""Shared path & import configuration for the notebooks in this folder.

Import once at the top of any notebook:

    from path_config import *

That gives you all project paths and the episode-listing helpers, and puts the
``insertion_detection`` repo on ``sys.path`` so ``import infer`` / ``data`` /
``preprocess`` / ``scripts...`` work from a notebook.

Every path is derived from this file's location, so the project can be moved or
cloned to another machine without editing anything here.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Sequence

# --- Project layout (all relative to this file) --------------------------------
NOTEBOOKS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = NOTEBOOKS_DIR.parent                       # .../ptr
INSERTION_DIR = PROJECT_ROOT / "libs" / "insertion_detection"

# --- Data: a SINGLE folder where raw + _clean + _contact coexist by suffix -----
DATA_DIR = PROJECT_ROOT / "data" / "episodes"
TRAIN_DIR = DATA_DIR / "train_contact"   # symlinks to labeled *_contact.npz (train.py reads THIS)

# --- Outputs -------------------------------------------------------------------
LOG_DIR = NOTEBOOKS_DIR / "runs"
CFG_PATH = NOTEBOOKS_DIR / "stateful_gru_newpart.yaml"

# --- Suffix convention: clean_wrench.py -> _clean, trim_episode.py -> _contact -
CLEAN_TAG = "_clean"
CONTACT_TAG = "_contact"

# --- The kernel's interpreter, for subprocess calls to repo CLIs ---------------
PYTHON = sys.executable

sys.path.insert(0, str(PROJECT_ROOT))  # so notebooks can import ptr modules immediately
sys.path.append(str(INSERTION_DIR))  # so notebooks can import repo modules immediately


def run(args: Sequence, cwd: Path = INSERTION_DIR, tail: int = 6000):
    """Run a repo CLI (e.g. ``train.py``, ``scripts/*.py``) as a subprocess.

    Prints a tail of stdout (and stderr on failure) and returns the
    ``CompletedProcess``. ``cwd`` defaults to the insertion_detection repo so
    relative script paths and in-repo imports resolve.
    """
    args = [str(a) for a in args]
    print("$", " ".join(args))
    proc = subprocess.run(args, cwd=str(cwd), capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout[-tail:])
    if proc.returncode != 0:
        print("--- STDERR ---\n", proc.stderr[-tail:])
    return proc


# --- Episode-listing helpers (single source of truth for the suffix logic) -----
def list_raw() -> list[Path]:
    """Unprocessed demos: no _clean / _contact tag in the name."""
    return sorted(
        p for p in DATA_DIR.glob("*.npz")
        if CLEAN_TAG not in p.stem and CONTACT_TAG not in p.stem
    )


def list_cleaned() -> list[Path]:
    """Cleaned but not yet trimmed (episode_*_clean.npz)."""
    return sorted(DATA_DIR.glob("*_clean.npz"))


def list_contact() -> list[Path]:
    """Final trimmed episodes to label + train on (episode_*_contact.npz)."""
    return sorted(DATA_DIR.glob("*_contact.npz"))


def unprocessed_for_clean() -> list[Path]:
    """Raw episodes that do not yet have a ``*_clean.npz`` output."""
    return [p for p in list_raw()
            if not (DATA_DIR / f"{p.stem}{CLEAN_TAG}.npz").exists()]


def unprocessed_for_trim() -> list[Path]:
    """Cleaned episodes that do not yet have a ``*_contact.npz`` output."""
    return [p for p in list_cleaned()
            if not (DATA_DIR / f"{p.stem}{CONTACT_TAG}.npz").exists()]


def refresh_train_symlinks() -> list[Path]:
    """(Re)build ``TRAIN_DIR`` as symlinks to the labeled ``*_contact.npz``.

    Keeps the real files (labeled in place) in ``DATA_DIR`` while giving
    ``train.py`` an isolated folder that contains only the final episodes.
    Returns the list of linked paths.
    """
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    for old in TRAIN_DIR.glob("*.npz"):
        old.unlink()
    linked = []
    for p in list_contact():
        link = TRAIN_DIR / p.name
        link.symlink_to(p.resolve())
        linked.append(link)
    return linked


__all__ = [
    "NOTEBOOKS_DIR", "PROJECT_ROOT", "INSERTION_DIR",
    "DATA_DIR", "TRAIN_DIR", "LOG_DIR", "CFG_PATH",
    "CLEAN_TAG", "CONTACT_TAG", "PYTHON",
    "list_raw", "list_cleaned", "list_contact",
    "unprocessed_for_clean", "unprocessed_for_trim",
    "refresh_train_symlinks",
]
