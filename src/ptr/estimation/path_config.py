"""Shared path & import configuration for this folder.

Import once at the top of any notebook:

    from path_config import *

That gives you all project paths.

Every path is derived from this file's location, so the project can be moved or
cloned to another machine without editing anything here.
"""
from __future__ import annotations

import subprocess
import os
import sys
from pathlib import Path
from typing import Sequence
from os.path import join, abspath, dirname

# merge absolute path
def absjoin(*args):
    return abspath(join(*args))

# --- Project layout (all relative to this file) --------------------------------
ESTIMATION_DIR = absjoin(dirname(__file__))
PROJECT_ROOT = absjoin(ESTIMATION_DIR, '../../../')              # .../ptr

sys.path.append(PROJECT_ROOT)
print(f"Project root: {PROJECT_ROOT}")