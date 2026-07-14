import os
import sys
from os.path import abspath, dirname, join

def absjoin(*args):
    """Join path components and return an absolute path."""
    return abspath(join(*args))

PROJECT_ROOT = absjoin(abspath(dirname(__file__)), "..", "..", "..")
DATA_DIR = absjoin(PROJECT_ROOT, "data")
LOG_DIR = absjoin(DATA_DIR, "runs")

sys.path.append(PROJECT_ROOT)