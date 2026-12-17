"""Sphinx configuration for the ptr documentation site.

ptr (../ptr, a sibling directory of this docs site) is run as scripts against
``src/ptr`` on ``sys.path`` -- it is not installed as a package
(``[tool.uv] package = false`` in ptr/pyproject.toml, no ``__init__.py``
anywhere under ``src/``). Autodoc needs the same ``src/`` on ``sys.path`` that
ptr's own modules add manually at import time.
"""

import os
import sys

# -- Path setup --------------------------------------------------------------

_PTR_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ptr"))
_PTR_SRC = os.path.join(_PTR_ROOT, "src")
if _PTR_SRC not in sys.path:
    sys.path.insert(0, _PTR_SRC)
# ptr's own modules import as ``from src.ptr...`` (see e.g.
# src/ptr/rewards/goal_region_reward.py), so the repo root must also be on the
# path for those absolute imports to resolve during autodoc import.
if _PTR_ROOT not in sys.path:
    sys.path.insert(0, _PTR_ROOT)

# -- Project information ------------------------------------------------------

project = "Online RL on TZKM"
copyright = "TRI"
author = "ptr contributors"
release = "0.1.0"  # from ptr/pyproject.toml [project].version

# -- General configuration ----------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_togglebutton",
    "sphinxcontrib.mermaid",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "deflist",
    "colon_fence",
    "html_image",
]

# Equation labels / cross-references (MyST + Sphinx numbered math).
myst_heading_anchors = 3
numfig = True
math_numfig = True

autosummary_generate = True
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "_planning",
    "README.md",
    "claude",
    ".venv-docs",
]

# -- Options for HTML output --------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "github_url": "https://github.com/YanXhangTRI/ptr",
    "show_toc_level": 2,
    "navigation_with_keys": True,
    # Categories (Getting Started, System Concepts, ...) live in the left
    # sidebar (see _templates/sidebar-nav-bs.html), not the top navbar.
    "navbar_center": [],
    "show_nav_level": 2,
}

# Render the full toctree (including top-level categories) in the left
# sidebar on every page -- theme default.
html_sidebars = {
    "**": ["sidebar-nav-bs"],
}

html_title = "Online RL on TZKM"

# Imported reference notes jump from H1 to H3 in places.
suppress_warnings = ["myst.header"]
