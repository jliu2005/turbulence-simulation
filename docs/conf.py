"""Sphinx configuration for the turbulence-simulation project.

Build locally with the exact CI command::

    python -m pip install -r requirements.txt
    python -m pip install -r requirements-dev.txt
    sphinx-build -b html -W --keep-going docs docs/_build/html
    python -m http.server --directory docs/_build/html 8000

``-W`` turns every warning into an error, ensuring that
documentation problems are detected during the build.
"""

import sys
from pathlib import Path

# Make the repository root importable for autodoc.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "Turbulence Simulation"
author = "E. Maier, J. Liu, A. Negron"
copyright = "2026, E. Maier, J. Liu and A. Negron"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

# Autodoc configuration.
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_class_signature = "separated"

# NumPy-style docstring configuration.
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True

# Ignore unresolved type references in optional nitpicky builds.
nitpick_ignore = [
    ("py:class", "ndarray"),
    ("py:class", "numpy.ndarray"),
    ("py:class", "np.ndarray"),
    ("py:class", "optional"),
    ("py:class", "array_like"),
    ("py:class", "mapping"),
    ("py:class", "tuple"),
    ("py:class", "bool"),
    ("py:class", "float"),
    ("py:class", "int"),
    ("py:class", "str"),
    ("py:class", "dict"),
    ("py:class", "callable"),
    ("py:class", "psi"),
]

# Exclude generated documentation and archived implementations.
exclude_patterns = ["_build", "legacy", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "Turbulence Simulation"
html_show_sourcelink = True

html_theme_options = {
    "source_repository": "https://github.com/jliu2005/turbulence-simulation",
    "source_branch": "main",
    "source_directory": "docs/",
    "announcement": (
        "APC 524 final project - the front page links one page per member part."
    ),
}
