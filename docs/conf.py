"""Sphinx configuration for the turbulence-simulation project.

Build locally with the exact CI command::

    python -m pip install -r requirements.txt   # autodoc imports the modules
    python -m pip install -r requirements-dev.txt
    sphinx-build -b html -W --keep-going docs docs/_build/html
    python -m http.server --directory docs/_build/html 8000

``-W`` turns every warning into an error, which is what keeps the published site
honest: a broken cross-reference or a malformed table fails the build instead of
silently disappearing from the page.
"""

import importlib.util
import os
import sys

# autodoc imports the project's modules, so the repository root has to be
# importable without installing the package first.
sys.path.insert(0, os.path.abspath(".."))

# docs/wall_bounded_2d.rst documents src.ns2d_walls and src.solver2d, which live
# on the 2D wall branch (PR #5) and are not on main yet. autodoc of an
# unimportable module is a warning, and CI builds with -W, so the page would fail
# the whole documentation build. See setup() at the bottom of this file.
WALL_MODULES = ("src.ns2d_walls", "src.solver2d")
WALL_DOCS_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in WALL_MODULES
)

# Marker in docs/wall_bounded_2d.rst; everything from it to the end of the file
# depends on those modules.
WALL_API_MARKER = ".. WALL-AUTOMODULES-BEGIN"

project = "Turbulence Simulation"
author = "E. Maier, J. Liu, A. Negron"
copyright = "2026, E. Maier, J. Liu and A. Negron"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # numpydoc-style docstrings, which is what we write
    "sphinx.ext.viewcode",  # [source] links on every object
]

# Every module documented here imports numpy (and scipy/matplotlib for the
# postprocessing pipeline); there are no mocks, because the CI job installs
# requirements.txt before building.
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_class_signature = "separated"

napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True

# numpydoc turns every "name : ndarray" line into a :class: link, and there is no
# target for those bare words. CI builds with -W only, where these are not
# warnings; they are listed so that a stricter local `sphinx-build -n` run is
# readable. (Do not add -n to CI: the wall solver's docstring fields need
# tidying in src/ns2d_walls.py first, and that is its author's call.)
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

# docs/legacy is the frozen pre-refactor implementation, kept as a readable
# reference. It is never imported and never documented.
exclude_patterns = ["_build", "legacy", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "Turbulence Simulation"
html_show_sourcelink = True

# Furo turns these into the "Edit this page" / repository links in the sidebar;
# no template files or extra assets are needed, which keeps the build hermetic.
html_theme_options = {
    "source_repository": "https://github.com/jliu2005/turbulence-simulation",
    "source_branch": "main",
    "source_directory": "docs/",
    "announcement": (
        "APC 524 final project - the front page links one page per member part."
    ),
}

WALL_DOCS_PENDING_NOTE = """

.. note::

   The API reference and the test inventory for this part are not in this build:
   ``src.ns2d_walls`` and ``src.solver2d`` are still on the wall-solver pull
   request, so those modules are not on the branch this page was built from. The
   design, the three benchmarks and the commands that reproduce every committed
   figure above all stand as written.
"""


def setup(app):
    """Drop the wall API blocks when their modules are not importable.

    The alternative - naming the page in ``exclude_patterns`` - cannot work here,
    because ``docs/index.rst`` still lists it in its toctree and Sphinx reports
    ``toctree contains reference to excluded document``, which ``-W`` turns into a
    failed build. Gating the content instead of the file keeps the page in the
    navigation on every branch, which is what the front page promises.

    Once the wall solver is merged to main, delete this hook together with the
    WALL_MODULES block above and the marker in docs/wall_bounded_2d.rst.
    """
    if WALL_DOCS_AVAILABLE:
        return

    def hide_pending_api(_app, docname, source):
        if docname == "wall_bounded_2d" and WALL_API_MARKER in source[0]:
            prose, _sep, _api = source[0].partition(WALL_API_MARKER)
            source[0] = prose.rstrip() + WALL_DOCS_PENDING_NOTE

    app.connect("source-read", hide_pending_api)
