"""Sphinx configuration for DeepRock documentation."""

import os
import sys

# Add repository root to Python path so autodoc can find deeprock
sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------
project = "DeepRock"
copyright = "2026, Discovery Unicamp"
author = "DeepRock Contributors"
release = "0.1.0"
version = "0.1"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
]

# Napoleon settings for NumPy and Google style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = False
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True

# Autodoc settings
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autoclass_content = "class"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "inherited-members": False,
}

# Mock imports for optional external dependencies
autodoc_mock_imports = [
    "segyio",
]

# Templates and static paths
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Source suffix
source_suffix = ".rst"
master_doc = "index"

# -- Options for HTML output -------------------------------------------------
html_theme = "alabaster"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "description": "Standardized benchmark suite for evaluating neural network backbones across geophysical and seismic downstream tasks.",
    "page_width": "1160px",
    "sidebar_width": "290px",
    "fixed_sidebar": True,
    "show_powered_by": False,
    "font_family": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
    "head_font_family": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
    "code_font_family": "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, Courier, monospace",
    "link": "#0969da",
    "link_hover": "#0550ae",
    "code_font_size": "0.88em",
    "body_text": "#1f2328",
    "sidebar_header": "#1f2328",
    "sidebar_text": "#59636e",
    "sidebar_link": "#0969da",
}

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}
