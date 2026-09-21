#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import importlib
import re

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.coverage',
    'sphinx.ext.doctest',
    'sphinx.ext.graphviz',
    'sphinx.ext.ifconfig',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinx.ext.todo',
    'sphinx.ext.viewcode',
    'sphinx_autodoc_typehints',
    'sphinx_sitemap',
    'sphinx_design',
    'nbsphinx',
]

graphviz_output_format = 'svg'
templates_path = ['_templates']
default_role = 'code'
source_suffix = {'.rst': 'restructuredtext'}
exclude_patterns = ['**.ipynb_checkpoints']
master_doc = 'index'
pygments_style = 'sphinx'
todo_include_todos = False

# Collect basic information from main module
metadata = importlib.metadata.metadata('calorine')
version = metadata.get('Version', 'n/a')
project = metadata.get('Name', 'n/a')
author = metadata.get('Author', 'n/a')

site_url = 'https://calorine.materialsmodeling.org/'
html_js_files = ['delete_empty_code_blocks.js',
                 'hidden_cells.js']
html_css_files = ['custom.css',
                  'hidden_cells.css']
html_logo = '_static/logo.png'
html_favicon = '_static/logo.ico'
html_static_path = ['_static']
htmlhelp_basename = 'calorinedoc'
intersphinx_mapping = {
    'ase':     ('https://docs.ase-lib.org/', None),
    'numpy':   ('https://numpy.org/doc/stable/', None),
    'scipy':   ('https://scipy.github.io/devdocs/', None),
    'sklearn': ('https://scikit-learn.org/stable', None),
}

# sphinx theme configuration
html_theme = 'pydata_sphinx_theme'
html_theme_options = {
    'secondary_sidebar_items': ['page-toc'],
    'switcher': {
        'json_url': 'https://calorine.materialsmodeling.org/_static/switcher.json',
        'version_match': version,
    },
    'navbar_start': ['navbar-logo', 'version-switcher'],
}
html_sidebars = {
    'get_started': [],
    'credits': [],
    'genindex': [],
}

# Settings for nbsphinx
nbsphinx_execute = 'never'


# A docstring example that cannot run as written, because it needs a model file
# or a populated directory, or that would write a file into the working
# directory, carries an `xdoctest: +SKIP` directive so that `xdoctest calorine`
# passes. The directive addresses the test runner rather than the reader, so it
# is removed before rendering: a line that holds nothing else is dropped, and a
# trailing one is cut off the statement it follows.
_DIRECTIVE_LINE = re.compile(r'^\s*>>> # x?doctest:.*$')
_TRAILING_DIRECTIVE = re.compile(r'\s*# x?doctest:.*$')


def _drop_xdoctest_directives(app, what, name, obj, options, lines):
    lines[:] = [_TRAILING_DIRECTIVE.sub('', line)
                for line in lines if not _DIRECTIVE_LINE.match(line)]


def setup(app):
    app.connect('autodoc-process-docstring', _drop_xdoctest_directives)


# Options for LaTeX output
_PREAMBLE = r"""
\usepackage{amsmath,amssymb}
\renewcommand{\vec}[1]{\boldsymbol{#1}}
\DeclareMathOperator*{\argmin}{\arg\!\min}
\DeclareMathOperator{\argmin}{\arg\!\min}
"""

latex_elements = {
    'preamble': _PREAMBLE,
}
latex_documents = [
    (master_doc, 'calorine.tex', 'calorine Documentation',
     'The calorine developer team', 'manual'),
]


# Options for manual page output
man_pages = [
    (master_doc, 'calorine', 'calorine Documentation',
     [author], 1)
]


# Options for Texinfo output
texinfo_documents = [
    (master_doc, 'calorine', 'calorine Documentation',
     author, 'calorine',
     'A Python package for constructing and sampling neuroevolution potential models',
     'Miscellaneous'),
]
