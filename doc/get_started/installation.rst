.. _installation:

Installation
============

.. note::

    Here, we only describe the installation of :program:`calorine`.
    If you want to install :program:`GPUMD`, please consult the `GPUMD documentation <https://gpumd.org/>`_


Installation from PyPI
----------------------

Stable versions of :program:`calorine` are provided via `PyPI <https://pypi.org/project/calorine/>`_.
This allows one to install :program:`calorine` using `pip` via::

    pip install calorine --user

:program:`calorine` requires Python 3.10 or later.
The phonon and structure tools need `phonopy <https://phonopy.github.io/phonopy/>`_ and `spglib <https://spglib.readthedocs.io/>`_.
:func:`~calorine.tools.get_entropy` runs on the GPU through `PyTorch <https://pytorch.org/>`_ if it is installed, and shows a progress bar through `tqdm <https://tqdm.github.io/>`_.
The ``additional_features`` extra installs these four packages as well::

    pip install "calorine[additional_features]" --user

The `PyPI` package is provided as a `source distribution <https://packaging.python.org/glossary/#term-Source-Distribution-or-sdist>`_.
As a result, the C++ code has to be compiled as part of the installation, which requires a C++17 compliant compiler to be installed on your system, e.g., `GCC 7 and above <https://gcc.gnu.org/projects/cxx-status.html#cxx17>`_ or `Clang 5 and above <https://clang.llvm.org/cxx_status.html>`_.


Installing the development version
----------------------------------

If installation via pip fails or if you want to use the most recent (development) version you can run::

    pip install --user git+https://gitlab.com/materials-modeling/calorine.git


Rebuilding the C++ extension during development
-------------------------------------------------

If you have cloned the repository and are editing the C++ source under ``src/nepy/``,
rebuild the extension in place rather than reinstalling the package::

    python setup.py build_ext --inplace

This requires a C++17 compliant compiler and, for the Python bindings, `pybind11 <https://pybind11.readthedocs.io/>`_ to be available.
