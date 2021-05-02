:program:`calorine`
*******************

:program:`calorine` is a small Python module for managing :program:`GPUMD` simulations.
It provides IO functions for organizing :program:`GPUMD` into ASE databases as well as functions for their analysis.


IO functions
============

There are functions for reading individual ``kappa.out`` and ``thermo.out`` files (:func:`calorine.io.read_kappa` and :func:`calorine.io.read_thermo`), series of those files (:func:`calorine.io.read_kappas` and :func:`calorine.io.read_thermos`) as well as configuration files (:func:`calorine.io.read_settings`) and atomic structures (:func:`calorine.io.read_structure`).

When organizing results from many runs it is recommended to use ASE databases.
:program:`calorine` provides specific functions for this purpose (:func:`calorine.io.update_database` and :func:`calorine.io.read_from_database`).
For these functions to operate smoothly the :program:`GPUMD` runs ought to be organized in a directory structured as follows::

    <runpath>
    ├── xyz.in
    ├── run.in
    ├── 01
    │   ├── kappa.out
    │   └── thermo.out
    ├── 02
    │   ├── kappa.out
    │   └── thermo.out
    ├── 03
    │   ├── kappa.out
    │   └── thermo.out
    ⋮

The subdirectory names (``01``, ``02`` ... in the example above) are imaterial.
Alternatively one can also read the settings from a Python module (named ``config``) instead of the :program:`GPUMD` configuration file (named ``run.in``).

The :func:`calorine.io.update_database` function parses such a directory structure and turns it into a database entry::

    index = update_database('runs.db', 'gpumd_runs/T300')

The entry can be subsequently read and unpacked using the :func:`calorine.io.read_from_database` function as follows::

   db = connect('runs.db')
   row = db.get(id=1)
   settings, kappas, thermos = read_from_database(row)


Analysis functions
==================

Several functions are available for plotting results (see, e.g., :func:`calorine.analysis.plot_kappas_with_average`).
These functions are primarily intended to be used for quick visualizations, e.g., in a jupyter notebook::

    plot_kappas_with_average(kappas)

There is also a function to obtain averages over many runs (:func:`calorine.analysis.get_run_average`), which takes care of computing correlation lengths and producing error estimates::

    get_run_average(kappas, nequil=300)


.. toctree::
   :maxdepth: 2
   :caption: Function reference

   io
   analysis
