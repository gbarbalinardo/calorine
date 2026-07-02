Runtime configuration
=====================

.. currentmodule:: calorine.env

The runtime behaviour of :program:`calorine` can be tuned through environment
variables. Set them in the shell before running your script:

.. code-block:: bash

   export CALORINE_GPUMD_COMMAND=/path/to/gpumd

Environment variables
----------------------

.. envvar:: CALORINE_GPUMD_COMMAND

   Command used by :class:`GPUNEP <calorine.calculators.GPUNEP>` to invoke
   the ``gpumd`` executable. Set this if ``gpumd`` is not on your ``PATH``,
   for example when running the test suite against a local build.

   Default: ``'gpumd'``.

.. envvar:: CALORINE_NEP_COMMAND

   Command used by :func:`batch_predict_properties
   <calorine.tools.batch_predict_properties>` to invoke the ``nep``
   executable. Set this if ``nep`` is not on your ``PATH``,
   for example when running the test suite against a local build.

   Default: ``'nep'``.

Python API
----------

.. autofunction:: calorine_getenv
