.. index::
   single: Function reference; NEP interface

NEP interface
=============

Training IO
-----------
:program:`calorine` provides a number of functions for preparing input files for training NEP models, including in particular the :func:`setup_training <calorine.nep.setup_training>` function.
There are also several functions for analyzing the training process, including, e.g., the :func:`read_loss <calorine.nep.read_loss>`, :func:`read_structures <calorine.nep.read_structures>`, and :func:`get_parity_data <calorine.nep.get_parity_data>` functions.

.. autofunction:: calorine.nep.get_parity_data
.. autofunction:: calorine.nep.read_loss
.. autofunction:: calorine.nep.read_nepfile
.. autofunction:: calorine.nep.read_structures
.. autofunction:: calorine.nep.setup_fine_tuning_nep89
.. autofunction:: calorine.nep.setup_training
.. autofunction:: calorine.nep.write_nepfile
.. autofunction:: calorine.nep.write_structures

Correcting per-species energy offsets
--------------------------------------
A per-species energy-reference shift can be determined with :func:`determine_energy_offsets <calorine.nep.determine_energy_offsets>` and applied to the target energies of a set of structures with :func:`apply_energy_offsets <calorine.nep.apply_energy_offsets>`, e.g., to correct an energy-scale mismatch before fine-tuning a reference model such as NEP89 on data from a different reference method, or to obtain isolated-atom-style reference energies before training a model from scratch.
This can also be useful when the reference data exhibit a large spread in energies, which can lead to ill-behaved training.
This is, for example, the case for all-electron DFT codes such as FHI-aims and Wien2k, for which the spread in total energies can reach thousands of eV per atom.

.. autofunction:: calorine.nep.determine_energy_offsets
.. autofunction:: calorine.nep.apply_energy_offsets

Evaluating models
-----------------
TNEP models allow one to represent tensorial properties such as dipole moment, susceptibility, or polarizability.
To test and analyze these models :program:`calorine` provides several specialized functions, which can also be used to implement extended Hamiltonians.

.. autofunction:: calorine.nep.get_dipole
.. autofunction:: calorine.nep.get_dipole_gradient
.. autofunction:: calorine.nep.get_polarizability
.. autofunction:: calorine.nep.get_polarizability_gradient
.. autofunction:: calorine.nep.get_potential_forces_and_virials

Inspecting NEP models
---------------------
Once a model has been trained it can be analyzed in more detail.
To this end, there are functions for accessing the descriptors, the latent space, or to load the entire model.
The latter function (:func:`read_model <calorine.nep.read_model>`) returns a :class:`Model <calorine.nep.model.Model>` object, which contains the entire information about this model.
It is thereby possible not only to query but to manipulate the model and write the result back to disk.

.. autofunction:: calorine.nep.get_descriptors
.. autofunction:: calorine.nep.get_latent_space
.. autofunction:: calorine.nep.read_model

:func:`read_model <calorine.nep.read_model>` reads potentials, charge-aware potentials, dipole and polarizability models, temperature models, and models with two hidden layers.
It refuses a temperature model with two hidden layers, which ``nep`` evaluates with one hidden layer.
A temperature model has the :attr:`model_type <calorine.nep.model.Model.model_type>` ``'temperature'``.
It predicts the free energy and takes the temperature as the last input of the network, after the descriptor components.
A model with two hidden layers holds the number of neurons in the second one in :attr:`n_neuron_second_layer <calorine.nep.model.Model.n_neuron_second_layer>`.
For both kinds of models :program:`calorine` supports file input and output, meaning ``nep.txt``, ``nep.restart`` and the model keywords of ``nep.in``, together with :meth:`set_restart_sigma <calorine.nep.model.Model.set_restart_sigma>` and :meth:`initialize_parameters <calorine.nep.model.Model.initialize_parameters>`.
Temperature models are supported throughout, as described below, while a model with two hidden layers is limited to file input and output.
The CPU implementation, meaning :class:`CPUNEP <calorine.calculators.CPUNEP>`, :func:`get_descriptors <calorine.nep.get_descriptors>` and the other functions that evaluate a model on the CPU, raises a :class:`ValueError` for a model with two hidden layers.
It evaluates a temperature model at the temperature given by the ``temperature`` argument, which takes precedence over ``atoms.info['temperature']``.
The calculators report the free energy as both ``energy`` and ``free_energy``, and the forces and the stress are its derivatives at fixed temperature.
The descriptor of a temperature model, as returned by :func:`get_descriptors <calorine.nep.get_descriptors>`, leaves out the temperature input.
:class:`GPUNEP <calorine.calculators.GPUNEP>` raises a :class:`ValueError` for a model with two hidden layers, since ``gpumd`` reads one hidden layer.
``gpumd`` takes the temperature input of a temperature model from the target temperature of the ensemble.
The single point of :class:`GPUNEP <calorine.calculators.GPUNEP>` therefore runs as ``nvt_ber`` at the temperature, which has to be positive, and :meth:`run_custom_md <calorine.calculators.GPUNEP.run_custom_md>` takes it from the ensemble in its parameters.

Modifying NEP models
--------------------
A loaded :class:`Model <calorine.nep.model.Model>` can be modified and written back to disk.
Each of the methods below returns a new model and leaves the one it was called on untouched, so calls can be chained.
Species can be added, removed, or filtered via
:meth:`add_species <calorine.nep.model.Model.add_species>`,
:meth:`remove_species <calorine.nep.model.Model.remove_species>`, and
:meth:`keep_species <calorine.nep.model.Model.keep_species>`.
The species order can be permuted via :meth:`reorder <calorine.nep.model.Model.reorder>` to align two models used jointly by GPUMD.
The network architecture can be extended or reduced via
:meth:`augment <calorine.nep.model.Model.augment>` and
:meth:`prune <calorine.nep.model.Model.prune>`.
These two methods also cover two architectural special cases.
A ``potential`` model can be promoted to a charge-aware ``potential_with_charges`` (qNEP) model by passing ``charge_head=True`` together with the desired :attr:`charge_mode <calorine.nep.model.Model.charge_mode>` (``1`` or ``2``, selecting between two Ewald-summation variants).
Higher-body descriptor terms (``has_q_112``, ``has_q_123``, ``has_q_233``, ``has_q_134``) can be added or removed alongside the angular cutoff order (:attr:`l_max_3b/4b/5b <calorine.nep.model.Model.l_max_3b>`).
``add_species``, ``remove_species``, ``keep_species``, ``reorder``, ``augment`` and ``prune`` support models with one hidden layer, and raise a :class:`ValueError` for a model with two hidden layers.
They keep the temperature input of a temperature model as the last column of ``w0``, after the descriptor components.

``add_species`` and ``augment`` require the optimizer state of the model (:attr:`restart_parameters <calorine.nep.model.Model.restart_parameters>`, the SNES mean/sigma values) to already be loaded, since they must extend it with entries for the parameters they create.
This state is read alongside ``nep.txt`` by passing ``restart_file=...`` to :func:`read_model <calorine.nep.read_model>` (or via a separate call to :meth:`Model.read_restart <calorine.nep.model.Model.read_restart>`).
It is written back out via the same ``restart_file`` argument to :meth:`Model.write <calorine.nep.model.Model.write>`, or explicitly via :meth:`Model.write_restart <calorine.nep.model.Model.write_restart>`.

None of ``add_species``, ``remove_species``, ``keep_species``, ``augment``, or ``prune`` ever assign a sigma value themselves.
Parameters that already existed keep their exact prior ``mu``/``sigma``.
Parameters newly created by ``add_species``/``augment`` get an initialized ``mu`` but an *unset* (``NaN``) sigma.
:meth:`Model.write_restart <calorine.nep.model.Model.write_restart>` refuses to write while any sigma is unset.
:meth:`Model.set_restart_sigma <calorine.nep.model.Model.set_restart_sigma>` is the single method that assigns sigma values.
It supports several strategies (``scale_mu``, ``constant``, ``scale_sigma``, ``uniform``, ``normal``), restricted by ``target`` (``'unset'``/``'set'``/``'all'``) and optionally by ``species``/``component``.
Typical recipes:

- Fill in the gaps after ``add_species``/``augment``:
  ``model.add_species(['X']).set_restart_sigma()``
- Bootstrap a restart from a plain ``nep.txt`` (``restart_parameters is None``):
  ``model.set_restart_sigma()``
- Re-open sigma for the existing parameters after ``remove_species``/``prune``:
  ``model.remove_species([...]).set_restart_sigma(target='all')``
- Freeze the descriptor, train only the network weights:
  ``model.set_restart_sigma(strategy='constant', value=0.0, component='descriptor', target='all')``

Parameter *values* are assigned by :meth:`Model.initialize_parameters <calorine.nep.model.Model.initialize_parameters>`, which is the counterpart of ``set_restart_sigma`` and never touches a sigma.
It draws the selected parameters from a distribution (``uniform``, ``constant``, or ``normal``) and accepts the same ``target``/``species``/``component`` selectors as :meth:`Model.set_restart_sigma <calorine.nep.model.Model.set_restart_sigma>`, writing both the values of the model itself and the corresponding ``mu`` entries of the restart.
The main use is to give the parameters created by ``augment`` a starting point other than zero:

.. code-block:: python

   model.augment(n_neuron=40) \
        .initialize_parameters(strategy='uniform', low=-1, high=1, seed=42) \
        .set_restart_sigma(strategy='constant', value=0.0, target='set') \
        .set_restart_sigma(target='unset')

``initialize_parameters`` has to come before the ``set_restart_sigma`` call that fills the unset sigma values, since an unset sigma is what marks a parameter as new.
Initializing the values first also makes the default sigma strategy meaningful for those parameters, because ``scale_mu`` computes ``sigma = max(floor, factor * |mu|)``, which is just the floor as long as ``mu`` is zero.

``sqrt_epsilon_infinity`` is the one parameter that is explicitly excluded from any strategy.
Every other parameter may take any value, but ``sqrt_epsilon_infinity`` is the square root of the effective high-frequency dielectric constant, so a random value drawn from ``U(-1, 1)`` is usually not a good starting point.
It is also the one parameter that ``augment`` does not start from zero.
Choose its starting value through the ``sqrt_epsilon_infinity`` argument of ``augment`` instead, which defaults to 1 and rejects non-positive values:

.. code-block:: python

   model.augment(charge_head=True, sqrt_epsilon_infinity=1.0)

How many parameters each step affects can be read off the model.
:attr:`n_frozen_parameters <calorine.nep.model.Model.n_frozen_parameters>` counts the parameters with a sigma of zero and :attr:`n_unset_parameters <calorine.nep.model.Model.n_unset_parameters>` those with an unset sigma.
Both are ``None`` when ``restart_parameters`` is not loaded, and both are included in the printed representation of the model.
:attr:`parameter_counts <calorine.nep.model.Model.parameter_counts>` breaks the same numbers down by category, using the same categories as the ``component`` argument, which shows how many parameters a component-restricted call reaches.
It also works without ``restart_parameters``, in which case it reports the parameters of the model itself and only the totals per category, since there are then no sigma values to split on.

See the :doc:`Modifying NEP models tutorial </get_started/nep_model_modification>` for
worked examples.

Writing the training input for a modified model
-----------------------------------------------
Continuing the training of a modified model requires a ``nep.in`` file that describes the same architecture as the ``nep.txt`` file written by :meth:`Model.write <calorine.nep.model.Model.write>`.
The ``nep`` executable checks the two against each other and refuses to run if they disagree, so a ``nep.in`` carried over unchanged from before a call to :meth:`augment <calorine.nep.model.Model.augment>` or :meth:`add_species <calorine.nep.model.Model.add_species>` is an error rather than an inconvenience.

:meth:`Model.write_nepfile <calorine.nep.model.Model.write_nepfile>` takes every keyword that describes the model from the model itself, so the file it writes agrees with the model by construction::

    model.write('nep.txt')
    model.write_nepfile('nep.in')

The keywords covered this way are ``version``, ``model_type``, ``type``, ``cutoff``, ``n_max``, ``basis_size``, ``l_max`` and ``neuron``, together with ``zbl`` and ``use_typewise_cutoff_zbl`` for a model with ZBL repulsion, and ``charge_mode`` for a charge-aware model.
``neuron`` carries the number of neurons in both hidden layers for a model with two, and ``model_type`` is 3 for a temperature model.
They are also available on their own via :attr:`Model.training_parameters <calorine.nep.model.Model.training_parameters>`.

A file written like that carries no training parameters at all, since the model does not record them.
To keep the ones from an earlier run, read that ``nep.in`` with :func:`read_nepfile <calorine.nep.read_nepfile>` and pass the result along::

    parameters = read_nepfile('previous/nep.in')
    model.write_nepfile('nep.in', parameters)

Keywords such as ``generation``, ``batch``, ``population``, ``lambda_e`` and ``type_weight`` are then passed through unchanged.
Keywords that describe the model are taken from the model instead, and a warning names each value that was discarded, since such a value belongs to whichever model that file was written for.
A keyword that does not apply to the model at all is removed rather than carried over, which is the case that makes a hand-merged file inconsistent most easily: a ``zbl`` line left behind for a model without ZBL repulsion, or a ``charge_mode`` line left behind for a model without charges.

``nep`` rejects ``mode``, and a supplied ``mode`` is replaced by ``model_type`` from the model.

Two keywords are only partly determined by the model.
The ``flip_charge`` value that may follow the mode on the ``charge_mode`` line configures the training run, so it is kept while the mode itself comes from the model.
``use_typewise_cutoff_zbl`` may appear without a value, which requests the default factor of 0.7.

Two ZBL states cannot be expressed in ``nep.in`` at all, and each is reported with a warning rather than written out wrongly.
A flexible ZBL potential is requested by placing a ``zbl.in`` file next to ``nep.in`` rather than through a keyword.
ZBL cutoffs whose inner value is not half the outer one have no ``nep.in`` spelling, and the outer value alone is written.

NEP model class
---------------
.. autoclass:: calorine.nep.model.Model
   :members:
