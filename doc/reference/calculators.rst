.. index::
   single: Function reference; Calculators

ASE calculators
===============

:program:`calorine` provides two ASE calculators for NEP calculations, one that uses the GPU implementation and one that uses the CPU implementation of NEP.
For smaller calculations the CPU calculator is usually more performant.
For very large simulations and for comparison the GPU calculator can be useful as well.
The GPU calculator can also be used to set up molecular dynamics simulations with GPUMD using the :meth:`run_custom_md <calorine.calculators.GPUNEP.run_custom_md>` method.
         
.. currentmodule:: calorine.calculators

CPU calculator
--------------

.. autoclass:: CPUNEP
   :members: set_atoms, get_descriptors, get_dipole_gradient, get_polarizability, get_polarizability_gradient, dftd3, get_born_effective_charges

van der Waals models
~~~~~~~~~~~~~~~~~~~~

The CPU calculator reads NEP models with an environment-dependent van der Waals term, which GPUMD writes as ``model nep_vdw`` when ``nep.in`` carries ``vdw 1``, and which the legacy format of ``nep.txt`` marks as ``nep4_vdw`` or ``nep4_zbl_vdw``.
Such a model carries a second network output ``h`` per atom, which scales the free-atom reference value of the element as ``sqrt(C6) = sqrt(C6_free) * exp(0.1 * h)``.
The network thus learns the dependence of C6 on the environment as a factor on ``C6_free``, which it leaves unchanged at ``h = 0``.
The reference values are those of Tkatchenko and Scheffler (`Phys. Rev. Lett. 102, 073005 (2009) <https://doi.org/10.1103/PhysRevLett.102.073005>`_) and exist for the elements from H to Pu.
GPUMD trains such a model only for these elements, and the CPU calculator raises for a model that names another one.
The resulting ``r^-6`` dispersion energy is summed in reciprocal space.

The :func:`read_model <calorine.nep.read_model>` function reads these models, and the ``vdw`` field of :class:`Model <calorine.nep.model.Model>` marks them.
It also reads the combined charge and van der Waals models, ``model qnep2_vdw`` and in the legacy format ``nep4_charge_vdw`` and ``nep4_zbl_charge_vdw``, which the CPU calculator cannot evaluate.


GPU calculator
--------------

.. autoclass:: GPUNEP
   :members: run_custom_md, set_atoms, set_directory, base_single_point_parameters, command, dftd3, get_born_effective_charges, get_potential_energy_and_stresses_from_file, get_forces_from_file, get_charges_and_becs_from_file
