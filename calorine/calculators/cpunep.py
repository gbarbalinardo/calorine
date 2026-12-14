import contextlib
import os
from tempfile import TemporaryFile
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes, compare_atoms
from ase.stress import full_3x3_to_voigt_6_stress

import _nepy
from calorine.nep.model import _check_model_is_supported, _get_nep_contents, \
    _require_one_hidden_layer
from calorine.nep.nep import _check_components_polarizability_gradient, \
        _polarizability_gradient_to_3x3, _require_cell_vectors_along_periodic_directions, \
        _require_temperature_model, _resolve_temperature, _temperature_system_changes
from calorine.nep.tensor_conventions import reduced6_to_full_3x3
from ._dftd3 import ParameterCheckMixin, dftd3_values, parse_dftd3


class CPUNEP(ParameterCheckMixin, Calculator):
    """This class provides an ASE calculator for `nep_cpu`,
    the in-memory CPU implementation of GPUMD.

    Potential, dipole, polarizability and qNEP models are read, as are van der Waals models,
    ``model nep_vdw`` in format 1 of ``nep.txt`` and ``nep4_vdw`` and ``nep4_zbl_vdw`` in the
    legacy format.

    A direction along which ``atoms.pbc`` is ``False`` has no periodic images, and an atom may
    lie outside the cell along it.
    The cell may have no vector along such a direction, and is then completed by ASE.
    A cell with fewer than three vectors has no volume, and the calculator then gives no stress.
    A periodic direction requires a cell vector.
    The Ewald sum of a qNEP model and the dispersion sum of a van der Waals model run over the
    images in all three directions.
    Such a model raises :class:`ValueError` for a structure that is not periodic in all three
    directions.
    Evaluate a molecule or a slab with such a model by setting ``atoms.pbc = True`` and adding
    vacuum along the directions that are not periodic.

    A van der Waals model adds its dispersion term to the energy, forces and stress.
    That term is a reciprocal-space sum whose cost grows as the number of atoms times the
    volume of the cell, so it is slow for large cells and for a molecule in a large box.
    It is periodic, so the energy of a molecule depends on the size of the box.
    The per-atom energies and stresses assign each atom its own contribution to the dispersion
    sum.
    GPUMD divides that sum equally among the atoms, so only the totals agree with GPUMD.

    Parameters
    ----------
    model_filename : str
        Path to file in ``nep.txt`` format with model parameters.
        The model is fixed when the calculator is created, and :func:`set` raises
        :class:`ValueError` for a different file.
    atoms : Atoms
        Atoms to attach the calculator to
    label : str
        Label for this calculator
    debug : bool, optional
        Flag to toggle debug mode. Prints GPUMD output. Defaults to False.
    dftd3 : dict, optional
        Settings for the DFT-D3 dispersion correction with Becke-Johnson damping, added to the
        energy, forces and virials of a potential model.
        A van der Waals model is refused, since it carries its own dispersion term.
        The keys are ``functional``, ``potential_cutoff`` and ``coordination_number_cutoff``,
        the cutoffs in Å, for example ``dict(functional='pbe', potential_cutoff=12,
        coordination_number_cutoff=6)``.
        The coordination number cutoff must not exceed the potential cutoff.
        An unsupported functional raises :class:`ValueError`.
        The settings are stored in ``parameters['dftd3']`` with the functional in lower case
        and the cutoffs as floats, and :func:`set` changes them.
        The energy is truncated at the potential cutoff without a switching function, as in
        GPUMD.
        Energy and forces change by a step as a pair crosses it, about 1e-4 eV per pair at
        12 Å, and a molecular dynamics run does not conserve the energy exactly.
        Place the potential cutoff between neighbor shells.
        A cutoff on a shell includes or excludes the whole shell depending on rounding, which
        makes the energy of a crystal depend on the supercell it is computed in.
        Defaults to None.
    temperature : float, optional
        Temperature in K, the last input of the network of a temperature model.
        Takes precedence over ``atoms.info['temperature']``, one of which a temperature model
        requires.
        A temperature model predicts the free energy at this temperature, which it reports as
        both ``energy`` and ``free_energy``, and the forces and the stress are its derivatives
        at fixed temperature.
        Defaults to None.

    Raises
    ------
    FileNotFoundError
        Raises :class:`FileNotFoundError` if :attr:`model_filename` does not point to a valid file.
    ValueError
        Raises :class:`ValueError` if no atoms are attached when energies and forces are
        requested.
        Raises :class:`ValueError` for a model with two hidden layers, a combined charge and van
        der Waals model, and a temperature given for a model other than a temperature model.
    RuntimeError
        Raises :class:`RuntimeError` on the first calculation if the model file is malformed
        or of an unsupported kind, or if a van der Waals model names an element outside the
        range H to Pu.

    Example
    -------

    >>> # xdoctest: +SKIP
    >>> calc = CPUNEP('nep.txt')
    >>> atoms.calc = calc
    >>> atoms.get_potential_energy()
    """

    base_implemented_properties = [
        'energy',
        'energies',
        'forces',
        'stress',
        'stresses',
    ]
    default_parameters = dict(dftd3=None)
    debug = False
    nepy = None
    natoms = None
    _nepy_atoms = None
    _nepy_temperature = None

    def __init__(
        self,
        model_filename: str,
        atoms: Atoms | None = None,
        label: str | None = None,
        debug: bool = False,
        dftd3: dict[str, Any] | None = None,
        temperature: float | None = None,
    ):
        self.debug = debug

        if not os.path.exists(model_filename):
            raise FileNotFoundError(f'{model_filename} does not exist.')
        self.model_filename = str(model_filename)

        # Get model type from first row in nep.txt
        _require_one_hidden_layer(self.model_filename)
        header, _ = _get_nep_contents(self.model_filename)
        self.model_type = header['model_type']
        self.supported_species = set(header['types'])
        self.nep_version = header['version']
        _require_temperature_model(self.model_type, temperature)

        self._is_vdw_model = header['vdw']

        _check_model_is_supported(header)

        # Set implemented properties -- not use class-level property
        # to avoid leaking state between calculator instances.
        self.implemented_properties = list(self.base_implemented_properties)
        if 'charge' in self.model_type:
            # Only available for charge models
            self.implemented_properties.extend(
                ['charges', 'born_effective_charges'])
        elif self.model_type == 'dipole':
            # Only available for dipole models
            self.implemented_properties = ['dipole']
        elif self.model_type == 'polarizability':
            # Only available for polarizability models
            self.implemented_properties = ['polarizability']
        elif self.model_type == 'temperature':
            self.implemented_properties.append('free_energy')

        # Checked before Calculator.__init__ attaches the calculator to the structure, and again
        # by set.
        dftd3 = self._check_dftd3(dftd3)

        # Initialize atoms, results and nepy - note that this is also done in Calculator.__init__()
        if atoms is not None:
            self.set_atoms(atoms)
        parameters = {'model_filename': self.model_filename, 'dftd3': dftd3}
        if temperature is not None:
            parameters['temperature'] = temperature
        Calculator.__init__(self, label=label, atoms=atoms, **parameters)
        if atoms is not None:
            self._setup_nepy()

    def __str__(self) -> str:
        def indent(s: str, i: int) -> str:
            s = '\n'.join([i * ' ' + line for line in s.split('\n')])
            return s

        parameters = '\n'.join(
            [f'{key}: {value}' for key, value in self.todict().items()]
        )
        parameters = indent(parameters, 4)
        using_debug = '\nIn debug mode' if self.debug else ''

        s = f'{self.__class__.__name__}\n{parameters}{using_debug}'
        return s

    def _check_parameters(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Validate the keyword arguments of ``set`` and return them in normalized form."""
        if 'model_filename' in kwargs:
            model_filename = kwargs['model_filename']
            if not (os.path.exists(model_filename)
                    and os.path.samefile(model_filename, self.model_filename)):
                raise ValueError(f'The model is fixed when the calculator is created, as '
                                 f'{self.model_filename}. Create a new calculator for '
                                 f'{model_filename}.')
            # Another spelling of the same file is no change.
            kwargs['model_filename'] = self.model_filename
        if 'dftd3' in kwargs:
            kwargs['dftd3'] = self._check_dftd3(kwargs['dftd3'])
        _require_temperature_model(self.model_type, kwargs.get('temperature'))
        return kwargs

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """Returns the changes to ``atoms`` since the last calculation, including a change of
        ``atoms.info['temperature']`` for a temperature model, which ASE does not compare.
        """
        return Calculator.check_state(self, atoms, tol) + _temperature_system_changes(
            self.model_type, self.atoms, atoms)

    def _get_temperature(self) -> float | None:
        """Returns the temperature input of a temperature model in K, and None for any other
        model."""
        if self.model_type != 'temperature':
            return None
        return _resolve_temperature(self.atoms, self.parameters.get('temperature'))

    def _check_dftd3(self, dftd3: dict[str, Any] | None) -> dict[str, Any] | None:
        """Validate DFT-D3 settings for this model and return them in normalized form."""
        dftd3 = parse_dftd3(dftd3)
        if dftd3 is None:
            return None
        if dftd3['coordination_number_cutoff'] > dftd3['potential_cutoff']:
            raise ValueError('The coordination number cutoff '
                             f'({dftd3["coordination_number_cutoff"]} Å) must not exceed the '
                             f'potential cutoff ({dftd3["potential_cutoff"]} Å).')
        if self.model_type != 'potential':
            raise ValueError('The DFT-D3 dispersion correction is available for a potential '
                             f'model, and this model is of type {self.model_type}.')
        if self._is_vdw_model:
            raise ValueError('The DFT-D3 dispersion correction is not available for a van der '
                             'Waals model, which carries its own dispersion term.')
        # The extension holds the parameter table, and with it the supported names.
        _nepy.check_dftd3_functional(dftd3['functional'])
        return dftd3

    def _setup_nepy(self):
        """
        Creates an instance of the NEPY class and attaches it to the calculator object.
        The output from `nep.cpp` is only written to STDOUT if debug == True
        """
        self._validate_atoms()

        natoms = len(self.atoms)
        self.natoms = natoms
        c = self.atoms.get_cell(complete=True).flatten()
        cell = [c[0], c[3], c[6], c[1], c[4], c[7], c[2], c[5], c[8]]
        symbols = self.atoms.get_chemical_symbols()
        positions = list(
            self.atoms.get_positions().T.flatten()
        )  # [x1, ..., xN, y1, ... yN,...]
        masses = self.atoms.get_masses()

        # Disable output from C++ code by default
        if self.debug:
            self.nepy = _nepy.NEPY(
                self.model_filename, self.natoms, cell, symbols, positions, masses
            )
        else:
            with TemporaryFile('w') as f:
                with contextlib.redirect_stdout(f):
                    self.nepy = _nepy.NEPY(
                        self.model_filename,
                        self.natoms,
                        cell,
                        symbols,
                        positions,
                        masses,
                    )
        self._update_pbc()
        self._nepy_atoms = self.atoms.copy()
        # _sync_nepy sets the temperature, which may be given only after construction.
        self._nepy_temperature = None

    def _check_species(self, atoms: Atoms):
        """Checks that a structure only contains species covered by the model.

        Parameters
        ----------
        atoms : Atoms
            Structure to check
        """
        species_in_atoms_object = set(np.unique(atoms.get_chemical_symbols()))
        if not species_in_atoms_object.issubset(self.supported_species):
            raise ValueError('Structure contains species that are not supported by the NEP model.')

    def _validate_atoms(self):
        """Checks that the attached structure can be handled by the model."""
        if self.atoms is None:
            raise ValueError('Atoms must be defined when calculating properties.')
        if self.atoms.cell.rank == 0:
            raise ValueError('Atoms must have a defined cell.')
        _require_cell_vectors_along_periodic_directions(self.atoms)
        self._check_species(self.atoms)

    def _sync_nepy(self):
        """Brings the NEPY object in sync with the attached structure.

        The structure that was last handed to NEPY is kept in
        :attr:`_nepy_atoms`. The difference between that snapshot and
        :attr:`atoms` determines what needs to be updated. Deriving the changes
        here rather than from the :attr:`system_changes` argument of
        :func:`calculate` also covers the gradient methods, which take no
        structure argument, as well as structures that are modified in place.

        A NEPY object is bound to a fixed number of atoms, since its setters
        write into buffers that they cannot resize. It is therefore rebuilt
        whenever the number of atoms changes. It is also rebuilt at the next
        sync after a setter raised, since NEPY may then hold part of the
        update.

        The temperature input of a temperature model is compared against
        :attr:`_nepy_temperature`, the value that NEPY last received.
        """
        self._validate_atoms()

        if (
            self.nepy is None
            or self._nepy_atoms is None
            or len(self._nepy_atoms) != len(self.atoms)
        ):
            self._setup_nepy()
            self.results = {}

        temperature = self._get_temperature()
        if temperature != self._nepy_temperature:
            self.nepy.set_temperature(temperature)
            self._nepy_temperature = temperature
            self.results = {}

        # `nep_cpu` does not consume the initial charges or magnetic moments.
        changes = compare_atoms(
            self._nepy_atoms,
            self.atoms,
            tol=0,
            excluded_properties={'initial_charges', 'initial_magmoms'},
        )
        # ASE does not track the masses, which NEPY uses for the center of mass
        # correction of the dipole gradient.
        masses_changed = not np.array_equal(
            self._nepy_atoms.get_masses(), self.atoms.get_masses()
        )
        if not changes and not masses_changed:
            return

        try:
            if 'numbers' in changes:
                self._update_symbols()
            if 'numbers' in changes or masses_changed:
                self._update_masses()
            if 'positions' in changes:
                self._update_positions()
            if 'cell' in changes:
                self._update_cell()
            if 'pbc' in changes:
                self._update_pbc()
        except Exception:
            # NEPY may hold part of the update, so the next sync rebuilds it.
            self._nepy_atoms = None
            raise

        self._nepy_atoms = self.atoms.copy()
        # The cached results belong to the structure that was replaced.
        self.results = {}

    def set_atoms(self, atoms: Atoms):
        """Updates the Atoms object.

        Parameters
        ----------
        atoms : Atoms
            Atoms to attach the calculator to
        """
        self._check_species(atoms)
        self.atoms = atoms
        self.results = {}
        self.nepy = None
        self._nepy_atoms = None

    def _update_symbols(self):
        """Update atom symbols in NEPY."""
        symbols = self.atoms.get_chemical_symbols()
        self.nepy.set_symbols(symbols)

    def _update_masses(self):
        """Update atom masses in NEPY"""
        masses = self.atoms.get_masses()
        self.nepy.set_masses(masses)

    def _update_cell(self):
        """Update cell parameters in NEPY."""
        c = self.atoms.get_cell(complete=True).flatten()
        cell = [c[0], c[3], c[6], c[1], c[4], c[7], c[2], c[5], c[8]]
        self.nepy.set_cell(cell)

    def _update_pbc(self):
        """Update the periodic boundary conditions in NEPY."""
        self.nepy.set_pbc(self.atoms.pbc.tolist())

    def _update_positions(self):
        """Update atom positions in NEPY."""
        positions = list(
            self.atoms.get_positions().T.flatten()
        )  # [x1, ..., xN, y1, ... yN,...]
        self.nepy.set_positions(positions)

    def calculate(
        self,
        atoms: Atoms = None,
        properties: list[str] = None,
        system_changes: list[str] = all_changes,
    ):
        """Calculate energy, per atom energies, forces, stress and dipole.

        Parameters
        ----------
        atoms : Atoms, optional
            System for which to calculate properties, by default None
        properties : list[str], optional
            Properties to calculate, by default None
        system_changes : list[str], optional
            Changes to the system since last call, by default all_changes.
            Accepted for compatibility with the ASE calculator interface and
            not used, since :func:`_sync_nepy` derives the changes itself.
        """
        if properties is None:
            properties = self.implemented_properties

        Calculator.calculate(self, atoms, properties, system_changes)

        self._sync_nepy()
        natoms = len(self.atoms)

        if 'dipole' in properties:
            dipole = np.array(self.nepy.get_dipole())
            self.results['dipole'] = dipole
        elif 'polarizability' in properties:
            # NEPY.get_polarizability() returns components in NEP_REDUCED6_ORDER
            # (xx,yy,zz,xy,yz,zx); see `find_polarizability` in src/nepy/nep.cpp.
            pol = np.array(self.nepy.get_polarizability())
            polarizability = reduced6_to_full_3x3(pol)
            self.results['polarizability'] = polarizability
        elif 'descriptors' in properties:
            descriptors = np.array(self.nepy.get_descriptors())
            descriptors_per_atom = descriptors.reshape(-1, natoms).T
            self.results['descriptors'] = descriptors_per_atom
        else:
            if 'charge' in self.model_type:
                energies, forces, virials, charges, becs = \
                    self.nepy.get_potential_forces_virials_and_charges()
            elif self.parameters['dftd3'] is not None:
                energies, forces, virials = self.nepy.get_potential_forces_and_virials_with_dftd3(
                    *dftd3_values(self.parameters['dftd3']))
            else:
                energies, forces, virials = self.nepy.get_potential_forces_and_virials()

            energies_per_atom = np.array(energies)
            energy = energies_per_atom.sum()
            forces_per_atom = np.array(forces).reshape(-1, natoms).T
            self.results['energy'] = energy
            if self.model_type == 'temperature':
                self.results['free_energy'] = energy
            self.results['energies'] = energies_per_atom
            self.results['forces'] = forces_per_atom
            # A cell with fewer than three vectors has no volume, and hence no stress.
            if self.atoms.cell.rank == 3:
                volume = self.atoms.get_volume()
                # NEPY's per-atom virial is a raw, row-major full-3x3 tensor
                # [xx,xy,xz,yx,yy,yz,zx,zy,zz]; documented in src/nepy/nep.h and
                # matching the accumulation pattern in src/nepy/nep.cpp. Given
                # that layout, `.reshape((3,3))` below is already correctly
                # oriented, and ASE's own `full_3x3_to_voigt_6_stress` produces
                # a correct ASE-Voigt-6 `stress` -- independently confirmed
                # empirically via isolated shear strains, each producing a
                # stress response concentrated at the expected component.
                virials_per_atom = np.array(virials).reshape(-1, natoms).T
                stress = -(np.sum(virials_per_atom, axis=0) / volume).reshape((3, 3))
                self.results['stress'] = full_3x3_to_voigt_6_stress(stress)
                self.results['stresses'] = virials_per_atom / volume

            if 'charge' in self.model_type:
                charges_per_atom = np.array(charges)
                # Row-major full-3x3 per atom, same convention as the virial
                # above (BEC is not symmetric, so no reduced-6 form applies);
                # see src/nepy/nep.cpp. Matches GPUMD's own `dump_xyz`/
                # `bec_*.out` convention (src/force/nep_charge.cu,
                # src/measure/dump_xyz.cu -- no reindexing applied to BEC).
                becs_per_atom = np.array(becs).reshape(-1, natoms).T

                self.results['charges'] = charges_per_atom
                self.results['born_effective_charges'] = becs_per_atom

    def get_dipole_gradient(
        self,
        displacement: float = 0.01,
        method: str = 'central difference',
        charge: float = 1.0,
        atoms: Atoms = None,
    ):
        """Calculates the dipole gradient using finite differences.

        Parameters
        ----------
        displacement
            Displacement in Å to use for finite differences. Defaults to 0.01 Å.
        method
            Method for computing gradient with finite differences.
            One of 'forward difference' and 'central difference'.
            Defaults to 'central difference'
        charge
            System charge in units of the elemental charge.
            Used for correcting the dipoles before computing the gradient.
            Defaults to 1.0.
        atoms
            System for which to compute the gradient. A copy is attached to the
            calculator. Defaults to ``None``, in which case the structure that
            is already attached is used.

        Returns
        -------
        dipole gradient with shape `(N, 3, 3)` where ``N`` are the number of atoms.
        """
        if 'dipole' not in self.implemented_properties:
            raise ValueError('Dipole gradients are only defined for dipole NEP models.')

        if displacement <= 0:
            raise ValueError('displacement must be > 0 Å')

        implemented_methods = {
            'forward difference': 0,
            'central difference': 1,
            'second order central difference': 2,
        }

        if method not in implemented_methods.keys():
            raise ValueError(f'Invalid method {method} for calculating gradient')

        if atoms is not None:
            self.atoms = atoms.copy()
        self._sync_nepy()

        dipole_gradient = np.array(
            self.nepy.get_dipole_gradient(
                displacement, implemented_methods[method], charge
            )
        ).reshape(len(self.atoms), 3, 3)
        return dipole_gradient

    def get_polarizability(
        self,
        atoms: Atoms = None,
        properties: list[str] = None,
        system_changes: list[str] = all_changes,
    ) -> np.ndarray:
        """Calculates the polarizability tensor for the current structure.
        The model must have been trained to predict the polarizability.
        This is a wrapper function for :func:`calculate`.

        Parameters
        ----------
        atoms : Atoms, optional
            System for which to calculate properties, by default None
        properties : list[str], optional
            Properties to calculate, by default None
        system_changes : list[str], optional
            Changes to the system since last call, by default all_changes

        Returns
        -------
        polarizability with shape ``(3, 3)``
        """
        if properties is None:
            properties = self.implemented_properties

        if 'polarizability' not in properties:
            raise ValueError('Polarizability is only defined for polarizability NEP models.')
        self.calculate(atoms, properties, system_changes)
        return self.results['polarizability']

    def get_polarizability_gradient(
        self,
        displacement: float = 0.01,
        component: str | list[str] = 'full',
        atoms: Atoms = None,
    ) -> np.ndarray:
        """Calculates the dipole gradient for a given structure using finite differences.
        This function computes the derivatives using the second-order central difference
        method with a C++ backend.

        Parameters
        ----------
        displacement
            Displacement in Å to use for finite differences. Defaults to ``0.01``.
        component
            Component or components of the polarizability tensor that the gradient
            should be computed for.
            The following components are available: `x`, `y`, `z`, `full`
            Option ``full`` computes the derivative whilst moving the atoms in each Cartesian
            direction, which yields a tensor of shape ``(N, 3, 3, 3)``,
            where ``N`` is the number of atoms.
            Multiple components may be specified.
            Defaults to ``full``.
        atoms
            System for which to compute the gradient. A copy is attached to the
            calculator. Defaults to ``None``, in which case the structure that
            is already attached is used.

        Returns
        -------
        polarizability gradient with shape ``(N, C, 3, 3)`` with ``C`` components chosen.
        """
        if 'polarizability' not in self.implemented_properties:
            raise ValueError('Polarizability gradients are only defined'
                             ' for polarizability NEP models.')

        if displacement <= 0:
            raise ValueError('displacement must be > 0 Å')

        if atoms is not None:
            self.atoms = atoms.copy()
        self._sync_nepy()

        component_array = _check_components_polarizability_gradient(component)

        pg = np.array(
            self.nepy.get_polarizability_gradient(
                displacement, component_array
            )
        ).reshape(len(self.atoms), 3, 6)
        polarizability_gradient = _polarizability_gradient_to_3x3(pg)
        return polarizability_gradient[:, component_array, :, :]

    def get_descriptors(
        self,
        atoms: Atoms = None,
        properties: list[str] = None,
        system_changes: list[str] = all_changes,
    ) -> np.ndarray:
        """Calculates the descriptor tensor for the current structure.
        This is a wrapper function for :func:`calculate`.

        Parameters
        ----------
        atoms : Atoms, optional
            System for which to calculate properties, by default None
        properties : list[str], optional
            Properties to calculate, by default None
        system_changes : list[str], optional
            Changes to the system since last call, by default all_changes

        Returns
        -------
        descriptors with shape ``(number_of_atoms, descriptor_components)``
        """
        self.calculate(atoms, ['descriptors'], system_changes)
        return self.results['descriptors']

    def get_born_effective_charges(
        self,
        atoms: Atoms = None,
        properties: list[str] = None,
        system_changes: list[str] = all_changes,
    ) -> np.ndarray:
        """Calculates (if needed) and returns the Born effective charges.
        Note that this requires a qNEP model.

        Parameters
        ----------
        atoms
            System for which to calculate properties, by default `None`.
        properties
            Properties to calculate, by default `None`.
        system_changes
            Changes to the system since last call, by default all_changes.
        """
        if 'born_effective_charges' not in self.implemented_properties:
            raise ValueError(
                'This model does not support the calculation of Born effective charges.')
        self.calculate(atoms, properties, system_changes)
        return self.results['born_effective_charges']
