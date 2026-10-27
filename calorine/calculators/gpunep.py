import contextlib
import os
import shutil
import warnings
import tempfile
from collections.abc import Iterable
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import (CalculationFailed, FileIOCalculator, OldShellProfile,
                                        all_changes)
from ase.io import read as ase_read
from ase.units import GPa

from calorine.nep.model import _get_nep_contents, _get_network_architecture
from calorine.nep.nep import _require_temperature_model, _resolve_temperature, \
    _temperature_system_changes
from ..env import calorine_getenv
from ..gpumd import read_thermo, write_xyz
from ._dftd3 import DFTD3_KEYS, parse_dftd3


# Where the standard output of GPUMD is kept when a directory is given.
_STDOUT_FILE = 'stdout'

# The input files GPUNEP writes. They are removed before writing, since writing to a symbolic or
# hard link would change the file it points to. GPUMD appends to its output files instead.
_INPUT_FILES = ('run.in', 'model.xyz')

# Files that a previous run in the same directory leaves behind: the input files
# GPUNEP writes itself, the result files it reads back, and the redirected stdout.
# Any file ending in `.out` is counted as well, since that covers the output of
# every GPUMD keyword without having to enumerate them.
_PREVIOUS_RUN_FILES = _INPUT_FILES + ('movie.xyz', 'charges_and_bec.xyz', _STDOUT_FILE)

# Where the standard error of GPUMD is kept. It is deliberately not part of _PREVIOUS_RUN_FILES,
# since the shell creates it on every run and an empty one says nothing about an earlier
# calculation.
_STDERR_FILE = 'stderr'

# Below this a cutoff is shorter than any interatomic distance, and GPUMD does not return.
_MINIMUM_CUTOFF = 1.0


def _find_previous_run_files(directory: str) -> list[str]:
    """Return the names of the files in :attr:`directory` that indicate an
    earlier calculation was run there.

    The presence of such files, rather than a non-empty directory, is what
    signals that results may be read back from an earlier calculation by
    mistake. A directory holding only unrelated files, such as the ``nep.txt``
    the model is loaded from, is not reported.

    Parameters
    ----------
    directory
        Directory to inspect.

    Returns
    -------
        Sorted names of the files that indicate an earlier calculation,
        empty if there are none.

    Example
    -------
    >>> # xdoctest: +SKIP
    >>> _find_previous_run_files('some_directory_with_a_thermo_out_file')
    ['thermo.out']
    """
    return sorted(filename for filename in os.listdir(directory)
                  if filename in _PREVIOUS_RUN_FILES or filename.endswith('.out'))


class GPUMDShellProfile(OldShellProfile):
    """This class provides an ASE calculator for NEP calculations with
    GPUMD.

    Parameters
    ----------
    command : str
        Command to run GPUMD with.
        Default: ``gpumd``, or the value of the ``CALORINE_GPUMD_COMMAND``
        environment variable if set.
    gpu_identifier_index : int, None
        Index that identifies the GPU that GPUNEP should be run with.
        Typically, NVIDIA GPUs are enumerated with integer indices.
        See https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#env-vars.
        Set to None in order to use all available GPUs. Note that GPUMD exit with an error
        when running with more than one GPU if your system is not large enough.
        Default: None
    """
    def __init__(self, command : str, gpu_identifier_index: int | None):
        if gpu_identifier_index is not None:
            # Do not set a specific device to use = use all available GPUs
            self.cuda_environment_variables = f'CUDA_VISIBLE_DEVICES={gpu_identifier_index}'
            command_with_gpus = f'export {self.cuda_environment_variables} && ' + command
        else:
            command_with_gpus = command
        super().__init__(command_with_gpus)


class GPUNEP(FileIOCalculator):
    """This class provides an ASE calculator for NEP calculations with
    GPUMD.

    This calculator writes files that are input to the `gpumd`
    executable. It is thus likely to be slow if many calculations
    are to be performed.

    Parameters
    ----------
    model_filename : str
        Path to file in ``nep.txt`` format with model parameters.
        A model with two hidden layers raises a :class:`ValueError`.
    directory : str
        Directory to run GPUMD in. If None, a temporary directory
        will be created and removed once the calculations are finished.
        If specified, the directory will not be deleted. In the latter
        case, it is advisable to do no more than one calculation with
        this calculator (unless you know exactly what you are doing).
        Each calculation removes any ``run.in`` and ``model.xyz`` in that
        directory before writing its own.
        A link of one of these names is thus replaced, and the file it points
        to is left unchanged.
    label : str
        Label for this calculator.
    atoms : Atoms
        Atoms to attach to this calculator.
    command : str
        Command to run GPUMD with.
        Default: ``gpumd``, or the value of the ``CALORINE_GPUMD_COMMAND``
        environment variable if set.
    gpu_identifier_index : int
        Index that identifies the GPU that GPUNEP should be run with.
        Typically, NVIDIA GPUs are enumerated with integer indices.
        See https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#env-vars.
        Set to None in order to use all available GPUs. Note that GPUMD exit with an error
        when running with more than one GPU if your system is not large enough.
        Default: 0
    dftd3 : dict
        Settings for the DFT-D3 dispersion correction, which is applied to every run of this
        calculator, meaning single-point calculations as well as :func:`run_custom_md`.
        The keys are ``functional``, ``potential_cutoff`` and ``coordination_number_cutoff``,
        the two cutoffs in units of Angstrom.
        Example: ``dict(functional='pbe', potential_cutoff=12, coordination_number_cutoff=6)``.
        GPUMD carries the list of functionals, documented under the ``dftd3`` keyword at
        https://gpumd.org, and implements the correction for a single GPU only.
        The dispersion energy is truncated at the potential cutoff without a switching
        function, so a cutoff that coincides with a neighbor shell of the structure makes the
        energy and the pressure step as an atom crosses it. Choose a cutoff that falls between
        shells.
        Default: None
    temperature : float
        Temperature in K, the last input of the network of a temperature model in a
        single-point calculation.
        Takes precedence over ``atoms.info['temperature']``, one of which a temperature model
        requires.
        gpumd takes the temperature input from the target temperature of the ensemble, so the
        single point runs as ``nvt_ber`` at this temperature, which has to be positive.
        A temperature model predicts the free energy, which the calculator reports as both
        ``energy`` and ``free_energy``, and the forces and the stress are its derivatives at
        fixed temperature.
        :func:`run_custom_md` takes the temperature from the ensemble in its parameters
        instead.
        Default: None


    Example
    -------

    >>> # xdoctest: +SKIP
    >>> calc = GPUNEP('nep.txt')
    >>> atoms.calc = calc
    >>> atoms.get_potential_energy()
    """

    # Shadows the `command` property inherited from FileIOCalculator, which
    # otherwise routes `self.command = ...` through `self.profile` before
    # `self.profile` has been set up (see __init__ below).
    command = 'gpumd'
    base_implemented_properties = ['energy', 'forces', 'stress']
    discard_results_on_any_change = True

    # We use list of tuples to define parameters for
    # MD simulations. Looks like a dictionary, but sometimes
    # we want to repeat the same keyword.
    # A single dump_xyz writes both the positions and the forces to movie.xyz.
    # `precision double` is needed because dump_xyz writes nine significant digits by default,
    # which is fewer than the forces carry.
    base_single_point_parameters = [('dump_thermo', 1),
                                    ('dump_xyz', (1, 'movie.xyz', 'precision', 'double', 'force')),
                                    ('velocity', 1e-24),
                                    ('time_step', 1e-6),  # 1 zeptosecond
                                    ('ensemble', 'nve'),
                                    ('run', 1)]

    def __init__(self,
                 model_filename: str,
                 directory: str = None,
                 label: str = 'GPUNEP',
                 atoms: Atoms = None,
                 command: str = None,
                 gpu_identifier_index: int | None = 0,
                 dftd3: dict[str, Any] | None = None,
                 temperature: float | None = None,
                 ):
        self._dftd3 = parse_dftd3(dftd3)
        if self._dftd3 is not None:
            for key, cutoff in zip(DFTD3_KEYS[1:], self._dftd3[1:]):
                if cutoff < _MINIMUM_CUTOFF:
                    raise ValueError(f'{key} must be at least {_MINIMUM_CUTOFF} Angstrom, not '
                                     f'{cutoff}. GPUMD divides the cell into bins of the cutoff '
                                     'and does not return for a cutoff far below an interatomic '
                                     'distance.')
        if command is None:
            command = calorine_getenv('GPUMD_COMMAND')
        if not os.path.exists(model_filename):
            raise FileNotFoundError(f'{model_filename} does not exist.')
        self.model_filename = str(model_filename)

        # Get model type from first row in nep.txt
        header, _ = _get_nep_contents(self.model_filename)
        # gpumd reads the first value of the ANN line of a legacy file (src/force/nep.cu) and
        # rejects two hidden layers in format 1.
        if _get_network_architecture(self.model_filename)[1] > 0:
            raise ValueError(f'{self.model_filename} holds a model with two hidden layers, '
                             'which GPUNEP does not support.')
        self.model_type = header['model_type']
        _require_temperature_model(self.model_type, temperature)
        self.supported_species = set(header['types'])
        self.nep_version = header['version']
        self.model_filename = model_filename

        self.implemented_properties = list(self.base_implemented_properties)
        self.single_point_parameters = self.base_single_point_parameters
        if 'charge' in self.model_type:
            # Only available for charge models
            self.implemented_properties.extend(
                ['charges', 'born_effective_charges'])
            qnep_parameters = [('dump_xyz', (1, 'charges_and_bec.xyz', 'precision', 'double',
                                             'charge', 'bec'))]
            self.single_point_parameters = qnep_parameters + self.base_single_point_parameters
        elif self.model_type == 'temperature':
            self.implemented_properties.append('free_energy')

        # Determine run command
        # Determine whether to save stdout or not.
        # A stderr redirection carries a `>` as well, so it is removed before the command is
        # checked for a stdout redirection.
        # The stdout redirection is inserted ahead of a stderr one, since `2>&1` duplicates
        # whichever file descriptor 1 points at when the shell reads it.
        # Appending would leave `2>&1 > stdout`, which sends stdout to the file and stderr to
        # the terminal.
        stdout_target = '/dev/null' if directory is None else _STDOUT_FILE
        if '>' not in command.replace('2>', ''):
            head, separator, tail = command.partition('2>')
            command = f'{head.rstrip()} > {stdout_target}'
            if separator:
                command += f' {separator}{tail}'
        # GPUMD reports input and CUDA errors on stderr (see PRINT_INPUT_ERROR in
        # src/utilities/error.cuh), while stdout only carries the banner. Keeping stderr in its own
        # file is what lets a failure be reported with the reason GPUMD gave for it.
        if '2>' not in command:
            command += f' 2> {_STDERR_FILE}'
        self.command = command

        # Determine directory to run in
        self._use_temporary_directory = directory is None
        self._directory = directory
        if self._use_temporary_directory:
            self._make_new_tmp_directory()
        else:
            self._potential_path = os.path.relpath(
                os.path.abspath(self.model_filename), self._directory)

        # Override the profile in ~/.config/ase/config.ini.
        # See https://docs.ase-lib.org/ase/calculators/calculators.html#calculator-configuration
        profile = GPUMDShellProfile(command, gpu_identifier_index)
        FileIOCalculator.__init__(self,
                                  directory=self._directory,
                                  label=label,
                                  atoms=atoms,
                                  profile=profile)
        if self._dftd3 is not None:
            # Recorded among the parameters, so that a printed calculator and anything written
            # from todict() name the correction the energy carries. It is written after the
            # base class has run, since Calculator.__init__ resets the parameters to the
            # defaults.
            self.parameters['dftd3'] = self.dftd3
        if temperature is not None:
            self.parameters['temperature'] = temperature

    def set(self, **kwargs):
        """Set parameters as defined by the ASE calculator interface.

        Raises ``ValueError`` for ``dftd3`` settings other than those in use, since they are
        fixed when the calculator is created.
        """
        if 'dftd3' in kwargs and parse_dftd3(kwargs.pop('dftd3')) != self._dftd3:
            raise ValueError('The DFT-D3 settings are fixed when the calculator is created.')
        _require_temperature_model(self.model_type, kwargs.get('temperature'))
        return FileIOCalculator.set(self, **kwargs)

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """Returns the changes to ``atoms`` since the last calculation, including a change of
        ``atoms.info['temperature']`` for a temperature model, which ASE does not compare.
        """
        return FileIOCalculator.check_state(self, atoms, tol) + _temperature_system_changes(
            self.model_type, self.atoms, atoms)

    @property
    def dftd3(self) -> dict[str, Any] | None:
        """Settings for the DFT-D3 dispersion correction, None if the calculator applies none.

        The settings are fixed when the calculator is created, since the results already
        obtained were computed with them.
        """
        if self._dftd3 is None:
            return None
        return dict(zip(DFTD3_KEYS, self._dftd3))

    def run_custom_md(
        self,
        parameters: list[tuple[str, Any]],
        return_last_atoms: bool = False,
        only_prepare: bool = False,
    ):
        """
        Run a custom MD simulation.

        Parameters
        ----------
        parameters
            Parameters to be specified in the run.in file.
            The potential keyword is set automatically, all other
            keywords need to be set via this argument.
            A ``dftd3`` keyword raises here if the calculator carries a dispersion
            correction of its own.
            A temperature model takes its temperature input from the target temperature of
            the ensemble, which ``nvt_*`` and ``npt_*`` set.
            gpumd leaves the temperature input undefined for ``nve``, ``heat_*``, ``msst``,
            ``nphug`` and ``ti*``, and runs without an error.
            Example::

                    [('dump_thermo', 100),
                     ('dump_xyz', (1000, 'movie.xyz')),
                     ('velocity', 300),
                     ('time_step', 1),
                     ('ensemble', ['nvt_ber', 300, 300, 100]),
                     ('run', 10000)]

        return_last_atoms
            If ``True`` the last saved snapshot will be returned.
            This requires :attr:`parameters` to contain a ``dump_xyz`` keyword writing to
            ``movie.xyz``, since that is the file read back.
        only_prepare
            If ``True`` the necessary input files will be written
             but the MD run will not be executed.

        Returns
        -------
            The last snapshot if :attr:`return_last_atoms` is ``True``.
        """
        if self._use_temporary_directory:
            self._make_new_tmp_directory()

        if self._use_temporary_directory and not return_last_atoms:
            raise ValueError('Refusing to run in temporary directory '
                             'and not returning atoms; all results will be gone.')

        if self._use_temporary_directory and only_prepare:
            raise ValueError('Refusing to only prepare in temporary directory, '
                             'all files will be removed.')

        # Write files and run
        FileIOCalculator.write_input(self, self.atoms)
        self._write_runfile(parameters)
        write_xyz(filename=os.path.join(self._directory, 'model.xyz'),
                  structure=self.atoms)

        if only_prepare:
            return None

        # Execute the calculation.
        self.execute()

        # Extract last snapshot if needed
        if return_last_atoms:
            last_atoms = ase_read(os.path.join(self._directory, 'movie.xyz'),
                                  format='extxyz', index=-1)

        if self._use_temporary_directory:
            self._clean()

        if return_last_atoms:
            return last_atoms
        else:
            return None

    def execute(self):
        """
        Run GPUMD, reporting what it wrote to standard error if it fails.

        :program:`ase` raises :class:`CalculationFailed` carrying only the exit code, which is not
        enough to tell an input error apart from a missing GPU or an unusable model. GPUMD explains
        itself on standard error, so that text is attached to the exception.

        An unsupported ``dftd3`` functional and a cutoff GPUMD cannot parse are reported on
        standard output instead, which is kept only when :attr:`directory` is given, so the
        tail of that file is used when standard error is empty.
        """
        try:
            FileIOCalculator.execute(self)
        except CalculationFailed as exception:
            message = self._read_error_output()
            if message is None:
                raise
            raise CalculationFailed(f'{exception}\nGPUMD reported:\n{message}') from exception

    def _read_error_output(self):
        """Return what GPUMD wrote about the last run.

        Standard error is returned if it is not empty.
        Otherwise the last 20 lines of standard output are returned, since GPUMD reports an
        unusable ``dftd3`` line there.

        Returns
        -------
            The captured text with surrounding whitespace removed, or ``None`` where neither
            file is present, readable or non-empty.
        """
        for filename, lines_kept in ((_STDERR_FILE, None), (_STDOUT_FILE, 20)):
            try:
                with open(os.path.join(self._directory, filename)) as handle:
                    message = handle.read().strip()
            except OSError:
                continue
            if message:
                if lines_kept is not None:
                    message = '\n'.join(message.splitlines()[-lines_kept:])
                return message
        return None

    def write_input(self, atoms, properties=None, system_changes=None):
        """
        Write the input files necessary for a single-point calculation.
        """
        parameters = self.single_point_parameters
        if self.model_type == 'temperature':
            temperature = _resolve_temperature(atoms, self.parameters.get('temperature'))
            if temperature == 0:
                raise ValueError('GPUNEP runs a temperature model as nvt_ber, which requires a '
                                 'positive temperature.')
            # gpumd sets the temperature input of the network to the target temperature of the
            # ensemble. The thermostat rescales the velocities after the forces are computed.
            parameters = [
                (key, ['nvt_ber', temperature, temperature, 100]) if key == 'ensemble'
                else (key, value) for key, value in parameters]
        if self._use_temporary_directory:
            self._make_new_tmp_directory()
        FileIOCalculator.write_input(self, atoms, properties, system_changes)
        self._write_runfile(parameters=parameters)
        write_xyz(filename=os.path.join(self._directory, 'model.xyz'),
                  structure=atoms)

    def _write_runfile(self, parameters):
        """Write run.in file to define input parameters for MD simulation.

        Parameters
        ----------
        parameters : dict
            Defines all key-value pairs used in run.in file
            (see GPUMD documentation for a complete list).
            Values can be either floats, integers, or lists/tuples.
        """
        if self._dftd3 is not None:
            if 'dftd3' in [keyval[0] for keyval in parameters]:
                raise ValueError('The calculator carries a dispersion correction, so the '
                                 'parameters must not contain a dftd3 keyword.')
            # A new list, since self.single_point_parameters is bound to the class attribute.
            parameters = [('dftd3', self._dftd3)] + list(parameters)

        previous_run_files = _find_previous_run_files(self._directory)
        if previous_run_files:
            warnings.warn(f'{self._directory} already contains files from an earlier '
                          f'calculation: {", ".join(previous_run_files)}. Results may be '
                          'read from those rather than from the calculation about to run.')
        for filename in _INPUT_FILES:
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(self._directory, filename))

        with open(os.path.join(self._directory, 'run.in'), 'w') as f:
            # Custom potential is allowed but normally it can be deduced
            if 'potential' not in [keyval[0] for keyval in parameters]:
                f.write(f'potential {self._potential_path} \n')
            # Write all keywords with parameter(s)
            for key, val in parameters:
                f.write(f'{key} ')
                if isinstance(val, Iterable) and not isinstance(val, str):
                    for v in val:
                        f.write(f'{v} ')
                else:
                    f.write(f'{val}')
                f.write('\n')

    def get_potential_energy_and_stresses_from_file(self):
        """Reads the potential energy and the stresses from the last row of
        ``thermo.out``, taking them by column name.

        Returns
        -------
            Potential energy in eV and the stress tensor in eV/Å^3, the latter in
            ASE Voigt order (xx, yy, zz, yz, xz, xy).

        Raises
        ------
        ValueError
            If the last row of ``thermo.out`` holds no energy or no stress.
        """
        thermo = read_thermo(os.path.join(self._directory, 'thermo.out'),
                             normalize=False)
        line = thermo.iloc[-1]

        # Energy
        energy = line['potential_energy']

        # Stress. GPUMD's src/measure/dump_thermo.cu (and dump_observer.cu)
        # explicitly re-permutes its internal thermo array (xx,yy,zz,xy,xz,yz)
        # into true ASE-Voigt order (xx,yy,zz,yz,xz,xy) before writing
        # thermo.out, so these columns need no further permutation here --
        # unlike the `nep` executable's virial_*.out/stress_*.out training
        # output, which uses a different native order. Independently
        # confirmed empirically (ad hoc, not a standing test) via isolated
        # shear strains applied to a GPUNEP-attached structure, each
        # producing a stress response concentrated at the expected
        # component.
        stress = line[['stress_xx', 'stress_yy', 'stress_zz',
                       'stress_yz', 'stress_xz', 'stress_xy']].to_numpy(dtype=float)
        stress = -GPa * stress  # to eV/A^3

        if np.any(np.isnan(stress)) or np.isnan(energy):
            raise ValueError(f'Failed to extract energy and/or stresses:\n {line}')
        return energy, stress

    def _read_potential_energy_and_stresses(self):
        """Reads potential energy and stresses."""
        self.results['energy'], self.results['stress'] = \
            self.get_potential_energy_and_stresses_from_file()

    def get_forces_from_file(self):
        """Reads the forces from the last frame of ``movie.xyz``.

        Returns
        -------
            Forces in eV/Å, of shape ``(len(atoms), 3)``.
        """
        # GPUMD writes the energy and the stress on the comment line, so ase attaches a
        # SinglePointCalculator and the forces are reached through get_forces rather than arrays.
        structure = ase_read(os.path.join(self._directory, 'movie.xyz'),
                             format='extxyz', index=-1)
        return structure.get_forces()

    def _read_forces(self):
        """Reads forces (the last snapshot in movie.xyz) in eV/A"""
        self.results['forces'] = self.get_forces_from_file()

    def get_charges_and_becs_from_file(self):
        """Reads the charges and the Born effective charges from the last frame of
        ``charges_and_bec.xyz``, which a charge model writes.

        Returns
        -------
            Charges in e, of shape ``(len(atoms),)``, and Born effective charges of
            shape ``(len(atoms), 9)`` in row-major full-3x3 order.
        """
        structure = ase_read(os.path.join(self._directory, 'charges_and_bec.xyz'), '-1')
        charges = structure.get_charges()
        # Raw, row-major full-3x3 per atom (xx,xy,xz,yx,yy,yz,zx,zy,zz); BEC
        # is not symmetric, so no reduced-6 form applies. GPUMD's
        # src/measure/dump_xyz.cu writes `bec` with no reindexing, straight
        # from src/force/nep_charge.cu's row-major per-atom buffer -- the
        # same convention CPUNEP uses for its own BEC.
        becs = structure.get_array('bec')
        return charges, becs

    def _read_charges_and_becs(self):
        """Reads charges and Born Effective Charges from file."""
        charges, becs = self.get_charges_and_becs_from_file()
        self.results['charges'] = charges
        self.results['born_effective_charges'] = becs

    def read_results(self):
        """
        Read results from last step of MD calculation.
        """
        self._read_potential_energy_and_stresses()
        if self.model_type == 'temperature':
            self.results['free_energy'] = self.results['energy']
        self._read_forces()

        if 'charge' in self.model_type:
            self._read_charges_and_becs()
        if self._use_temporary_directory:
            self._clean()

    def _clean(self):
        """
        Remove directory with calculations.
        """
        shutil.rmtree(self._directory)

    def _make_new_tmp_directory(self):
        """
        Create a new temporary directory.
        """
        # We do not need to create a new temporary directory
        # if the current one is empty
        if self._directory is None or \
           (os.path.isdir(self._directory) and len(os.listdir(self._directory)) > 0):
            self._directory = tempfile.mkdtemp()
        self._potential_path = os.path.relpath(os.path.abspath(self.model_filename),
                                               self._directory)

    def set_atoms(self, atoms):
        """
        Set Atoms object.
        Used also when attaching calculator to Atoms object.
        """
        self.atoms = atoms
        self.results = {}

    def set_directory(self, directory):
        """
        Set path to a new directory. This makes it possible to run
        several calculations with the same calculator while saving
        all results
        """
        self._directory = directory
        self._use_temporary_directory = False
        self._potential_path = os.path.relpath(os.path.abspath(self.model_filename),
                                               self._directory)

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
