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
from ase.stress import full_3x3_to_voigt_6_stress

from calorine.nep.model import (_get_nep_contents, _is_format_1, _require_one_hidden_layer,
                                _write_lines, read_model)
from calorine.nep.nep import _require_temperature_model, _resolve_temperature, \
    _temperature_system_changes
from ..env import calorine_getenv
from ..gpumd import write_xyz
from ._dftd3 import DFTD3_KEYS, ParameterCheckMixin, dftd3_values, parse_dftd3


# Where the standard output of GPUMD is kept.
_STDOUT_FILE = 'stdout'

# The copy in format 1 of a legacy model file, which gpumd reads instead of the legacy file.
_FORMAT_1_MODEL_FILE = 'nep_format_1.txt'

# The input files GPUNEP writes. They are removed before writing, since writing to a symbolic or
# hard link would change the file it points to. GPUMD appends to its output files instead.
# _write_potential removes _FORMAT_1_MODEL_FILE only when it writes that file, since it may hold
# the model of the calculation.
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


def _check_dftd3(dftd3: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate DFT-D3 settings for GPUMD and return them in normalized form."""
    dftd3 = parse_dftd3(dftd3)
    if dftd3 is None:
        return None
    for key in DFTD3_KEYS[1:]:
        if dftd3[key] < _MINIMUM_CUTOFF:
            raise ValueError(f'{key} must be at least {_MINIMUM_CUTOFF} Angstrom, not '
                             f'{dftd3[key]}. GPUMD divides the cell into bins of the cutoff '
                             'and does not return for a cutoff far below an interatomic '
                             'distance.')
    return dftd3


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


class GPUNEP(ParameterCheckMixin, FileIOCalculator):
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
        gpumd reads format 1 only, so a model in the legacy format is written in format 1 to
        ``nep_format_1.txt`` in :attr:`directory` before each run, with a warning.
        A legacy model that format 1 cannot hold, such as a charge model with typewise cutoffs,
        raises a :class:`ValueError`.
        A legacy model that is that file raises a :class:`ValueError` at the first run.
    directory : str
        Directory to run GPUMD in.
        If None, each calculation runs in a new temporary directory, which is removed when the
        calculation ends, also when it fails.
        :attr:`directory` is then None outside a calculation.
        A given directory is kept.
        A directory assigned after construction, through :attr:`directory`, :attr:`label` or
        :func:`set_directory`, is used and kept in the same way.
        It is advisable to do no more than one calculation in it, unless you know exactly what
        you are doing.
        Each calculation removes any ``run.in`` and ``model.xyz`` in that
        directory before writing its own.
        A link of one of these names is thus replaced, and the file it points
        to is left unchanged.
    label : str
        Label for this calculator.
        A label with a directory part, such as ``'run/abc'``, names the directory.
        A label without one leaves :attr:`directory` None if it is None.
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
        The settings are stored in ``parameters['dftd3']`` with the functional in lower case
        and the cutoffs as floats, and :func:`set` changes them.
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
    default_parameters = dict(dftd3=None)

    # We use list of tuples to define parameters for
    # MD simulations. Looks like a dictionary, but sometimes
    # we want to repeat the same keyword.
    # A single dump_xyz writes the positions and the forces to movie.xyz, and the energy and
    # the virial to its comment line.
    # `precision double` is needed because dump_xyz writes nine significant digits by default,
    # which is fewer than the forces carry.
    base_single_point_parameters = [('dump_xyz', (1, 'movie.xyz', 'precision', 'double', 'force')),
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
        # Checked before a temporary directory is created, and again by set.
        dftd3 = _check_dftd3(dftd3)
        if command is None:
            command = calorine_getenv('GPUMD_COMMAND')
        if not os.path.exists(model_filename):
            raise FileNotFoundError(f'{model_filename} does not exist.')
        self.model_filename = str(model_filename)
        _require_one_hidden_layer(self.model_filename)
        # The lines of a legacy model in format 1, which each run writes for gpumd.
        self._format_1_lines = None
        if not _is_format_1(self.model_filename):
            try:
                self._format_1_lines = read_model(self.model_filename)._format_1_lines(
                    _FORMAT_1_MODEL_FILE)
            except ValueError as error:
                raise ValueError(f'{self.model_filename} holds a model in the legacy format, '
                                 'which cannot be converted to format 1 for gpumd: '
                                 f'{error}') from error
            warnings.warn(f'{self.model_filename} holds a model in the legacy format, which gpumd '
                          f'does not read. It is written in format 1 to {_FORMAT_1_MODEL_FILE} '
                          'before each run. Convert it once with '
                          'read_model(...).write(...) to pass the file to gpumd as it is.')

        # Get model type from first row in nep.txt
        header, _ = _get_nep_contents(self.model_filename)
        self.model_type = header['model_type']
        _require_temperature_model(self.model_type, temperature)
        self.supported_species = set(header['types'])
        self.nep_version = header['version']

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
        if '>' not in command.replace('2>', ''):
            head, separator, tail = command.partition('2>')
            command = f'{head.rstrip()} > {_STDOUT_FILE}'
            if separator:
                command += f' {separator}{tail}'
        # GPUMD reports input and CUDA errors on stderr (see PRINT_INPUT_ERROR in
        # src/utilities/error.cuh), while stdout only carries the banner. Keeping stderr in its own
        # file is what lets a failure be reported with the reason GPUMD gave for it.
        if '2>' not in command:
            command += f' 2> {_STDERR_FILE}'
        self.command = command

        # Override the profile in ~/.config/ase/config.ini.
        # See https://docs.ase-lib.org/ase/calculators/calculators.html#calculator-configuration
        profile = GPUMDShellProfile(command, gpu_identifier_index)
        self._temporary_directory = None
        FileIOCalculator.__init__(self,
                                  directory='.' if directory is None else directory,
                                  label=label,
                                  atoms=atoms,
                                  profile=profile,
                                  dftd3=dftd3)
        if directory is None and (label is None or '/' not in label):
            # Set past the setter of ase, which refuses None.
            self._directory = None
        if temperature is not None:
            self.parameters['temperature'] = temperature

    @property
    def label(self) -> str:
        """Label of the calculator, the prefix alone while :attr:`directory` is None."""
        if self._directory is None:
            return self.prefix
        return FileIOCalculator.label.fget(self)

    @label.setter
    def label(self, label: str):
        if self._directory is None and (label is None or '/' not in label):
            # ase would set the directory to '.', leaving the temporary directory behind.
            self.prefix = label or None
            return
        FileIOCalculator.label.fset(self, label)

    @property
    def _use_temporary_directory(self) -> bool:
        """Whether calculations run in a temporary directory, which holds until a directory is
        given or assigned."""
        return self._directory is None or self._directory == self._temporary_directory

    def _write_potential(self) -> str:
        """Returns the path of the model file relative to :attr:`directory`, as ``run.in``
        names it.
        gpumd reads format 1 only, so a legacy model file is written in format 1 to
        :attr:`directory` first."""
        if self._format_1_lines is None:
            return os.path.relpath(os.path.abspath(self.model_filename), self._directory)
        converted_filename = os.path.join(self._directory, _FORMAT_1_MODEL_FILE)
        if os.path.realpath(self.model_filename) == os.path.join(
                os.path.realpath(self._directory), _FORMAT_1_MODEL_FILE):
            raise ValueError(f'{self.model_filename} holds a model in the legacy format, which '
                             'cannot be converted in place. Move it to another name.')
        with contextlib.suppress(FileNotFoundError):
            os.remove(converted_filename)
        _write_lines(converted_filename, self._format_1_lines)
        return _FORMAT_1_MODEL_FILE

    def _check_parameters(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Validate the keyword arguments of ``set`` and return them in normalized form."""
        if 'dftd3' in kwargs:
            kwargs['dftd3'] = _check_dftd3(kwargs['dftd3'])
        _require_temperature_model(self.model_type, kwargs.get('temperature'))
        return kwargs

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """Returns the changes to ``atoms`` since the last calculation, including a change of
        ``atoms.info['temperature']`` for a temperature model, which ASE does not compare.
        """
        return FileIOCalculator.check_state(self, atoms, tol) + _temperature_system_changes(
            self.model_type, self.atoms, atoms)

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
            A model file named here, by ``potential`` or ``dump_dipole`` for example, has to
            be in format 1, since gpumd reads no other format.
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
            Its stress is the negative virial divided by the volume, without the kinetic
            contribution.
        """
        if self._use_temporary_directory and not return_last_atoms:
            raise ValueError('Refusing to run in temporary directory '
                             'and not returning atoms; all results will be gone.')

        if self._use_temporary_directory and only_prepare:
            raise ValueError('Refusing to only prepare in temporary directory, '
                             'all files will be removed.')

        with self._run_directory():
            FileIOCalculator.write_input(self, self.atoms)
            self._write_runfile(parameters)
            write_xyz(filename=os.path.join(self._directory, 'model.xyz'),
                      structure=self.atoms)
            if only_prepare:
                return None
            self.execute()
            if return_last_atoms:
                frame = self._read_last_frame()
                _, frame.calc.results['stress'] = self._get_potential_energy_and_stresses(frame)
                return frame
        return None

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        """Run a single-point calculation, in a new temporary directory if no directory was
        given."""
        with self._run_directory():
            FileIOCalculator.calculate(self, atoms, properties, system_changes)

    @contextlib.contextmanager
    def _run_directory(self):
        """Create a new temporary directory if no directory was given, and remove it on
        leaving the context, also after an exception."""
        use_temporary_directory = self._use_temporary_directory
        # Removes the directory of a direct call of write_input.
        self._remove_temporary_directory()
        if not use_temporary_directory:
            yield
            return
        self._make_new_tmp_directory()
        try:
            yield
        finally:
            self._remove_temporary_directory()
            self._directory = None

    def _remove_temporary_directory(self):
        """Remove the temporary directory that this calculator created, if any."""
        if self._temporary_directory is not None:
            # An error here would replace the exception of the calculation. It occurs when GPUMD
            # still writes after an interrupt, and leaves the directory in place.
            shutil.rmtree(self._temporary_directory, ignore_errors=True)
        self._temporary_directory = None

    def execute(self):
        """
        Run GPUMD, reporting what it wrote to standard error if it fails.

        :program:`ase` raises :class:`CalculationFailed` carrying only the exit code, which is not
        enough to tell an input error apart from a missing GPU or an unusable model. GPUMD explains
        itself on standard error, so that text is attached to the exception.

        An unsupported ``dftd3`` functional and a cutoff GPUMD cannot parse are reported on
        standard output instead, so the tail of that file is used when standard error is empty.

        Without a directory, :func:`write_input` has to be called first, since it creates the
        temporary directory GPUMD runs in.
        """
        if self._directory is None:
            raise FileNotFoundError('There is no input to run GPUMD on, since a GPUNEP without a '
                                    'directory writes it to a temporary directory. Call '
                                    'calculate, or call write_input first.')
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

        Without a directory, a call outside a calculation writes to a new temporary directory,
        which is named by :attr:`directory` and kept until the next calculation removes it.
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
        if self._directory is None:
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
        dftd3 = self.parameters['dftd3']
        if dftd3 is not None:
            if 'dftd3' in [keyval[0] for keyval in parameters]:
                raise ValueError('The calculator carries a dispersion correction, so the '
                                 'parameters must not contain a dftd3 keyword.')
            # A new list, since self.single_point_parameters is bound to the class attribute.
            parameters = [('dftd3', dftd3_values(dftd3))] + list(parameters)

        previous_run_files = _find_previous_run_files(self._directory)
        if previous_run_files:
            warnings.warn(f'{self._directory} already contains files from an earlier '
                          f'calculation: {", ".join(previous_run_files)}. Results may be '
                          'read from those rather than from the calculation about to run.')
        for filename in _INPUT_FILES:
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(self._directory, filename))

        # Custom potential is allowed but normally it can be deduced
        potential = None
        if 'potential' not in [keyval[0] for keyval in parameters]:
            potential = self._write_potential()
        with open(os.path.join(self._directory, 'run.in'), 'w') as f:
            if potential is not None:
                f.write(f'potential {potential} \n')
            # Write all keywords with parameter(s)
            for key, val in parameters:
                f.write(f'{key} ')
                if isinstance(val, Iterable) and not isinstance(val, str):
                    for v in val:
                        f.write(f'{v} ')
                else:
                    f.write(f'{val}')
                f.write('\n')

    def _output_path(self, filename: str) -> str:
        """Return the path of an output file of GPUMD in :attr:`directory`."""
        if self._directory is None:
            raise FileNotFoundError(f'There is no {filename} to read, since a GPUNEP without a '
                                    'directory removes its temporary directory after each '
                                    'calculation. Give a directory to keep the output files.')
        return os.path.join(self._directory, filename)

    def _read_last_frame(self) -> Atoms:
        """Reads the last frame of ``movie.xyz``."""
        return ase_read(self._output_path('movie.xyz'), format='extxyz', index=-1)

    def get_potential_energy_and_stresses_from_file(self):
        """Reads the potential energy and the stresses from the comment line of the last
        frame of ``movie.xyz``.
        After :meth:`run_custom_md`, the parameters must contain a ``dump_xyz`` to
        ``movie.xyz`` for the values to belong to that run.

        Returns
        -------
            Potential energy in eV and the stress tensor in eV/Å^3, the latter in
            ASE Voigt order (xx, yy, zz, yz, xz, xy).
            The stress is the negative virial divided by the volume, without the kinetic
            contribution.

        Raises
        ------
        ValueError
            If the last frame of ``movie.xyz`` holds no energy or no virial.
        """
        return self._get_potential_energy_and_stresses(self._read_last_frame())

    def _get_potential_energy_and_stresses(self, frame: Atoms):
        """Returns the potential energy and the stresses of a frame of ``movie.xyz``."""
        # ase moves energy= into the results of a SinglePointCalculator and keeps virial= in
        # info as a 3x3 array.
        results = frame.calc.results if frame.calc is not None else {}
        if 'energy' not in results or 'virial' not in frame.info:
            raise ValueError('Failed to extract energy and/or stresses from the last frame '
                             f'of {self._output_path("movie.xyz")}.')
        # The stress= field of dump_xyz is the pressure tensor, which has the opposite sign to
        # the stress of ASE and includes the kinetic contribution.
        stress = -full_3x3_to_voigt_6_stress(frame.info['virial']) / frame.get_volume()
        return results['energy'], stress

    def get_forces_from_file(self):
        """Reads the forces from the last frame of ``movie.xyz``.

        Returns
        -------
            Forces in eV/Å, of shape ``(len(atoms), 3)``.
        """
        # GPUMD writes the energy and the stress on the comment line, so ase attaches a
        # SinglePointCalculator and the forces are reached through get_forces rather than arrays.
        return self._read_last_frame().get_forces()

    def get_charges_and_becs_from_file(self):
        """Reads the charges and the Born effective charges from the last frame of
        ``charges_and_bec.xyz``, which a charge model writes.

        Returns
        -------
            Charges in e, of shape ``(len(atoms),)``, and Born effective charges of
            shape ``(len(atoms), 9)`` in row-major full-3x3 order.
        """
        structure = ase_read(self._output_path('charges_and_bec.xyz'), '-1')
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
        frame = self._read_last_frame()
        self.results['energy'], self.results['stress'] = \
            self._get_potential_energy_and_stresses(frame)
        if self.model_type == 'temperature':
            self.results['free_energy'] = self.results['energy']
        self.results['forces'] = frame.get_forces()

        if 'charge' in self.model_type:
            self._read_charges_and_becs()

    def _make_new_tmp_directory(self):
        """
        Create a new temporary directory.
        """
        self._directory = self._temporary_directory = tempfile.mkdtemp()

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
        self.directory = directory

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
