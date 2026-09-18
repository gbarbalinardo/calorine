import os
import shutil
import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.io import read
from ase.build import bulk
from ase.calculators.calculator import CalculationFailed, PropertyNotImplementedError

from calorine.calculators import GPUNEP, CPUNEP
from calorine.env import calorine_getenv

nep4_fname = 'tests/nep_models/nep4_PbTe.txt'
nep4_charge_fname = 'tests/nep_models/qnep_BTO.txt'


@pytest.fixture
def single_point_parameters() -> list[tuple]:
    """MD parameters to calculate single point potential energy."""
    return [
        ('dump_thermo', 1),
        ('dump_xyz', (1, 'movie.xyz', 'precision', 'double', 'force')),
        ('velocity', 1e-24),
        ('time_step', 1e-6),
        ('ensemble', 'nve'),
        ('run', 1),
    ]


@pytest.fixture
def custom_parameters() -> list[tuple]:
    """Custom MD parameters."""
    return [
        ('dump_thermo', 10),
        ('dump_xyz', (10, 'movie.xyz', 'precision', 'double', 'force')),
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 1),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('run', 30),
    ]


@pytest.fixture
def calculator(request, tmpdir) -> GPUNEP:
    """
    Calculator with either a specified directory (tmpdir) or
    automatically created with GPUMD.
    """
    nep_version, specified_dir = request.param
    if nep_version == 4:
        fname = nep4_fname
    elif nep_version == '4_charge':
        fname = nep4_charge_fname
    else:
        raise NotImplementedError('Only NEP4 and qNEP are currently tested.')
    if specified_dir:
        return GPUNEP(fname, directory=tmpdir)
    else:
        return GPUNEP(fname)


@pytest.fixture
def PbTe() -> Atoms:
    """ASE Atoms object compatible with calculator."""
    structure = bulk('PbTe', crystalstructure='rocksalt', a=4)
    structure[0].position += np.array([0.03, 0.02, 0])
    return structure


def runfile_matches_parameters(fname, parameters, model_filename):
    """Checks whether content of runfile matches parameters list."""
    with open(fname, 'r') as f:
        for line in f:
            row = line.split()
            found_match = False
            for param in parameters:
                if row[0] == 'potential':
                    if model_filename not in line:
                        return False
                    found_match = True
                elif row[0] == param[0]:
                    # Convert parameters to iterable
                    if isinstance(param[1], str):
                        param_iter = [param[1]]
                    else:
                        try:
                            iter(param[1])
                            param_iter = param[1]
                        except TypeError:
                            param_iter = [param[1]]

                    # Compare all parameters
                    if len(row[1:]) == len(param_iter):
                        for i, j in zip(row[1:], param_iter):
                            try:
                                i = float(i)
                                if abs(i - j) > 1e-6:
                                    break
                            except ValueError:
                                if i != j:
                                    break
                        else:
                            found_match = True
                            break

            if not found_match:
                return False
    return True


@pytest.mark.parametrize('fname, species', [(nep4_fname, set(['Te', 'Pb']))])
def test_init(fname, species):
    """Test initialization of calculator."""
    calc = GPUNEP(fname)
    assert isinstance(calc, GPUNEP)
    assert calc.command == calorine_getenv('GPUMD_COMMAND') + ' > /dev/null 2> stderr'
    assert calc.model_filename == fname
    assert calc._use_temporary_directory
    assert set(tuple(calc.supported_species)) == species


@pytest.mark.parametrize(
    'fname, directory, label, command',
    [
        (
            nep4_fname,
            'tmp',
            'custom_label',
            'export CUDA_VISIBLE_DEVICES=1 && custom_command',
        ),
        (nep4_fname, 'tmp', 'custom_label', 'custom_command'),
        (nep4_fname, 'tmp', 'custom_label', 'custom_command > out'),
    ],
)
def test_init_with_custom_settings(fname, directory, label, command):
    """Test initialization with custom settings."""
    calc = GPUNEP(
        fname,
        directory=directory,
        label=label,
        command=command,
    )
    if '>' in command:
        assert calc.command == command + ' 2> stderr'
    else:
        assert calc.command == command + ' > stdout 2> stderr'
    assert calc.model_filename == fname
    assert not calc._use_temporary_directory


def test_init_with_command_from_environment_variable(monkeypatch):
    """Test that GPUNEP falls back to CALORINE_GPUMD_COMMAND when set."""
    monkeypatch.setenv('CALORINE_GPUMD_COMMAND', 'custom_gpumd')
    calc = GPUNEP(nep4_fname)
    assert calc.command == 'custom_gpumd > /dev/null 2> stderr'


def test_init_with_explicit_command_overrides_environment_variable(monkeypatch):
    """Test that an explicit command argument wins over CALORINE_GPUMD_COMMAND."""
    monkeypatch.setenv('CALORINE_GPUMD_COMMAND', 'custom_gpumd')
    calc = GPUNEP(nep4_fname, command='other_gpumd')
    assert calc.command == 'other_gpumd > /dev/null 2> stderr'


def test_init_with_nonexistent_model():
    """Test initialization when model file does not exist."""
    with pytest.raises(FileNotFoundError) as e:
        GPUNEP('no-such-model.txt')
    assert 'does not exist' in str(e)


@pytest.mark.parametrize('version_token', ['nep3', 'nep5'])
def test_init_rejects_unsupported_version(tmp_path, version_token):
    """GPUNEP must reject a NEP3 or NEP5 model before ever shelling out to gpumd."""
    p = tmp_path / 'nep.txt'
    rows = [
        f'{version_token} 2 C H',
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0',
    ]
    p.write_text('\n'.join(rows))
    with pytest.raises(ValueError, match='Unsupported NEP version'):
        GPUNEP(str(p))


@pytest.mark.parametrize(
    'calculator',
    [(4, True), (4, True), (4, False)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md(PbTe, calculator, custom_parameters):
    """Tests run custom MD function in temporary directory."""
    PbTe.calc = calculator
    atoms = calculator.run_custom_md(custom_parameters, return_last_atoms=True)
    assert isinstance(atoms, Atoms)
    assert not np.allclose(atoms.get_positions(), PbTe.get_positions())

    if not calculator._use_temporary_directory:
        # Check that run file was properly written
        assert runfile_matches_parameters(
            os.path.join(calculator.directory, 'run.in'),
            custom_parameters,
            calculator.model_filename,
        )
    else:
        assert not os.path.exists(calculator.directory)


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_run_custom_md_only_prepare(PbTe, calculator, custom_parameters):
    """Tests run custom MD function in temporary directory."""
    PbTe.calc = calculator
    retval = calculator.run_custom_md(custom_parameters, only_prepare=True)
    assert retval is None

    # Check that run file was properly written
    assert runfile_matches_parameters(
        os.path.join(calculator.directory, 'run.in'),
        custom_parameters,
        calculator.model_filename,
    )


def test_run_custom_md_does_not_warn_for_unrelated_files(
    PbTe, custom_parameters, tmp_path
):
    """A directory holding only files unrelated to an earlier calculation should
    not warn, including the ``nep.txt`` the model itself is loaded from."""
    shutil.copy(nep4_fname, tmp_path / 'nep.txt')
    (tmp_path / 'notes.txt').write_text('unrelated\n')
    (tmp_path / 'trajectory.nc').write_bytes(b'unrelated')

    calculator = GPUNEP(str(tmp_path / 'nep.txt'), directory=str(tmp_path))
    PbTe.calc = calculator
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        calculator.run_custom_md(custom_parameters, only_prepare=True)


def test_run_custom_md_warns_about_earlier_run_and_names_files(
    PbTe, custom_parameters, tmp_path
):
    """Output left behind by an earlier calculation should warn, and the warning
    should name the offending files."""
    (tmp_path / 'thermo.out').write_text('0 0 0\n')

    calculator = GPUNEP(nep4_fname, directory=str(tmp_path))
    PbTe.calc = calculator
    with pytest.warns(UserWarning, match='contains files from an earlier calculation'):
        calculator.run_custom_md(custom_parameters, only_prepare=True)

    # A second preparation additionally picks up the files written by the first
    with pytest.warns(UserWarning, match='model.xyz, run.in, thermo.out'):
        calculator.run_custom_md(custom_parameters, only_prepare=True)


@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_run_custom_md_only_prepare_in_temporary_dir(
    PbTe, calculator, custom_parameters
):
    PbTe.calc = calculator
    with pytest.raises(ValueError) as e:
        calculator.run_custom_md(
            custom_parameters, return_last_atoms=True, only_prepare=True
        )
    assert 'Refusing to only prepare' in str(e)


@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_run_custom_md_with_discarded_result(PbTe, calculator, custom_parameters):
    """
    Tests that running without returning last atoms
    is prevented (because all results would be gone).
    """
    PbTe.calc = calculator
    with pytest.raises(ValueError) as e:
        calculator.run_custom_md(custom_parameters, return_last_atoms=False)
    assert 'Refusing to run in temporary directory' in str(e)


@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_run_custom_md_with_bad_input(PbTe, calculator, custom_parameters):
    """
    Tests that running without returning last atoms
    is prevented (because all results would be gone).
    """
    PbTe.calc = calculator
    custom_parameters[0] = ('bad', 'input')
    with pytest.raises(RuntimeError) as e:
        calculator.run_custom_md(custom_parameters, return_last_atoms=True)
    assert 'Calculator "gpunep" failed with command' in str(e)


@pytest.mark.parametrize(
    'calculator',
    [(4, True), (4, False)],
    indirect=['calculator'],
)
def test_write_input_tmpdir(PbTe, calculator, single_point_parameters):
    """Tests that function controlling writing of input files works."""
    calculator.write_input(PbTe)
    dirs = os.listdir(calculator.directory)
    assert 'model.xyz' in dirs
    assert 'run.in' in dirs

    # Check that content of run.in is proper single point calculation parameters
    assert runfile_matches_parameters(
        os.path.join(calculator.directory, 'run.in'),
        single_point_parameters,
        calculator.model_filename,
    )


@pytest.mark.parametrize(
    'calculator',
    [(4, True), (4, False), (4, False)],
    indirect=['calculator'],
)
def test_write_runfile(calculator, custom_parameters):
    """Tests that single point parameters input file is properly written."""
    calculator._write_runfile(custom_parameters)
    assert runfile_matches_parameters(
        os.path.join(calculator.directory, 'run.in'),
        custom_parameters,
        calculator.model_filename,
    )


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_write_runfile_with_specified_potential(calculator, custom_parameters):
    """Tests that single point parameters input file is properly written."""
    custom_parameters = [('potential', 'nep.txt')] + custom_parameters
    calculator._write_runfile(custom_parameters)
    assert runfile_matches_parameters(
        os.path.join(calculator.directory, 'run.in'), custom_parameters, 'nep.txt'
    )


@pytest.mark.parametrize(
    'calculator, target_energy, target_stress',
    [
        (
            (4, True),
            -5.5396168232,
            [
                -0.13677539,
                -0.13637859,
                -0.13605284,
                0.00181023,
                0.00128392,
                0.00011507,
            ],
        )
    ],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_potential_energy_and_stresses_from_file(
    PbTe, custom_parameters, calculator, target_energy, target_stress
):
    """Tests reading of potential energy and stresses."""
    PbTe.calc = calculator
    calculator.run_custom_md(custom_parameters, return_last_atoms=False)
    energy, stress = calculator.get_potential_energy_and_stresses_from_file()
    assert abs(energy - target_energy) < 1e-5
    assert np.allclose(stress, target_stress)


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_fail_to_get_potential_energy_and_stresses_from_file(PbTe, calculator, tmpdir):
    """Tests failure when reading potential energy and stresses."""
    PbTe.calc = calculator
    p = tmpdir.join('thermo.out')
    p.write('NaN NaN NaN NaN NaN NaN\n')
    with pytest.raises(ValueError) as e:
        calculator.get_potential_energy_and_stresses_from_file()
    assert 'Failed to extract energy and/or stresses:' in str(e)


@pytest.mark.parametrize('expected_energy', [-5.5740926266])
@pytest.mark.gpumd
def test_get_potential_energy_with_changed_environment_variable(PbTe, expected_energy):
    """Make sure setting the GPU identifier index explicitly does not change things"""
    calculator = GPUNEP(nep4_fname, gpu_identifier_index=0)
    PbTe.calc = calculator
    e = PbTe.get_potential_energy()
    assert abs(e - expected_energy) < 1e-5


@pytest.mark.gpumd
def test_run_custom_md_with_changed_environment_variable(PbTe, custom_parameters):
    """Make sure changing the number of GPUs does not change things"""
    calculator = GPUNEP(nep4_fname, gpu_identifier_index=0)
    PbTe.calc = calculator
    PbTe.calc = calculator
    atoms = calculator.run_custom_md(custom_parameters, return_last_atoms=True)
    assert isinstance(atoms, Atoms)
    assert not np.allclose(atoms.get_positions(), PbTe.get_positions())


@pytest.mark.gpumd
def test_assert_gpu_identifier_does_not_change_system_env(PbTe):
    """
    Assert that setting the GPU identifier in GPUMD does not
    change the system environment variable
    """
    device_before = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    calc = GPUNEP(nep4_fname, gpu_identifier_index=0)
    PbTe.calc = calc
    PbTe.get_potential_energy()
    device_after = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    assert device_after == device_before


@pytest.mark.gpumd
def test_succeed_to_set_gpu_identifier_to_None(PbTe):
    """Setting GPU identifier to None should not crash"""
    calc = GPUNEP(nep4_fname, gpu_identifier_index=None)
    PbTe.calc = calc
    PbTe.get_potential_energy()


@pytest.mark.gpumd
def test_fail_to_run_with_invalid_gpu_identifier(PbTe):
    """Tests failure when reading potential energy and stresses."""
    calc = GPUNEP(nep4_fname, gpu_identifier_index=1337)
    PbTe.calc = calc
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    # str() of the ExceptionInfo wrapper is abbreviated, so read the exception itself
    assert 'with error code 1' in str(e.value)
    # the reason GPUMD gave should be reported alongside the exit code
    assert 'GPUMD reported:' in str(e.value)
    assert 'no CUDA-capable device is detected' in str(e.value)


def _write_fake_gpumd(path, stderr_text):
    """Write an executable stand-in for GPUMD that fails with :attr:`stderr_text`.

    Using a script rather than the real binary keeps these checks runnable without a GPU.

    Parameters
    ----------
    path
        Where to write the script.
    stderr_text
        What the script should write to standard error before exiting with code 1.

    Returns
    -------
        The path as a string, ready to be passed as the :attr:`command` of a calculator.
    """
    path.write_text(f'#!/bin/sh\nprintf %s "{stderr_text}" >&2\nexit 1\n')
    path.chmod(0o755)
    return str(path)


def test_failure_reports_the_error_gpumd_gave(PbTe, tmp_path):
    """A GPUMD that rejects the input should have its explanation reported.

    This matters most for a version mismatch, where the exit code alone gives the user nothing
    to act on.
    """
    command = _write_fake_gpumd(
        tmp_path / 'fake_gpumd',
        'Input Error:\n    Error text: dump_force has been removed. '
        'Use dump_xyz <interval> <filename> force instead.')
    PbTe.calc = GPUNEP(nep4_fname, command=command)
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    assert 'dump_force has been removed' in str(e.value)
    assert 'Use dump_xyz' in str(e.value)


def test_failure_without_error_output_still_raises(PbTe, tmp_path):
    """A failure that says nothing on standard error should still surface as CalculationFailed."""
    command = _write_fake_gpumd(tmp_path / 'silent_gpumd', '')
    PbTe.calc = GPUNEP(nep4_fname, command=command)
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    assert 'GPUMD reported:' not in str(e.value)


@pytest.mark.parametrize(
    'calculator, target_forces',
    [
        (
            (4, True),
            [
                [0.41171489, 0.45593222, 0.55771159],
                [-0.41171489, -0.45593222, -0.55771159],
            ],
        )
    ],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_forces_from_file(PbTe, custom_parameters, calculator, target_forces):
    """Tests reading of potential energy and stresses."""
    PbTe.calc = calculator
    calculator.run_custom_md(custom_parameters, return_last_atoms=False)
    forces = calculator.get_forces_from_file()
    assert np.allclose(forces, target_forces, atol=1e-6)


@pytest.mark.parametrize(
    'calculator, expected_energy',
    [
        ((4, True), -5.5740909576),
        ((4, False), -5.5740909576),
    ],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_potential_energy(PbTe, calculator, expected_energy):
    """Tests standard way of calculating potential energy."""
    PbTe.calc = calculator
    e = PbTe.get_potential_energy()
    assert abs(e - expected_energy) < 1e-5


@pytest.mark.parametrize(
    'calculator, expected_forces',
    [
        (
            (4, True),
            [
                [-2.68340973e-01, -1.78743018e-01, 1.76923673e-06],
                [2.68340973e-01, 1.78743018e-01, -1.76923673e-06],
            ],
        ),
        (
            (4, False),
            [
                [-2.68340973e-01, -1.78743018e-01, 1.76923673e-06],
                [2.68340973e-01, 1.78743018e-01, -1.76923673e-06],
            ],
        ),
    ],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_forces(PbTe, calculator, expected_forces):
    """Tests standard way of calculating forces."""
    PbTe.calc = calculator
    forces = PbTe.get_forces()
    assert np.allclose(forces, expected_forces, atol=1e-6)


@pytest.mark.parametrize(
    'calculator, expected_stress',
    [
        (
            (4, True),
            [
                -1.37133437e-01,
                -1.36906274e-01,
                -1.36726348e-01,
                -2.94310701e-08,
                3.33591309e-08,
                5.93805205e-04,
            ],
        ),
        (
            (4, False),
            [
                -1.37133437e-01,
                -1.36906274e-01,
                -1.36726348e-01,
                -2.94310701e-08,
                3.33591309e-08,
                5.93805205e-04,
            ],
        ),
    ],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_stress(PbTe, calculator, expected_stress):
    """Tests standard way of calculating forces."""
    PbTe.calc = calculator
    stress = PbTe.get_stress()
    assert np.allclose(stress, expected_stress, atol=1e-6)


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_read_results(PbTe, calculator, custom_parameters):
    """Tests read_results function."""
    PbTe.calc = calculator
    calculator.run_custom_md(custom_parameters, return_last_atoms=False)
    assert len(calculator.results) == 0
    calculator.read_results()
    assert 'energy' in calculator.results
    assert 'forces' in calculator.results
    assert 'stress' in calculator.results


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_clean(PbTe, calculator, custom_parameters):
    """Tests that directories are properly deleted."""
    PbTe.calc = calculator
    calculator.run_custom_md(custom_parameters, return_last_atoms=True)
    assert os.path.exists(calculator.directory)
    calculator._clean()
    assert not os.path.exists(calculator.directory)


@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_make_new_tmp_directory(PbTe, calculator):
    """Tests creation of new tmp directory"""
    PbTe.calc = calculator
    assert os.path.exists(
        os.path.join(os.path.abspath(calculator.directory), calculator._potential_path)
    )
    assert os.path.exists(calculator.directory)
    current_tempdir = calculator.directory
    calculator._make_new_tmp_directory()
    assert os.path.exists(
        os.path.join(os.path.abspath(calculator.directory), calculator._potential_path)
    )
    assert calculator.directory == current_tempdir
    calculator._directory = None
    calculator._make_new_tmp_directory()
    assert calculator.directory != current_tempdir
    assert os.path.exists(
        os.path.join(os.path.abspath(calculator.directory), calculator._potential_path)
    )


@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_set_atoms(PbTe, calculator):
    """Tests set_atoms function"""
    assert calculator.atoms is None
    calculator.set_atoms(PbTe)
    assert isinstance(calculator.atoms, Atoms)


@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_set_directory(calculator, tmpdir):
    """Tests set_directory function"""
    assert calculator._use_temporary_directory
    calculator.set_directory(tmpdir)
    assert calculator.directory == tmpdir
    assert not calculator._use_temporary_directory
    assert os.path.exists(
        os.path.join(os.path.abspath(tmpdir), calculator._potential_path)
    )


@pytest.mark.parametrize(
    'calculator, expected_energy',
    [
        ((4, True), -5.5740909576),
        ((4, False), -5.5740909576),
    ],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_calculator_reuse(PbTe, calculator, expected_energy):
    """Test that calculator can be reused with different atoms object."""
    PbTe.calc = calculator
    e = PbTe.get_potential_energy()
    assert abs(e - expected_energy) < 1e-5
    new_structure = PbTe.repeat(2)
    new_structure.calc = calculator
    if not calculator._use_temporary_directory:
        with pytest.warns(UserWarning, match='contains files from an earlier calculation'):
            e = new_structure.get_potential_energy()
    else:
        e = new_structure.get_potential_energy()
    assert abs(e - 8 * expected_energy) < 1e-5


# ---- get_charges ----
@pytest.mark.parametrize(
    'calculator',
    [('4_charge', True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_charges(calculator):
    """Compares results to predicted values from the NEP module."""
    structure = read('tests/example_files/qnep/test.xyz')
    nep_charges = np.loadtxt('tests/example_files/qnep/charge_test.out')
    calculator.atoms = structure
    charges = calculator.get_charges()
    assert charges.shape == (len(structure),)
    assert np.allclose(charges, nep_charges, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    'calculator',
    [('4_charge', True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_charges_consistent_with_CPUNEP(calculator):
    """Compares results to predicted from the NEP_CPU-based CPU calculator."""
    structure = read('tests/example_files/qnep/test.xyz')
    calculator.atoms = structure
    charges = calculator.get_charges()
    assert charges.shape == (len(structure),)
    cpu_calculator = CPUNEP(nep4_charge_fname)
    cpu_calculator.atoms = structure
    cpu_charges = cpu_calculator.get_charges()
    assert np.allclose(cpu_charges, charges)


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_get_charges_invalid_potential(calculator, PbTe):
    """Raises a ValueError if the model is not a charge model."""
    calculator.atoms = PbTe
    with pytest.raises(PropertyNotImplementedError) as e:
        calculator.get_charges()
    assert 'charges property not implemented' in str(e)


# ---- get_born_effective_charges ----
@pytest.mark.parametrize(
    'calculator',
    [('4_charge', True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_born_effective_charges(calculator):
    """Compares results to output from DFT and predicted values from the NEP module."""
    structure = read('tests/example_files/qnep/test.xyz')
    becs_from_file = np.loadtxt('tests/example_files/qnep/bec_test.out')
    nep_bec = becs_from_file[:, :9]  # BECs predicted during training
    dft_bec = becs_from_file[:, 9:]  # BECs from DFT
    calculator.atoms = structure
    bec = calculator.get_born_effective_charges()
    max_delta = np.abs(bec - dft_bec).max()

    assert bec.shape == (len(structure), 9)
    # gpumd and nep executables should match down to float precision
    # bec_train/test.out is written down to 6 digits of precision.
    assert np.allclose(bec, nep_bec, atol=1e-5, rtol=1e-5)
    # This check serves as another regression test
    assert np.allclose(0.3432989861146245, max_delta, atol=1e-12, rtol=1e-5)


@pytest.mark.parametrize(
    'calculator',
    [('4_charge', True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_get_bec_consistent_with_CPUNEP(calculator):
    """Compares results to predicted from the NEP_CPU-based CPU calculator."""
    structure = read('tests/example_files/qnep/test.xyz')
    calculator.atoms = structure
    bec = calculator.get_born_effective_charges()
    assert bec.shape == (len(structure), 9)
    cpu_calculator = CPUNEP(nep4_charge_fname)
    cpu_calculator.atoms = structure
    cpu_bec = cpu_calculator.get_born_effective_charges()
    # GPUNEP uses floats and CPUNEP uses doubles, so there will be some difference here
    assert np.allclose(cpu_bec, bec, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_get_born_effective_charges_invalid_potential(calculator, PbTe):
    """Raises a ValueError if the model is not a charge model."""
    calculator.atoms = PbTe
    with pytest.raises(ValueError) as e:
        calculator.get_born_effective_charges()
    assert (
        'This model does not support the calculation of Born effective charges.'
        in str(e)
    )
