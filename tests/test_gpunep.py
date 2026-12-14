import os
import shutil
import tempfile
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from ase.build import bulk, molecule
from ase.calculators.calculator import CalculationFailed, Parameters, PropertyNotImplementedError
from ase.stress import full_3x3_to_voigt_6_stress

from calorine.calculators import GPUNEP, CPUNEP
from calorine.calculators.gpunep import _FORMAT_1_MODEL_FILE
from calorine.env import calorine_getenv
from calorine.nep.model import _is_format_1, read_model
from calorine.gpumd import (
    read_dipole, read_dpdt, read_msd, read_polarizability, read_sdc, read_shc, read_thermo,
    read_viscosity
)

nep4_fname = 'tests/nep_models/nep4_PbTe.txt'
nep4_charge_fname = 'tests/nep_models/qnep_BTO.txt'


@pytest.fixture
def single_point_parameters() -> list[tuple]:
    """MD parameters to calculate single point potential energy."""
    return [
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
def sdc_parameters() -> list[tuple]:
    """MD parameters that enable compute_sdc, sized to keep the run fast
    while covering enough steps for the requested correlation length."""
    return [
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 1),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('compute_sdc', [1, 5]),
        ('run', 30),
    ]


@pytest.fixture
def msd_parameters() -> list[tuple]:
    """MD parameters that enable compute_msd, sized to keep the run fast
    while covering enough steps for the requested correlation length."""
    return [
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 1),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('compute_msd', [1, 5]),
        ('run', 30),
    ]


@pytest.fixture
def viscosity_parameters() -> list[tuple]:
    """MD parameters that enable compute_viscosity, sized to keep the run
    fast while covering enough steps for the requested correlation length."""
    return [
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 1),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('compute_viscosity', [1, 5]),
        ('run', 30),
    ]


@pytest.fixture
def shc_parameters() -> list[tuple]:
    """MD parameters that enable compute_shc, sized to keep the run fast.
    GPUMD requires Nc >= 100 for compute_shc."""
    return [
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 1),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('compute_shc', [1, 100, 1, 5, 50]),  # sample_interval, Nc, direction, num_omega, max_omega
        ('run', 150),
    ]


@pytest.fixture
def dpdt_parameters() -> list[tuple]:
    """MD parameters that enable compute_dpdt, sized to keep the run fast."""
    return [
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 1),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('compute_dpdt', 2),
        ('run', 10),
    ]


@pytest.fixture
def H2O() -> Atoms:
    """A single water molecule in a large, non-periodic cell; compatible
    with the committed O/H NEP4 energy/dipole/polarizability models used
    below."""
    structure = molecule('H2O')
    structure.set_cell([20, 20, 20])
    structure.center()
    structure.pbc = False
    return structure


@pytest.fixture
def dipole_parameters() -> list[tuple]:
    """MD parameters that enable dump_dipole. Supplying `potential` here
    ourselves (twice) is required: GPUMD's dump_dipole needs both a driving
    energy potential and a secondary dipole-only potential, and GPUNEP only
    auto-writes its own `potential` line when the caller doesn't supply one
    at all."""
    # gpumd reads a model file in format 1 only, and GPUNEP converts only its own model.
    energy_model = os.path.abspath('tests/nep_models/format_1/nep4_water.txt')
    dipole_model = os.path.abspath('tests/nep_models/format_1/nep4_dipole_water.txt')
    return [
        ('potential', energy_model),
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 0.5),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('dump_dipole', (2, dipole_model)),
        ('run', 10),
    ]


@pytest.fixture
def polarizability_parameters() -> list[tuple]:
    """MD parameters that enable dump_polarizability, using the same
    two-potential setup as dipole_parameters (driving energy potential plus
    a secondary polarizability-only potential)."""
    energy_model = os.path.abspath('tests/nep_models/format_1/nep4_water.txt')
    polarizability_model = os.path.abspath(
        'tests/nep_models/format_1/nep4_polarizability_water.txt'
    )
    return [
        ('potential', energy_model),
        ('velocity', [300, 'seed', 12345]),
        ('time_step', 0.5),
        ('ensemble', ['nvt_ber', 300, 300, 100]),
        ('dump_polarizability', (2, polarizability_model)),
        ('run', 10),
    ]


@pytest.fixture
def system_temporary_directory(tmp_path, monkeypatch):
    """Directory in which :mod:`tempfile` creates temporary directories during the test."""
    directory = tmp_path / 'system_temporary_directory'
    directory.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(directory))
    return directory


@pytest.fixture
def calculator(request, tmpdir, system_temporary_directory) -> GPUNEP:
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
    assert calc.command == calorine_getenv('GPUMD_COMMAND') + ' > stdout 2> stderr'
    assert calc.model_filename == fname
    assert calc._use_temporary_directory
    assert set(tuple(calc.supported_species)) == species


def _read_potential_path(directory):
    """Returns the path of the model that the potential line of run.in names."""
    with open(os.path.join(directory, 'run.in')) as f:
        tokens = next(line.split() for line in f if line.startswith('potential'))
    return os.path.join(directory, tokens[1])


def test_legacy_model_is_passed_to_gpumd_in_format_1(PbTe, tmp_path):
    """gpumd reads format 1 only, so a legacy model is converted into the run directory."""
    calculator = GPUNEP(nep4_fname, directory=str(tmp_path))
    calculator.write_input(PbTe)
    potential_path = _read_potential_path(str(tmp_path))
    assert os.path.dirname(os.path.abspath(potential_path)) == str(tmp_path)
    assert _is_format_1(potential_path)
    results = []
    for model_filename in (nep4_fname, potential_path):
        structure = PbTe.copy()
        structure.calc = CPUNEP(model_filename)
        results.append((structure.get_potential_energy(), structure.get_forces()))
    assert results[1][0] == results[0][0]
    assert np.array_equal(results[1][1], results[0][1])


def test_legacy_model_is_read_once(PbTe, tmp_path, monkeypatch):
    """A legacy model is converted when the calculator is created, and each run writes the
    lines of that conversion."""
    import calorine.calculators.gpunep as gpunep_module
    calls = []

    def counting_read_model(*args, **kwargs):
        calls.append(args)
        return read_model(*args, **kwargs)

    monkeypatch.setattr(gpunep_module, 'read_model', counting_read_model)
    calculator = GPUNEP(nep4_fname, directory=str(tmp_path))
    calculator.write_input(PbTe)
    calculator.write_input(PbTe)
    assert len(calls) == 1
    expected_path = tmp_path / 'expected.txt'
    read_model(nep4_fname).write(str(expected_path))
    assert (tmp_path / _FORMAT_1_MODEL_FILE).read_text() == expected_path.read_text()


def test_legacy_model_warns():
    """A legacy model is accepted with a warning that it is converted before each run."""
    with pytest.warns(UserWarning, match='legacy format'):
        GPUNEP(nep4_fname)


def test_format_1_model_does_not_warn():
    """A model in format 1 is accepted without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        GPUNEP('tests/nep_models/format_1/nep4_PbTe.txt')


def test_format_1_model_is_passed_to_gpumd_as_is(PbTe, tmp_path):
    """A model in format 1 is named in run.in where it is."""
    model_filename = 'tests/nep_models/format_1/nep4_PbTe.txt'
    calculator = GPUNEP(model_filename, directory=str(tmp_path))
    calculator.write_input(PbTe)
    assert os.path.samefile(_read_potential_path(str(tmp_path)), model_filename)


def test_format_1_model_at_the_name_of_the_converted_copy_is_kept(PbTe, tmp_path):
    """A model in format 1 at nep_format_1.txt in the run directory is named in run.in, and
    is left unchanged without a warning."""
    model_path = tmp_path / _FORMAT_1_MODEL_FILE
    shutil.copy('tests/nep_models/format_1/nep4_PbTe.txt', model_path)
    text = model_path.read_text()
    calculator = GPUNEP(str(model_path), directory=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        calculator.write_input(PbTe)
    assert model_path.read_text() == text
    assert os.path.samefile(_read_potential_path(str(tmp_path)), model_path)


def test_legacy_model_at_the_name_of_the_converted_copy_raises(PbTe, tmp_path):
    """A legacy model at nep_format_1.txt in the run directory cannot be converted in place,
    and is left unchanged."""
    model_path = tmp_path / _FORMAT_1_MODEL_FILE
    shutil.copy(nep4_fname, model_path)
    text = model_path.read_text()
    calculator = GPUNEP(str(model_path), directory=str(tmp_path))
    with pytest.raises(ValueError, match='cannot be converted in place'):
        calculator.write_input(PbTe)
    assert model_path.read_text() == text


def test_run_custom_md_keeps_a_potential_named_in_the_parameters(
    PbTe, custom_parameters, tmp_path
):
    """A model file at nep_format_1.txt that the parameters name is left in place."""
    model_path = tmp_path / _FORMAT_1_MODEL_FILE
    shutil.copy('tests/nep_models/format_1/nep4_PbTe.txt', model_path)
    calculator = GPUNEP(nep4_fname, directory=str(tmp_path))
    PbTe.calc = calculator
    calculator.run_custom_md([('potential', _FORMAT_1_MODEL_FILE)] + list(custom_parameters),
                             only_prepare=True)
    assert model_path.exists()
    assert _read_potential_path(str(tmp_path)) == str(model_path)


def _write_legacy_variant(tmp_path, nep_file, prefix, replacement):
    """Writes ``nep_file`` with the line that starts with ``prefix`` replaced."""
    lines = Path(nep_file).read_text().splitlines()
    lines = [replacement if line.startswith(prefix) else line for line in lines]
    path = tmp_path / 'nep.txt'
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


@pytest.mark.parametrize('nep_file, prefix, replacement, message', [
    ('tests/nep_models/nep_cm1.txt', 'cutoff', 'cutoff 8 4 7 4 6 3 256 44',
     'cannot have typewise cutoffs'),
    (nep4_fname, 'ANN', 'ANN 30 +5', 'two hidden layers'),
])
def test_init_refuses_legacy_model_that_cannot_be_converted(
        tmp_path, nep_file, prefix, replacement, message):
    """A legacy model that cannot be written in format 1 is refused at construction, without
    the warning that it is converted."""
    path = _write_legacy_variant(tmp_path, nep_file, prefix, replacement)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match=message):
            GPUNEP(path)
    assert not [w for w in record if 'legacy format' in str(w.message)]


def test_init_stores_model_filename_as_string():
    """Test that a path given as a Path object is stored as a string."""
    calc = GPUNEP(Path(nep4_fname))
    assert isinstance(calc.model_filename, str)
    assert calc.model_filename == nep4_fname


@pytest.mark.parametrize(
    'directory, command, expected_command',
    [
        (
            'tmp',
            'export CUDA_VISIBLE_DEVICES=1 && custom_command',
            'export CUDA_VISIBLE_DEVICES=1 && custom_command > stdout 2> stderr',
        ),
        ('tmp', 'custom_command', 'custom_command > stdout 2> stderr'),
        ('tmp', 'custom_command > out', 'custom_command > out 2> stderr'),
        ('tmp', 'custom_command > out 2> err', 'custom_command > out 2> err'),
        ('tmp', 'custom_command 2> err', 'custom_command > stdout 2> err'),
        ('tmp', 'custom_command 2>&1', 'custom_command > stdout 2>&1'),
        (None, 'custom_command 2> err', 'custom_command > stdout 2> err'),
    ],
)
def test_init_with_custom_settings(directory, command, expected_command):
    """Test initialization with custom settings."""
    calc = GPUNEP(
        nep4_fname,
        directory=directory,
        label='custom_label',
        command=command,
    )
    assert calc.command == expected_command
    assert calc.model_filename == nep4_fname
    assert calc._use_temporary_directory == (directory is None)


def test_init_with_command_from_environment_variable(monkeypatch):
    """Test that GPUNEP falls back to CALORINE_GPUMD_COMMAND when set."""
    monkeypatch.setenv('CALORINE_GPUMD_COMMAND', 'custom_gpumd')
    calc = GPUNEP(nep4_fname)
    assert calc.command == 'custom_gpumd > stdout 2> stderr'


def test_init_with_explicit_command_overrides_environment_variable(monkeypatch):
    """Test that an explicit command argument wins over CALORINE_GPUMD_COMMAND."""
    monkeypatch.setenv('CALORINE_GPUMD_COMMAND', 'custom_gpumd')
    calc = GPUNEP(nep4_fname, command='other_gpumd')
    assert calc.command == 'other_gpumd > stdout 2> stderr'


def test_init_refuses_two_hidden_layers(tmp_path):
    """gpumd reads one hidden layer, so a second one is refused."""
    lines = Path(nep4_fname).read_text().splitlines()
    lines = ['ANN 30 3' if line.startswith('ANN') else line for line in lines]
    fname = tmp_path / 'nep.txt'
    fname.write_text('\n'.join(lines) + '\n')
    with pytest.raises(ValueError, match='two hidden layers'):
        GPUNEP(fname)


TEMPERATURE_FILES = [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
]


def _aucu_supercell():
    structure = bulk('Cu', 'fcc', a=3.7, cubic=True).repeat((2, 1, 1))
    structure.symbols[[0, 3]] = 'Au'
    structure.rattle(0.08, seed=4)
    return structure


def _read_ensemble_line(directory):
    with open(os.path.join(directory, 'run.in')) as f:
        return next(line.split() for line in f if line.startswith('ensemble'))


def test_single_point_runs_temperature_model_at_the_temperature(tmp_path):
    """gpumd takes the temperature input of the network from the target temperature of the
    ensemble, and the temperature argument takes precedence over info['temperature']."""
    atoms = _aucu_supercell()
    atoms.info['temperature'] = 450
    calc = GPUNEP(TEMPERATURE_FILES[0], directory=str(tmp_path))
    calc.write_input(atoms)
    assert _read_ensemble_line(tmp_path) == ['ensemble', 'nvt_ber', '450.0', '450.0', '100']

    calc = GPUNEP(TEMPERATURE_FILES[0], directory=str(tmp_path), temperature=1250)
    with pytest.warns(UserWarning, match='earlier calculation'):
        calc.write_input(atoms)
    assert _read_ensemble_line(tmp_path) == ['ensemble', 'nvt_ber', '1250.0', '1250.0', '100']


def test_single_point_of_other_models_runs_nve(tmp_path):
    calc = GPUNEP(nep4_fname, directory=str(tmp_path))
    calc.write_input(bulk('PbTe', crystalstructure='rocksalt', a=6.0))
    assert _read_ensemble_line(tmp_path) == ['ensemble', 'nve']


@pytest.mark.parametrize('temperature, match', [
    (None, 'needs a temperature'),
    (0, 'positive'),
    (-10, 'finite and non-negative'),
])
def test_single_point_refuses_missing_or_invalid_temperature(tmp_path, temperature, match):
    calc = GPUNEP(TEMPERATURE_FILES[0], directory=str(tmp_path), temperature=temperature)
    with pytest.raises(ValueError, match=match):
        calc.write_input(_aucu_supercell())


def test_init_creates_no_temporary_directory(system_temporary_directory):
    calc = GPUNEP(nep4_fname)
    assert calc.directory is None
    assert os.listdir(system_temporary_directory) == []


def test_label_without_directory():
    assert GPUNEP(nep4_fname).label == 'GPUNEP'
    assert GPUNEP(nep4_fname, label='abc').label == 'abc'


def test_label_with_directory_names_the_directory(tmp_path):
    calc = GPUNEP(nep4_fname, label=f'{tmp_path}/abc')
    assert calc.directory == str(tmp_path)
    assert not calc._use_temporary_directory


@pytest.mark.parametrize('assign', [
    lambda calc: setattr(calc, 'label', 'abc'),
    lambda calc: calc.set_label(None),
])
def test_label_without_directory_assigned_later_keeps_the_temporary_directory(assign):
    calc = GPUNEP(nep4_fname)
    assign(calc)
    assert calc.directory is None
    assert calc._use_temporary_directory
    with pytest.raises(FileNotFoundError, match='removes its temporary directory'):
        calc.get_forces_from_file()


def test_execute_without_input_raises():
    with pytest.raises(FileNotFoundError, match='call write_input first'):
        GPUNEP(nep4_fname).execute()


@pytest.mark.parametrize('assign', [
    lambda calc, directory: setattr(calc, 'directory', directory),
    lambda calc, directory: setattr(calc, 'label', f'{directory}/abc'),
    lambda calc, directory: calc.set_directory(directory),
])
def test_directory_assigned_later_is_used_and_kept(
    PbTe, tmp_path, system_temporary_directory, assign
):
    """A directory assigned after construction is where the next calculation runs, and is kept.
    The temporary directory of an earlier direct call of write_input is removed."""
    directory = tmp_path / 'user_directory'
    directory.mkdir()
    (directory / 'results.txt').write_text('keep\n')
    calc = GPUNEP(nep4_fname)
    calc.write_input(PbTe)
    assign(calc, str(directory))
    assert not calc._use_temporary_directory
    calc.write_input(PbTe)
    assert os.path.exists(_read_potential_path(str(directory)))
    with calc._run_directory():
        assert calc.directory == str(directory)
    assert calc.directory == str(directory)
    assert (directory / 'results.txt').read_text() == 'keep\n'
    assert os.listdir(system_temporary_directory) == []


@pytest.mark.parametrize('method', [
    'get_potential_energy_and_stresses_from_file',
    'get_forces_from_file',
    'get_charges_and_becs_from_file',
])
def test_reading_output_without_directory_raises(method):
    calc = GPUNEP(nep4_fname)
    with pytest.raises(FileNotFoundError, match='removes its temporary directory'):
        getattr(calc, method)()


def test_refused_temperature_leaves_no_temporary_directory(system_temporary_directory):
    structure = _aucu_supercell()
    structure.calc = GPUNEP(TEMPERATURE_FILES[0])
    with pytest.raises(ValueError, match='needs a temperature'):
        structure.get_potential_energy()
    assert structure.calc.directory is None
    assert os.listdir(system_temporary_directory) == []


@pytest.mark.parametrize('return_last_atoms, only_prepare', [(False, False), (True, True)])
def test_refused_run_custom_md_leaves_no_temporary_directory(
    PbTe, custom_parameters, system_temporary_directory, return_last_atoms, only_prepare
):
    PbTe.calc = GPUNEP(nep4_fname)
    with pytest.raises(ValueError, match='Refusing'):
        PbTe.calc.run_custom_md(custom_parameters, return_last_atoms=return_last_atoms,
                                only_prepare=only_prepare)
    assert os.listdir(system_temporary_directory) == []


@pytest.mark.gpumd
def test_calculations_remove_their_temporary_directories(
    PbTe, custom_parameters, system_temporary_directory
):
    PbTe.calc = GPUNEP(nep4_fname)
    PbTe.get_potential_energy()
    PbTe.calc.run_custom_md(custom_parameters, return_last_atoms=True)
    assert PbTe.calc.directory is None
    assert os.listdir(system_temporary_directory) == []


def test_temperature_refused_for_other_models():
    with pytest.raises(ValueError, match='Only a temperature model takes a temperature'):
        GPUNEP(nep4_fname, temperature=300)
    calc = GPUNEP(nep4_fname)
    with pytest.raises(ValueError, match='Only a temperature model takes a temperature'):
        calc.set(temperature=300)


def test_temperature_change_is_a_change_of_state():
    """A change of info['temperature'] or of the temperature parameter discards the results
    of a temperature model."""
    atoms = _aucu_supercell()
    atoms.info['temperature'] = 300
    calc = GPUNEP(TEMPERATURE_FILES[0])
    calc.atoms = atoms.copy()
    calc.results = {'energy': 1.0}
    assert calc.check_state(atoms) == []
    atoms.info['temperature'] = 600
    assert calc.check_state(atoms) == ['temperature']
    calc.set(temperature=900)
    assert calc.results == {}
    assert calc.parameters['temperature'] == 900


@pytest.mark.parametrize('fname', TEMPERATURE_FILES)
@pytest.mark.gpumd
def test_temperature_model_agrees_with_cpunep(fname):
    """GPUNEP and CPUNEP agree on the free energy, the forces and the stress of a temperature
    model at three temperatures."""
    for temperature in [50, 300, 1200]:
        atoms = _aucu_supercell()
        atoms.info['temperature'] = temperature
        atoms.calc = CPUNEP(fname)
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        stress = atoms.get_stress()
        atoms.calc = GPUNEP(fname)
        # gpumd evaluates in single precision. The largest residuals with GPUMD 2c93346f are
        # 2.0e-7 eV/atom, 5.9e-6 eV/Å and 6.1e-8 eV/Å^3.
        assert atoms.get_potential_energy() / len(atoms) == pytest.approx(
            energy / len(atoms), abs=1e-6)
        assert atoms.get_potential_energy(force_consistent=True) == \
            atoms.get_potential_energy()
        assert np.allclose(atoms.get_forces(), forces, atol=1e-4, rtol=0)
        assert np.allclose(atoms.get_stress(), stress, atol=1e-6, rtol=0)


@pytest.mark.gpumd
def test_run_custom_md_with_temperature_model(tmp_path):
    """run_custom_md runs a temperature model, which takes the temperature from the
    ensemble."""
    calc = GPUNEP(TEMPERATURE_FILES[0], directory=str(tmp_path))
    calc.atoms = _aucu_supercell().repeat(2)
    calc.run_custom_md([('dump_thermo', 10),
                        ('velocity', 600),
                        ('time_step', 1),
                        ('ensemble', ['nvt_ber', 600, 600, 100]),
                        ('run', 50)])
    thermo = read_thermo(str(tmp_path / 'thermo.out'))
    assert len(thermo) == 5
    assert np.all(np.isfinite(thermo['PE']))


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
def test_run_custom_md(PbTe, calculator, custom_parameters, system_temporary_directory):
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
            _FORMAT_1_MODEL_FILE,
        )
    else:
        assert calculator.directory is None
        assert os.listdir(system_temporary_directory) == []


@pytest.mark.gpumd
def test_run_custom_md_returns_stress_without_kinetic_contribution(custom_parameters):
    """The stress of the atoms that run_custom_md returns is the stress of CPUNEP on the same
    frame, without the kinetic contribution that the stress= field of dump_xyz carries."""
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.5, cubic=True)
    structure.rattle(stdev=0.05, seed=1)
    structure.calc = GPUNEP(nep4_fname)
    frame = structure.calc.run_custom_md(custom_parameters, return_last_atoms=True)
    stress = frame.get_stress()
    reference = frame.copy()
    reference.calc = CPUNEP(nep4_fname)
    # The kinetic contribution in stress= reaches 8e-4 eV/Å^3 here.
    assert np.allclose(stress, reference.get_stress(), atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md_compute_sdc_produces_readable_sdc_out(
    PbTe, calculator, sdc_parameters
):
    """Runs a short real MD with compute_sdc enabled and verifies the
    resulting sdc.out is written with the new header format and can be
    parsed by read_sdc."""
    PbTe.calc = calculator
    calculator.run_custom_md(sdc_parameters, return_last_atoms=False)

    sdc_path = os.path.join(calculator.directory, 'sdc.out')
    assert os.path.exists(sdc_path)
    with open(sdc_path) as f:
        assert f.readline().startswith('#')

    df = read_sdc(sdc_path)
    assert list(df.columns) == [
        'time_ps', 'vacx', 'vacy', 'vacz', 'sdcx', 'sdcy', 'sdcz',
    ]
    assert len(df) == 5
    assert np.all(np.isfinite(df.to_numpy()))
    assert df.time_ps.iloc[0] == 0
    assert (df.time_ps.diff().dropna() >= 0).all()


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md_compute_viscosity_produces_readable_viscosity_out(
    PbTe, calculator, viscosity_parameters
):
    """Runs a short real MD with compute_viscosity enabled and verifies the
    resulting viscosity.out is written with the new header format and can
    be parsed by read_viscosity."""
    PbTe.calc = calculator
    calculator.run_custom_md(viscosity_parameters, return_last_atoms=False)

    viscosity_path = os.path.join(calculator.directory, 'viscosity.out')
    assert os.path.exists(viscosity_path)
    with open(viscosity_path) as f:
        assert f.readline().startswith('#')

    df = read_viscosity(viscosity_path)
    expected_columns = ['time_ps']
    expected_columns += [
        f'sacf_{c}' for c in ['xx', 'yy', 'zz', 'xy', 'xz', 'yz', 'yx', 'zx', 'zy']
    ]
    expected_columns += [
        f'visc_{c}' for c in ['xx', 'yy', 'zz', 'xy', 'xz', 'yz', 'yx', 'zx', 'zy']
    ]
    assert list(df.columns) == expected_columns
    assert len(df) == 5
    assert np.all(np.isfinite(df.to_numpy()))
    assert df.time_ps.iloc[0] == 0
    assert (df.time_ps.diff().dropna() >= 0).all()


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md_compute_msd_produces_readable_msd_out(
    PbTe, calculator, msd_parameters
):
    """Runs a short real MD with compute_msd enabled and verifies the
    resulting msd.out is written with the new header format and can be
    parsed by read_msd."""
    PbTe.calc = calculator
    calculator.run_custom_md(msd_parameters, return_last_atoms=False)

    msd_path = os.path.join(calculator.directory, 'msd.out')
    assert os.path.exists(msd_path)
    with open(msd_path) as f:
        assert f.readline().startswith('#')

    df = read_msd(msd_path)
    assert list(df.columns) == [
        'time_ps', 'msdx', 'msdy', 'msdz', 'sdcx', 'sdcy', 'sdcz',
    ]
    assert len(df) == 5
    assert np.all(np.isfinite(df.to_numpy()))
    assert df.time_ps.iloc[0] == 0
    assert (df.time_ps.diff().dropna() >= 0).all()


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md_dump_thermo_produces_readable_thermo_out(
    PbTe, calculator, custom_parameters
):
    """Runs a short real MD (dump_thermo is already part of
    `custom_parameters`) and verifies the resulting thermo.out is written
    with the new header format and can be parsed by read_thermo."""
    PbTe.calc = calculator
    calculator.run_custom_md(custom_parameters, return_last_atoms=False)

    thermo_path = os.path.join(calculator.directory, 'thermo.out')
    assert os.path.exists(thermo_path)
    with open(thermo_path) as f:
        assert f.readline().startswith('#')

    df = read_thermo(thermo_path)
    assert 'time_ps' in df.columns
    assert len(df) == 3
    assert np.all(np.isfinite(df[['time_ps', 'T', 'volume', 'pressure']].to_numpy()))
    # `dump_thermo 10` with `time_step 1` fs
    np.testing.assert_allclose(df.time_ps.to_numpy(), [0.010, 0.020, 0.030])
    assert (df.time_ps.diff().dropna() >= 0).all()


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md_compute_shc_produces_readable_shc_out(
    PbTe, calculator, shc_parameters
):
    """Runs a short real MD with compute_shc enabled and verifies the
    resulting shc.out is written with the new header format and can be
    parsed by read_shc."""
    PbTe.calc = calculator
    calculator.run_custom_md(shc_parameters, return_last_atoms=False)

    shc_path = os.path.join(calculator.directory, 'shc.out')
    assert os.path.exists(shc_path)
    with open(shc_path) as f:
        assert f.readline().startswith('#')

    correlation, shc = read_shc(shc_path)
    assert list(correlation.columns) == ['time_ps', 'ki', 'ko']
    assert list(shc.columns) == ['omega_THz', 'shc_i', 'shc_o']
    assert len(correlation) == 2 * 100 - 1  # Nc = 100
    assert len(shc) == 5  # num_omega
    assert np.all(np.isfinite(correlation.to_numpy()))
    assert np.all(np.isfinite(shc.to_numpy()))


@pytest.mark.parametrize(
    'calculator',
    [('4_charge', True)],
    indirect=['calculator'],
)
@pytest.mark.gpumd
def test_run_custom_md_compute_dpdt_produces_readable_dpdt_out(calculator, dpdt_parameters):
    """Runs a short real MD with compute_dpdt enabled (using the existing
    charge-capable qNEP model/structure pairing) and verifies the resulting
    dpdt.out is written with the new header format and can be parsed by
    read_dpdt."""
    structure = read('tests/example_files/qnep/test.xyz')
    structure.calc = calculator
    calculator.run_custom_md(dpdt_parameters, return_last_atoms=False)

    dpdt_path = os.path.join(calculator.directory, 'dpdt.out')
    assert os.path.exists(dpdt_path)
    with open(dpdt_path) as f:
        assert f.readline().startswith('#')

    df = read_dpdt(dpdt_path)
    assert list(df.columns) == ['time_fs', 'dpdt_x', 'dpdt_y', 'dpdt_z', 'P_x', 'P_y', 'P_z']
    assert len(df) == 5
    assert np.all(np.isfinite(df.to_numpy()))


@pytest.mark.gpumd
def test_run_custom_md_dump_dipole_produces_readable_dipole_out(H2O, dipole_parameters, tmpdir):
    """Runs a short real MD with dump_dipole enabled (a driving energy
    potential plus a secondary dipole-only potential) and verifies the
    resulting dipole.out is written with the new header format and can be
    parsed by read_dipole."""
    calculator = GPUNEP('tests/nep_models/nep4_water.txt', directory=tmpdir)
    H2O.calc = calculator
    calculator.run_custom_md(dipole_parameters, return_last_atoms=False)

    dipole_path = os.path.join(calculator.directory, 'dipole.out')
    assert os.path.exists(dipole_path)
    with open(dipole_path) as f:
        assert f.readline().startswith('#')

    df = read_dipole(dipole_path)
    assert list(df.columns) == ['time_ps', 'step', 'dipole_x', 'dipole_y', 'dipole_z']
    assert len(df) == 5
    assert np.all(np.isfinite(df[['dipole_x', 'dipole_y', 'dipole_z']].to_numpy()))


@pytest.mark.gpumd
def test_run_custom_md_dump_polarizability_produces_readable_polarizability_out(
    H2O, polarizability_parameters, tmpdir
):
    """Runs a short real MD with dump_polarizability enabled (a driving
    energy potential plus a secondary polarizability-only potential) and
    verifies the resulting polarizability.out is written with the new
    header format and can be parsed by read_polarizability."""
    calculator = GPUNEP('tests/nep_models/nep4_water.txt', directory=tmpdir)
    H2O.calc = calculator
    calculator.run_custom_md(polarizability_parameters, return_last_atoms=False)

    polarizability_path = os.path.join(calculator.directory, 'polarizability.out')
    assert os.path.exists(polarizability_path)
    with open(polarizability_path) as f:
        assert f.readline().startswith('#')

    df = read_polarizability(polarizability_path)
    assert list(df.columns) == [
        'time_ps', 'step', 'pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx']
    assert len(df) == 5
    assert np.all(np.isfinite(
        df[['pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx']].to_numpy()))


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
        _FORMAT_1_MODEL_FILE,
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


@pytest.mark.parametrize('link', [os.symlink, os.link])
@pytest.mark.parametrize('filename', ['run.in', 'model.xyz', _FORMAT_1_MODEL_FILE])
def test_input_file_linked_from_the_run_directory_is_left_unchanged(
    PbTe, custom_parameters, tmp_path, filename, link
):
    """A calculation replaces a link among its input files instead of writing through it."""
    target = tmp_path / 'unrelated.txt'
    target.write_text('unrelated\n')
    directory = tmp_path / 'run'
    directory.mkdir()
    link(target, directory / filename)

    calculator = GPUNEP(nep4_fname, directory=str(directory))
    PbTe.calc = calculator
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', '.*earlier calculation', UserWarning)
        calculator.run_custom_md(custom_parameters, only_prepare=True)
    assert target.read_text() == 'unrelated\n'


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


@pytest.mark.gpumd
@pytest.mark.parametrize(
    'calculator',
    [(4, False)],
    indirect=['calculator'],
)
def test_run_custom_md_with_bad_input(
    PbTe, calculator, custom_parameters, system_temporary_directory
):
    """
    Tests that GPUMD rejects a run file holding an unknown keyword, and that the temporary
    directory is removed.
    """
    PbTe.calc = calculator
    custom_parameters[0] = ('bad', 'input')
    with pytest.raises(RuntimeError) as e:
        calculator.run_custom_md(custom_parameters, return_last_atoms=True)
    assert 'Calculator "gpunep" failed with command' in str(e)
    assert os.listdir(system_temporary_directory) == []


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
        _FORMAT_1_MODEL_FILE,
    )


@pytest.mark.parametrize(
    'calculator',
    [(4, True), (4, False), (4, False)],
    indirect=['calculator'],
)
def test_write_runfile(calculator, custom_parameters):
    """Tests that single point parameters input file is properly written."""
    with calculator._run_directory():
        calculator._write_runfile(custom_parameters)
        assert runfile_matches_parameters(
            os.path.join(calculator.directory, 'run.in'),
            custom_parameters,
            _FORMAT_1_MODEL_FILE,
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
                -0.13416398,
                -0.13439310,
                -0.13501674,
                0.00324447,
                0.00292877,
                0.00239209,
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
    write(str(tmpdir.join('movie.xyz')), PbTe.copy(), format='extxyz')
    with pytest.raises(ValueError) as e:
        calculator.get_potential_energy_and_stresses_from_file()
    assert 'Failed to extract energy and/or stresses from the last frame' in str(e.value)


def _movie_frame(comment_fields: str) -> str:
    """Returns one frame of movie.xyz with the comment line that dump_xyz of GPUMD writes."""
    return ('2\n'
            'Time=0.00000100 pbc="T T T" Lattice="4 0 0 1 5 0 0 0 6"'
            f'{comment_fields} Properties=species:S:1:pos:R:3:forces:R:3\n'
            'Pb 0 0 0 0.1 0.2 0.3\n'
            'Te 2 2 2 -0.1 -0.2 -0.3\n')


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_get_potential_energy_and_stresses_from_handwritten_file(calculator, tmpdir):
    """Tests the energy and the stress read from the last frame of a movie.xyz written by hand."""
    # The first frame differs from the last one, which the reader has to take.
    # The stress= field differs from -virial / V, which the reader has to ignore.
    fields = (' energy=-7.5 virial="1 6 5 6 2 4 5 4 3" stress="9 9 9 9 9 9 9 9 9"',
              ' energy=-8.5 virial="1.2 0.6 0.5 0.6 2.4 0.4 0.5 0.4 3.6" '
              'stress="9 9 9 9 9 9 9 9 9"')
    with open(tmpdir.join('movie.xyz'), 'w') as f:
        f.write(_movie_frame(fields[0]) + _movie_frame(fields[1]))
    energy, stress = calculator.get_potential_energy_and_stresses_from_file()
    volume = 4 * 5 * 6
    assert energy == -8.5
    # ASE Voigt order xx, yy, zz, yz, xz, xy.
    assert np.allclose(stress, -np.array([1.2, 2.4, 3.6, 0.4, 0.5, 0.6]) / volume)
    assert np.allclose(calculator.get_forces_from_file(), [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])

    calculator.read_results()
    assert calculator.results['energy'] == energy
    assert np.array_equal(calculator.results['stress'], stress)
    assert np.allclose(calculator.results['forces'], [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])


@pytest.mark.parametrize(
    'calculator',
    [(4, True)],
    indirect=['calculator'],
)
def test_fail_to_get_stresses_from_file_without_virial(calculator, tmpdir):
    """Tests failure when the last frame of movie.xyz holds an energy and no virial."""
    with open(tmpdir.join('movie.xyz'), 'w') as f:
        f.write(_movie_frame(' energy=-8.5'))
    with pytest.raises(ValueError, match='Failed to extract energy and/or stresses'):
        calculator.get_potential_energy_and_stresses_from_file()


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


def _write_fake_gpumd(path, stderr_text, stdout_text=''):
    """Write an executable stand-in for GPUMD that fails with :attr:`stderr_text`.

    Using a script rather than the real binary keeps these checks runnable without a GPU.

    Parameters
    ----------
    path
        Where to write the script.
    stderr_text
        What the script should write to standard error before exiting with code 1.
    stdout_text
        What the script should write to standard output before exiting with code 1.

    Returns
    -------
        The path as a string, ready to be passed as the :attr:`command` of a calculator.
    """
    path.write_text(f'#!/bin/sh\nprintf %s "{stdout_text}"\n'
                    f'printf %s "{stderr_text}" >&2\nexit 1\n')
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


def test_failure_removes_the_temporary_directory(PbTe, tmp_path, system_temporary_directory):
    command = _write_fake_gpumd(tmp_path / 'fake_gpumd', 'Input Error')
    PbTe.calc = GPUNEP(nep4_fname, command=command)
    with pytest.raises(CalculationFailed, match='GPUMD reported:\nInput Error'):
        PbTe.get_potential_energy()
    assert PbTe.calc.directory is None
    assert os.listdir(system_temporary_directory) == []


@pytest.mark.skipif(os.geteuid() == 0, reason='root removes a read-only directory')
def test_failure_to_remove_the_temporary_directory_keeps_the_original_error(
    PbTe, tmp_path, system_temporary_directory
):
    """A temporary directory that cannot be removed, here because of a read-only subdirectory,
    leaves the CalculationFailed of GPUMD to propagate."""
    path = tmp_path / 'fake_gpumd'
    path.write_text('#!/bin/sh\nmkdir locked\ntouch locked/file\nchmod 500 locked\n'
                    'printf %s "Input Error" >&2\nexit 1\n')
    path.chmod(0o755)
    PbTe.calc = GPUNEP(nep4_fname, command=str(path))
    with pytest.raises(CalculationFailed, match='GPUMD reported:\nInput Error'):
        PbTe.get_potential_energy()
    assert PbTe.calc.directory is None
    for directory in system_temporary_directory.iterdir():
        (directory / 'locked').chmod(0o700)


def test_failure_without_error_output_still_raises(PbTe, tmp_path):
    """A failure that says nothing on standard error should still surface as CalculationFailed."""
    command = _write_fake_gpumd(tmp_path / 'silent_gpumd', '')
    PbTe.calc = GPUNEP(nep4_fname, command=command)
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    assert 'GPUMD reported:' not in str(e.value)


@pytest.mark.parametrize('directory', ['run', None])
def test_failure_reports_standard_output_when_standard_error_is_empty(
    PbTe, tmp_path, directory, system_temporary_directory
):
    """GPUMD reports an unusable dftd3 line on standard output, which is then reported."""
    command = _write_fake_gpumd(tmp_path / 'fake_gpumd', '',
                                stdout_text='Input Error:\n    Unsupported functional.')
    if directory is not None:
        directory = str(tmp_path / directory)
    PbTe.calc = GPUNEP(nep4_fname, command=command, directory=directory)
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    assert 'GPUMD reported:\nInput Error:\n    Unsupported functional.' in str(e.value)


def test_failure_reports_only_the_last_lines_of_standard_output(PbTe, tmp_path):
    """Only the tail of standard output is reported, since the banner of GPUMD precedes it."""
    stdout_text = '\n'.join(f'line {index}' for index in range(30))
    command = _write_fake_gpumd(tmp_path / 'fake_gpumd', '', stdout_text=stdout_text)
    PbTe.calc = GPUNEP(nep4_fname, command=command, directory=str(tmp_path / 'run'))
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    message = str(e.value).split('GPUMD reported:\n')[1]
    assert message.splitlines() == [f'line {index}' for index in range(10, 30)]


def test_failure_reports_standard_error_ahead_of_standard_output(PbTe, tmp_path):
    """Standard error is reported alone when it is not empty."""
    command = _write_fake_gpumd(tmp_path / 'fake_gpumd', 'CUDA Error: no device.',
                                stdout_text='GPUMD banner')
    PbTe.calc = GPUNEP(nep4_fname, command=command, directory=str(tmp_path / 'run'))
    with pytest.raises(CalculationFailed) as e:
        PbTe.get_potential_energy()
    assert 'CUDA Error: no device.' in str(e.value)
    assert 'GPUMD banner' not in str(e.value)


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


@pytest.mark.gpumd
def test_energy_and_stress_are_read_from_movie_xyz(tmp_path):
    """The energy and the stress come from the comment line of movie.xyz at full precision,
    and the stress has the sign and the component order of the stress of CPUNEP."""
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.5, cubic=True).repeat(2)
    cell = structure.cell.array.copy()
    cell[0, 1] += 0.4
    cell[0, 2] += 0.2
    cell[1, 2] -= 0.3
    structure.set_cell(cell, scale_atoms=True)
    structure.rattle(0.05, seed=42)
    structure.calc = GPUNEP(nep4_fname, directory=str(tmp_path))
    energy = structure.get_potential_energy()
    stress = structure.get_stress()

    frame = read(tmp_path / 'movie.xyz', index=-1)
    assert energy == frame.calc.results['energy']
    virial = frame.info['virial']
    assert np.array_equal(stress, -full_3x3_to_voigt_6_stress(virial) / frame.get_volume())

    reference = structure.copy()
    reference.calc = CPUNEP(nep4_fname)
    reference_stress = reference.get_stress()
    assert np.all(np.abs(reference_stress) > 1e-4)
    assert np.allclose(stress, reference_stress, atol=1e-6, rtol=0)
    assert not (tmp_path / 'thermo.out').exists()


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
    [(4, False)],
    indirect=['calculator'],
)
def test_write_input_keeps_its_temporary_directory_until_the_next_calculation(
    PbTe, calculator, system_temporary_directory
):
    """A direct call of write_input writes to a new temporary directory and keeps it, and the
    next calculation removes it and runs in a directory of its own."""
    calculator.write_input(PbTe)
    first_directory = calculator.directory
    assert os.path.dirname(first_directory) == str(system_temporary_directory)
    assert os.path.exists(_read_potential_path(first_directory))
    with calculator._run_directory():
        assert calculator.directory != first_directory
        assert not os.path.exists(first_directory)
    assert calculator.directory is None
    assert os.listdir(system_temporary_directory) == []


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
def test_set_directory(PbTe, calculator, tmpdir):
    """Tests set_directory function"""
    assert calculator._use_temporary_directory
    calculator.set_directory(tmpdir)
    assert calculator.directory == tmpdir
    assert not calculator._use_temporary_directory
    calculator.write_input(PbTe)
    assert os.path.exists(_read_potential_path(str(tmpdir)))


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


@pytest.fixture
def dftd3() -> dict:
    """DFT-D3 settings compatible with the PbTe test model."""
    return dict(functional='pbe', potential_cutoff=12, coordination_number_cutoff=6)


def _dftd3_lines(directory: str) -> list[list[str]]:
    """Return the fields of every dftd3 line in the run.in file in directory."""
    with open(os.path.join(directory, 'run.in'), 'r') as f:
        return [line.split() for line in f if line.split()[:1] == ['dftd3']]


def test_init_with_dftd3(dftd3, tmpdir):
    """The settings are stored among the parameters with the functional in lower case."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dict(dftd3, functional='PBE'))
    assert calculator.parameters['dftd3'] == dftd3


def test_init_without_dftd3(tmpdir):
    """The settings are None when no correction is requested."""
    assert GPUNEP(nep4_fname, directory=tmpdir).parameters['dftd3'] is None


def test_init_with_invalid_dftd3_creates_no_directory(monkeypatch):
    """Invalid settings are rejected before a temporary directory is created."""
    def mkdtemp():
        raise AssertionError('A temporary directory was created.')
    monkeypatch.setattr(tempfile, 'mkdtemp', mkdtemp)
    with pytest.raises(ValueError):
        GPUNEP(nep4_fname, dftd3='pbe')


@pytest.mark.parametrize(
    'settings, expected_message',
    [
        ('pbe', 'dftd3 must be a dict, not str.'),
        (dict(functional='pbe\x00junk', potential_cutoff=12, coordination_number_cutoff=6),
         'The functional must be a name of printable ASCII characters without whitespace, '
         "not 'pbe\\x00junk'."),
        (dict(functional='pbe', potential_cutoff=0.1, coordination_number_cutoff=0.1),
         'potential_cutoff must be at least 1.0 Angstrom, not 0.1.'),
    ],
)
def test_init_with_invalid_dftd3(settings, expected_message, tmpdir):
    """Invalid settings are rejected when the calculator is created."""
    with pytest.raises(ValueError) as e:
        GPUNEP(nep4_fname, directory=tmpdir, dftd3=settings)
    assert expected_message in str(e.value)


def test_write_input_includes_dftd3(dftd3, single_point_parameters, PbTe, tmpdir):
    """A single-point calculation carries the correction."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    calculator.write_input(PbTe)
    assert _dftd3_lines(calculator.directory) == [['dftd3', 'pbe', '12.0', '6.0']]
    assert runfile_matches_parameters(
        os.path.join(calculator.directory, 'run.in'),
        single_point_parameters + [('dftd3', ('pbe', 12, 6))],
        _FORMAT_1_MODEL_FILE,
    )


def test_write_runfile_includes_dftd3(dftd3, custom_parameters, tmpdir):
    """The correction is written once, whatever the other parameters are."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    calculator._write_runfile(custom_parameters)
    assert _dftd3_lines(calculator.directory) == [['dftd3', 'pbe', '12.0', '6.0']]
    assert runfile_matches_parameters(
        os.path.join(calculator.directory, 'run.in'),
        custom_parameters + [('dftd3', ('pbe', 12, 6))],
        _FORMAT_1_MODEL_FILE,
    )


def test_write_runfile_without_dftd3(custom_parameters, tmpdir):
    """No dftd3 line is written when no correction is requested."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir)
    calculator._write_runfile(custom_parameters)
    assert _dftd3_lines(calculator.directory) == []


def test_run_custom_md_includes_dftd3(dftd3, custom_parameters, PbTe, tmpdir):
    """A custom MD run carries the correction."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    calculator.set_atoms(PbTe)
    calculator.run_custom_md(custom_parameters, only_prepare=True)
    assert _dftd3_lines(calculator.directory) == [['dftd3', 'pbe', '12.0', '6.0']]


def test_dftd3_cutoff_is_written_as_a_decimal_number(dftd3, custom_parameters, tmpdir):
    """A cutoff given as another real number reaches GPUMD as the value it stands for.

    A Fraction writes as 25/2, which GPUMD reads as 25.
    """
    calculator = GPUNEP(nep4_fname, directory=tmpdir,
                        dftd3=dict(functional='pbe',
                                   potential_cutoff=Fraction(25, 2),
                                   coordination_number_cutoff=6))
    calculator._write_runfile(custom_parameters)
    assert _dftd3_lines(calculator.directory) == [['dftd3', 'pbe', '12.5', '6.0']]


def test_dftd3_is_recorded_among_the_parameters(dftd3, tmpdir):
    """An energy written from the calculator carries a record of the correction."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    assert calculator.todict()['dftd3'] == dftd3
    assert 'dftd3' not in GPUNEP(nep4_fname, directory=tmpdir).todict()


@pytest.mark.parametrize('with_initial_correction', [False, True])
def test_set_dftd3(dftd3, custom_parameters, PbTe, tmpdir, with_initial_correction):
    """Settings set on a calculator reach run.in, and the attached structure is kept."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir,
                        dftd3=dftd3 if with_initial_correction else None)
    calculator.set_atoms(PbTe)
    calculator.results = {'energy': 0.0}

    changed_parameters = calculator.set(dftd3=dict(functional='SCAN', potential_cutoff=10,
                                                   coordination_number_cutoff=5))
    assert changed_parameters == {'dftd3': dict(functional='scan', potential_cutoff=10.0,
                                                coordination_number_cutoff=5.0)}
    assert calculator.results == {}
    calculator.run_custom_md(custom_parameters, only_prepare=True)
    assert _dftd3_lines(calculator.directory) == [['dftd3', 'scan', '10.0', '5.0']]


def test_set_dftd3_to_none(dftd3, custom_parameters, tmpdir):
    """Setting the settings to None removes the correction."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    assert calculator.set(dftd3=None) == {'dftd3': None}
    calculator._write_runfile(custom_parameters)
    assert _dftd3_lines(calculator.directory) == []


def test_set_dftd3_in_use_keeps_the_results(dftd3, tmpdir):
    """Settings that normalize to those in use are no change, so the results are kept."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    calculator.results = {'energy': 0.0}
    assert calculator.set(**calculator.todict()) == {}
    assert calculator.set(dftd3=dict(functional='PBE', potential_cutoff=12.0,
                                     coordination_number_cutoff=Fraction(6))) == {}
    assert calculator.results == {'energy': 0.0}


def test_set_invalid_dftd3(dftd3, tmpdir):
    """Invalid settings are rejected by set as at creation, and the settings in use are kept."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    with pytest.raises(ValueError) as e:
        calculator.set(dftd3=dict(dftd3, coordination_number_cutoff=0.5))
    assert 'coordination_number_cutoff must be at least 1.0 Angstrom, not 0.5.' in str(e.value)
    assert calculator.parameters['dftd3'] == dftd3


def test_set_dftd3_from_a_parameters_file(dftd3, tmpdir, tmp_path):
    """Settings read from a parameters file are checked and normalized as when passed to set."""
    filename = tmp_path / 'parameters.ase'
    calculator = GPUNEP(nep4_fname, directory=tmpdir)
    Parameters(dftd3=dict(dftd3, coordination_number_cutoff=0.5)).write(filename)
    with pytest.raises(ValueError) as e:
        calculator.set(parameters=filename)
    assert 'coordination_number_cutoff must be at least 1.0 Angstrom' in str(e.value)
    assert calculator.parameters['dftd3'] is None

    Parameters(dftd3=dict(dftd3, functional='PBE')).write(filename)
    assert calculator.set(parameters=filename) == {
        'dftd3': dict(functional='pbe', potential_cutoff=12.0, coordination_number_cutoff=6.0)}


def test_dftd3_functional_is_written_in_lower_case(custom_parameters, tmpdir):
    """The functional is written in lower case, the form in which GPUMD compares it."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir,
                        dftd3=dict(functional='PBE', potential_cutoff=12,
                                   coordination_number_cutoff=6))
    calculator._write_runfile(custom_parameters)
    assert _dftd3_lines(calculator.directory) == [['dftd3', 'pbe', '12.0', '6.0']]


def test_run_custom_md_rejects_duplicate_dftd3(dftd3, custom_parameters, PbTe, tmpdir):
    """A dftd3 keyword in the parameters is rejected, since GPUMD accepts only one."""
    calculator = GPUNEP(nep4_fname, directory=tmpdir, dftd3=dftd3)
    calculator.set_atoms(PbTe)
    parameters = [('dftd3', ('scan', 10, 5))] + custom_parameters
    with pytest.raises(ValueError) as e:
        calculator.run_custom_md(parameters, only_prepare=True)
    assert 'must not contain a dftd3 keyword' in str(e.value)


@pytest.mark.gpumd
@pytest.mark.parametrize(
    'potential_cutoff, coordination_number_cutoff, expected_energy',
    [
        (5.3, 4.2, -7.9064842463),
        (7.75, 1.8, -9.5819240808),
    ],
)
def test_get_potential_energy_with_dftd3(
    PbTe, potential_cutoff, coordination_number_cutoff, expected_energy
):
    """The dispersion correction lowers the energy and depends on both cutoffs.

    The energies are recorded from GPUMD, so they pin the values that reach the run.in
    file rather than the dispersion energy itself. The two cases differ in both cutoffs,
    so the test fails if either fails to reach the file or if the two are written in the
    wrong order.

    Every cutoff here falls between neighbor shells of the structure. The dispersion sum is
    truncated at the potential cutoff without a switching function, so a cutoff on a shell
    pins a value at a discontinuity, which the single precision of GPUMD then decides. The
    shell of 60 pairs at exactly 12 A moves the energy by 3.1 meV, against a tolerance of
    1e-5 eV.
    """
    dftd3 = dict(functional='pbe',
                 potential_cutoff=potential_cutoff,
                 coordination_number_cutoff=coordination_number_cutoff)
    PbTe.calc = GPUNEP(nep4_fname, dftd3=dftd3)
    energy = PbTe.get_potential_energy()
    assert abs(energy - expected_energy) < 1e-5
    # The two-body C6 and C8 terms are attractive, so the correction is negative.
    assert energy < -5.5740926266


def test_read_error_output_returns_none_when_file_is_absent(tmp_path):
    """_read_error_output() returns None rather than raising when no output file exists yet,
    e.g. before any run has happened."""
    calculator = GPUNEP(nep4_fname, directory=str(tmp_path))
    assert calculator._read_error_output() is None
