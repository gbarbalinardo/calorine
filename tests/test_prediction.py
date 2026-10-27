import os
import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read

from calorine.calculators import CPUNEP
from calorine.env import calorine_getenv
from calorine.nep import read_model
from calorine.nep.nep import get_dipole, get_polarizability
from calorine.tools import batch_predict_properties

# Absolute-difference tolerances for comparing batch_predict_properties
# (fp32, GPU) against CPUNEP (fp64, CPU) -- the only source of disagreement.
# Values are ~2-6x the empirically observed max |diff| across several
# structures/seeds (see MR description); rtol=0 is used throughout so the
# bound doesn't grow with the magnitude of the compared quantity.
ATOL_ENERGY = 2e-4
ATOL_FORCES = 1e-4
ATOL_STRESS = 1e-6
ATOL_BEC = 5e-5
ATOL_DIPOLE = 2e-4
ATOL_POLARIZABILITY = 1e-5
ATOL_CHARGES_CM1 = 3e-3
ATOL_CHARGES_CM2 = 3e-2


@pytest.fixture
def nep4_PbTe():
    return 'tests/nep_models/nep4_v3.9.5_PbTe.txt'


@pytest.fixture
def nep_cm1():
    return 'tests/nep_models/nep_cm1.txt'


@pytest.fixture
def nep_cm2():
    return 'tests/nep_models/nep_cm2.txt'


@pytest.fixture
def nep4_dipole():
    return 'tests/nep_models/nep4_dipole_water.txt'


@pytest.fixture
def nep4_pol():
    return 'tests/nep_models/nep4_polarizability_water.txt'


@pytest.fixture
def PbTe_structures():
    a1 = bulk('PbTe', 'rocksalt', a=6.5) * (2, 2, 2)
    a1.rattle(0.2, seed=1)
    a2 = bulk('PbTe', 'rocksalt', a=6.6) * (2, 2, 2)
    a2.rattle(0.05, seed=2)
    return [a1, a2]


@pytest.fixture
def qnep_structure():
    return read('tests/example_files/qnep/test.xyz', index=0)


@pytest.mark.gpumd
@pytest.mark.parametrize('pass_model_object', [True, False])
def test_model_with_four_body_flag_1_matches_cpunep(
        tmp_path, PbTe_structures, pass_model_object):
    """A model whose nep.txt writes the four-body term as 1 predicts through the NEP
    executable the energies that CPUNEP gives, passed as a model or as a file name."""
    filename = tmp_path / 'nep.txt'
    text = Path('tests/nep_models/nep4_PbTe.txt').read_text()
    filename.write_text(text.replace('l_max 4 2 0', 'l_max 4 1 0', 1))
    model = read_model(str(filename)) if pass_model_object else str(filename)
    results = batch_predict_properties(PbTe_structures, model)
    for structure, result in zip(PbTe_structures, results):
        reference = structure.copy()
        reference.calc = CPUNEP(str(filename))
        assert np.allclose(
            result.get_potential_energy(), reference.get_potential_energy(),
            rtol=0, atol=ATOL_ENERGY,
        )


@pytest.mark.gpumd
def test_potential_model_matches_cpunep(nep4_PbTe, PbTe_structures):
    """Energy, forces and stress from a potential model should agree with
    per-structure CPUNEP evaluation."""
    results = batch_predict_properties(PbTe_structures, nep4_PbTe)
    for structure, result in zip(PbTe_structures, results):
        reference = structure.copy()
        reference.calc = CPUNEP(nep4_PbTe)
        assert np.allclose(
            result.get_potential_energy(), reference.get_potential_energy(),
            rtol=0, atol=ATOL_ENERGY,
        )
        assert np.allclose(
            result.get_forces(), reference.get_forces(), rtol=0, atol=ATOL_FORCES
        )
        assert np.allclose(
            result.get_stress(), reference.get_stress(), rtol=0, atol=ATOL_STRESS
        )


@pytest.mark.gpumd
def test_flexible_zbl_model_matches_cpunep(tmp_path):
    """The NEP executable reads the table of a flexible ZBL model from the zbl.in written
    beside nep.in, and predicts what CPUNEP gives."""
    filename = 'tests/nep_models/nep4_zbl_flexible_CH.txt'
    # the C-C, C-H and H-H distances all lie within the ZBL range of their pair
    structure = Atoms('CCHH', positions=[[0, 0, 0], [1.1, 0, 0], [0, 0.9, 0], [0.5, 0.9, 0.6]],
                      cell=[10, 10, 10], pbc=True)
    results = batch_predict_properties([structure], filename, directory=str(tmp_path))
    assert (tmp_path / 'zbl.in').exists()
    reference = structure.copy()
    reference.calc = CPUNEP(filename)
    assert np.allclose(results[0].get_potential_energy(), reference.get_potential_energy(),
                       rtol=0, atol=ATOL_ENERGY)
    assert np.allclose(results[0].get_forces(), reference.get_forces(), rtol=0, atol=ATOL_FORCES)


@pytest.mark.gpumd
def test_qnep_charge_mode1_matches_cpunep(nep_cm1, qnep_structure):
    """Charges and Born effective charges from a charge_mode=1 qNEP model should
    agree with per-structure CPUNEP evaluation. This also exercises the dummy
    BEC array workaround (see io.read_structures's BEC NaN handling) and the
    now-fixed Model.charge_mode attribute."""
    result = batch_predict_properties([qnep_structure], nep_cm1)[0]
    reference = qnep_structure.copy()
    reference.calc = CPUNEP(nep_cm1)
    reference.get_forces()
    assert np.allclose(
        result.get_potential_energy(), reference.get_potential_energy(),
        rtol=0, atol=ATOL_ENERGY,
    )
    assert np.allclose(
        result.calc.results['charges'], reference.calc.results['charges'],
        rtol=0, atol=ATOL_CHARGES_CM1,
    )
    assert np.allclose(
        result.calc.results['born_effective_charges'],
        reference.calc.results['born_effective_charges'],
        rtol=0, atol=ATOL_BEC,
    )


@pytest.mark.gpumd
def test_qnep_charge_mode2_matches_cpunep(nep_cm2, qnep_structure):
    """Same as above, but for a charge_mode=2 qNEP model, verifying that
    Model.charge_mode correctly distinguishes between the two variants."""
    result = batch_predict_properties([qnep_structure], nep_cm2)[0]
    reference = qnep_structure.copy()
    reference.calc = CPUNEP(nep_cm2)
    reference.get_forces()
    assert np.allclose(
        result.get_potential_energy(), reference.get_potential_energy(),
        rtol=0, atol=ATOL_ENERGY,
    )
    # charges show a larger CPU/GPU discrepancy for charge_mode=2 specifically
    assert np.allclose(
        result.calc.results['charges'], reference.calc.results['charges'],
        rtol=0, atol=ATOL_CHARGES_CM2,
    )
    assert np.allclose(
        result.calc.results['born_effective_charges'],
        reference.calc.results['born_effective_charges'],
        rtol=0, atol=ATOL_BEC,
    )


@pytest.mark.gpumd
def test_dipole_model_matches_cpunep(nep4_dipole):
    structure = read('tests/example_files/dipole/test.xyz')
    result = batch_predict_properties([structure], nep4_dipole)[0]
    reference = get_dipole(structure, model_filename=nep4_dipole)
    assert np.allclose(
        result.calc.results['dipole'], reference, rtol=0, atol=ATOL_DIPOLE
    )


@pytest.mark.gpumd
def test_polarizability_model_matches_cpunep(nep4_pol):
    structure = read('tests/example_files/polarizability/H2O.xyz')
    structure.rattle(0.1, seed=3)
    result = batch_predict_properties([structure], nep4_pol)[0]
    reference = get_polarizability(structure, model_filename=nep4_pol)
    assert np.allclose(
        result.calc.results['polarizability'], reference, rtol=0, atol=ATOL_POLARIZABILITY
    )


@pytest.mark.gpumd
def test_model_object_matches_path(nep_cm1, qnep_structure):
    """Passing a Model object should give identical results to passing a path,
    exercising the Model.write() round-trip for the charge_mode fix."""
    model_obj = read_model(nep_cm1)
    result_path = batch_predict_properties([qnep_structure], nep_cm1)[0]
    result_obj = batch_predict_properties([qnep_structure], model_obj)[0]
    assert np.allclose(
        result_path.get_potential_energy(), result_obj.get_potential_energy()
    )
    assert np.allclose(
        result_path.calc.results['charges'], result_obj.calc.results['charges']
    )


def test_empty_list_returns_empty_list(nep4_PbTe):
    assert batch_predict_properties([], nep4_PbTe) == []


def test_nonexistent_model_raises(PbTe_structures):
    with pytest.raises(FileNotFoundError):
        batch_predict_properties(PbTe_structures, 'no-such-model.txt')


@pytest.mark.gpumd
def test_cell_less_structure_uses_default_cell(nep4_PbTe):
    structure = Atoms('PbTe', positions=[(0, 0, 0), (0, 0, 3.2)])
    with pytest.warns(UserWarning, match='default unit cell'):
        result = batch_predict_properties([structure], nep4_PbTe)[0]
    assert np.isfinite(result.get_potential_energy())
    assert result.get_forces().shape == (2, 3)


@pytest.mark.gpumd
def test_mixed_batch_of_different_sizes_and_species(nep4_PbTe, PbTe_structures):
    """A single call should handle structures of different sizes/species without
    mixing up results between them."""
    single_pair = bulk('PbTe', 'rocksalt', a=6.5)
    structures = [single_pair] + PbTe_structures
    results = batch_predict_properties(structures, nep4_PbTe)
    assert len(results) == len(structures)
    for structure, result in zip(structures, results):
        reference = structure.copy()
        reference.calc = CPUNEP(nep4_PbTe)
        assert len(result) == len(structure)
        assert np.allclose(
            result.get_potential_energy(), reference.get_potential_energy(),
            rtol=0, atol=ATOL_ENERGY,
        )


@pytest.mark.gpumd
def test_directory_argument_keeps_files_for_inspection(
    tmp_path, nep4_PbTe, PbTe_structures
):
    """When `directory` is given, the nep input/output files should remain in
    place afterward (unlike the default temporary-directory behavior), and
    results should be unaffected."""
    directory = str(tmp_path / 'nep_run')
    results = batch_predict_properties(PbTe_structures, nep4_PbTe, directory=directory)
    for structure, result in zip(PbTe_structures, results):
        reference = structure.copy()
        reference.calc = CPUNEP(nep4_PbTe)
        assert np.allclose(
            result.get_potential_energy(), reference.get_potential_energy(),
            rtol=0, atol=ATOL_ENERGY,
        )
    for fname in ['nep.txt', 'nep.in', 'train.xyz', 'energy_train.out', 'force_train.out']:
        assert (tmp_path / 'nep_run' / fname).exists()


@pytest.mark.gpumd
def test_directory_argument_warns_if_earlier_run_present(tmp_path, nep4_PbTe, PbTe_structures):
    """Reusing the same directory across calls should warn, mirroring
    GPUNEP's behavior."""
    directory = str(tmp_path)
    batch_predict_properties(PbTe_structures, nep4_PbTe, directory=directory)
    with pytest.warns(UserWarning, match='contains files from an earlier run'):
        batch_predict_properties(PbTe_structures, nep4_PbTe, directory=directory)


@pytest.mark.gpumd
def test_directory_argument_does_not_warn_for_unrelated_files(
    tmp_path, nep4_PbTe, PbTe_structures
):
    """A directory holding only files unrelated to an earlier run should not warn."""
    (tmp_path / 'notes.txt').write_text('unrelated\n')
    (tmp_path / 'structures.nc').write_bytes(b'unrelated')
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        batch_predict_properties(PbTe_structures, nep4_PbTe, directory=str(tmp_path))


def test_model_file_in_the_run_directory_is_refused(tmp_path, PbTe_structures):
    """A model file that is the nep.txt of the run directory is refused and left as is."""
    filename = tmp_path / 'nep.txt'
    filename.write_text(Path('tests/nep_models/nep4_PbTe.txt').read_text())
    original = filename.read_text()
    with pytest.raises(ValueError, match='run directory'):
        batch_predict_properties(PbTe_structures, str(filename), directory=str(tmp_path))
    assert filename.read_text() == original


@pytest.mark.parametrize('link', [os.symlink, os.link])
@pytest.mark.parametrize('filename', ['nep.in', 'nep.txt', 'train.xyz', 'zbl.in'])
def test_input_file_linked_from_the_run_directory_is_left_unchanged(tmp_path, filename, link):
    """A run replaces a link among its input files instead of writing through it."""
    target = tmp_path / 'unrelated.txt'
    target.write_text('unrelated\n')
    directory = tmp_path / 'run'
    directory.mkdir()
    link(target, directory / filename)
    # A flexible ZBL model, so that zbl.in is written as well.
    model = read_model('tests/nep_models/nep4_zbl_flexible_CH.txt')
    structure = Atoms('CH', positions=[[0, 0, 0], [1.1, 0, 0]], cell=[10, 10, 10], pbc=True)
    # The command fails only after the input files are written.
    with pytest.warns(UserWarning, match='earlier run'), pytest.raises(RuntimeError):
        batch_predict_properties([structure], model, command='nonexistent_nep_command_xyz',
                                 directory=str(directory))
    assert target.read_text() == 'unrelated\n'


def test_command_from_environment_variable(monkeypatch, nep4_PbTe, PbTe_structures):
    monkeypatch.setenv('CALORINE_NEP_COMMAND', 'nonexistent_nep_command_xyz')
    with pytest.raises(RuntimeError, match='nonexistent_nep_command_xyz'):
        batch_predict_properties(PbTe_structures, nep4_PbTe)


def test_command_argument_overrides_environment_variable(
    monkeypatch, nep4_PbTe, PbTe_structures
):
    monkeypatch.setenv('CALORINE_NEP_COMMAND', 'some_other_command')
    with pytest.raises(RuntimeError, match='explicit_command_xyz'):
        batch_predict_properties(
            PbTe_structures, nep4_PbTe, command='explicit_command_xyz'
        )


def test_nonzero_return_code_raises(tmp_path, nep4_PbTe, PbTe_structures):
    """A failing run of the NEP executable raises an error that carries what it printed on
    standard output and on standard error, including bytes that are not valid UTF-8."""
    command = tmp_path / 'nep'
    command.write_text(
        '#!/bin/sh\n'
        'echo "    n_max_radial: nep.in gives 4 (input), nep.txt gives 9."\n'
        "printf 'nep failed: boom \\377\\n' >&2\n"
        'exit 1\n')
    command.chmod(0o755)
    with pytest.raises(RuntimeError) as error:
        batch_predict_properties(PbTe_structures, nep4_PbTe, command=str(command))
    assert 'n_max_radial: nep.in gives 4 (input), nep.txt gives 9.' in str(error.value)
    assert 'nep failed: boom' in str(error.value)


def test_nep_command_default(monkeypatch):
    monkeypatch.delenv('CALORINE_NEP_COMMAND', raising=False)
    assert calorine_getenv('NEP_COMMAND') == 'nep'


def test_unknown_model_type_raises(monkeypatch, nep4_PbTe, PbTe_structures):
    """An unrecognized model_type is rejected before any file writing or subprocess call.

    A real nep.txt file can never produce this: Model.training_parameters itself already
    validates model_type against the values it knows about. This is reproduced by
    monkeypatching training_parameters to report a value calorine does not (yet) dispatch
    on, the way this defensive check is meant to guard against. The value is 4, which is
    what a fifth entry in _MODEL_TYPE_TO_INT would carry, so the guard has to reject a
    model type the mapping accepts.
    """
    model_obj = read_model(nep4_PbTe)
    original_training_parameters = model_obj.training_parameters
    monkeypatch.setattr(
        type(model_obj), 'training_parameters',
        property(lambda self: {**original_training_parameters, 'model_type': 4}),
    )
    with pytest.raises(ValueError, match='does not support model_type 4'):
        batch_predict_properties(PbTe_structures, model_obj)


TEMPERATURE_FILES = [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
]


def _aucu_structures_at_temperatures(temperatures):
    structures = []
    for k, temperature in enumerate(temperatures):
        structure = bulk('Cu', 'fcc', a=3.6 + 0.04 * k, cubic=True).repeat((2, 1, 1))
        structure.symbols[[k, k + 3]] = 'Au'
        structure.rattle(0.08, seed=k)
        if temperature is not None:
            structure.info['temperature'] = temperature
        structures.append(structure)
    return structures


@pytest.mark.gpumd
@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_temperature_model_matches_cpunep(nep_file):
    """A temperature model evaluates each structure at its own temperature."""
    structures = _aucu_structures_at_temperatures([50, 300, 1200])
    results = batch_predict_properties(structures, nep_file)
    for structure, result in zip(structures, results):
        reference = structure.copy()
        reference.calc = CPUNEP(nep_file)
        assert np.allclose(
            result.get_potential_energy(), reference.get_potential_energy(),
            rtol=0, atol=ATOL_ENERGY,
        )
        assert result.get_potential_energy(force_consistent=True) == \
            result.get_potential_energy()
        assert np.allclose(
            result.get_forces(), reference.get_forces(), rtol=0, atol=ATOL_FORCES
        )
        assert np.allclose(
            result.get_stress(), reference.get_stress(), rtol=0, atol=ATOL_STRESS
        )


def test_temperature_model_refuses_structure_without_temperature():
    """A structure without a temperature is refused before nep runs."""
    structures = _aucu_structures_at_temperatures([300, None])
    with pytest.raises(ValueError, match='which structure 1 lacks'):
        batch_predict_properties(structures, TEMPERATURE_FILES[0], command='false')
