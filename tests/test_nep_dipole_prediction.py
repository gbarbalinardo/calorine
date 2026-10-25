from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read

from calorine.nep.model import read_model
from calorine.nep.nep import _predict_dipole_batch, get_dipole


@pytest.fixture
def nep4_dipole():
    return 'tests/nep_models/nep4_dipole_water.txt'


@pytest.mark.gpumd
def test_dipole_consistent_CPU_GPU(nep4_dipole):
    """
    Make sure that the NEP_CPU implementation yields the same results as
    predicting with the NEP executable
    """
    structure = read('tests/example_files/dipole/test.xyz')

    dipole = get_dipole(structure, model_filename=nep4_dipole)
    nep_dipole = _predict_dipole_batch(
        structures=[structure],
        model_filename=nep4_dipole,
    )
    delta = dipole - nep_dipole
    assert nep_dipole.shape == (1, 3)
    assert np.allclose(
        [-7.44566751e-06,  4.20174688e-07,  3.78457163e-05], delta, atol=1e-12, rtol=1e-5
    )


def _rattled_PbTe():
    structure = bulk('PbTe', 'rocksalt', a=6.46).repeat(2)
    structure.rattle(0.05, seed=1)
    return structure


def _PbTe_without_four_body_term(directory):
    model = read_model('tests/nep_models/nep4_PbTe.txt',
                       restart_file='tests/nep_models/nep4_PbTe.restart')
    filename = str(directory / 'potential.txt')
    model.prune(l_max_4b=0).write(filename)
    return filename


def _PbTe_with_four_body_flag_1(directory):
    text = Path('tests/nep_models/nep4_PbTe.txt').read_text()
    filename = directory / 'potential.txt'
    filename.write_text(text.replace('l_max 4 2 0', 'l_max 4 1 0', 1))
    return str(filename)


@pytest.mark.gpumd
@pytest.mark.parametrize('get_model_filename, get_structure', [
    # angular basis size 7, radial basis size 9
    (lambda _: 'tests/nep_models/nep4_water.txt',
     lambda: read('tests/example_files/dipole/test.xyz')),
    # cutoffs per species
    (lambda _: 'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt', _rattled_PbTe),
    # l_max 4 0 0
    (_PbTe_without_four_body_term, _rattled_PbTe),
    # l_max 4 1 0
    (_PbTe_with_four_body_flag_1, _rattled_PbTe),
])
def test_dipole_prediction_through_nep_agrees_with_nep_cpu(
        tmp_path, get_model_filename, get_structure):
    """A potential model retagged as a dipole model predicts through the NEP executable the
    dipole that NEP_CPU gives."""
    lines = Path(get_model_filename(tmp_path)).read_text().split('\n')
    if lines[0].startswith('nep '):
        # Format 1 names the model in a field of its own, and a dipole model has no energy
        # references.
        lines = ['model nep_dipole' if line == 'model nep' else line for line in lines
                 if not line.startswith('energy_reference')]
    else:
        lines[0] = lines[0].replace('nep4 ', 'nep4_dipole ', 1)
    model = tmp_path / 'nep.txt'
    model.write_text('\n'.join(lines))
    structure = get_structure()

    dipole = get_dipole(structure, model_filename=str(model))
    nep_dipole = _predict_dipole_batch(structures=[structure], model_filename=str(model))
    # the NEP executable evaluates in single precision; measured 6.6e-5 for water, on
    # components of up to 24, 2.7e-5 for PbTe with cutoffs per species, on components of up
    # to 3.2, and 2.6e-5 for PbTe without four-body term, on components of up to 0.8
    assert np.allclose(nep_dipole[0], dipole, atol=1e-4)


def _write_command(directory, script):
    command = directory / 'nep'
    command.write_text('#!/bin/sh\n' + script)
    command.chmod(0o755)
    return str(command)


def test_dipole_prediction_through_nep_reports_the_error_of_nep(tmp_path, nep4_dipole):
    """A failing run of the NEP executable raises an error that carries what it printed on
    standard output and on standard error."""
    command = _write_command(tmp_path, (
        'echo "    n_max_radial: nep.in gives 4 (input), nep.txt gives 9."\n'
        'echo "Error text: nep.in is inconsistent with nep.txt." >&2\n'
        'exit 1\n'))
    structure = read('tests/example_files/dipole/test.xyz')
    with pytest.raises(RuntimeError) as error:
        _predict_dipole_batch(
            structures=[structure], model_filename=nep4_dipole, nep_command=command)
    assert 'n_max_radial: nep.in gives 4 (input), nep.txt gives 9.' in str(error.value)
    assert 'nep.in is inconsistent with nep.txt.' in str(error.value)


@pytest.mark.parametrize('script, reason', [
    ('exit 3\n', 'exit status 3'),
    ('kill -TERM $$\n', 'signal SIGTERM'),
    # a real-time signal without a name in `signal.Signals`
    ('kill -40 $$\n', 'signal 40'),
])
def test_dipole_prediction_through_nep_reports_how_nep_ended(
        tmp_path, nep4_dipole, script, reason):
    """The error of a failing run of the NEP executable states its exit status or the signal
    that ended it."""
    command = _write_command(tmp_path, script)
    structure = read('tests/example_files/dipole/test.xyz')
    with pytest.raises(RuntimeError, match=reason):
        _predict_dipole_batch(
            structures=[structure], model_filename=nep4_dipole, nep_command=command)


def test_dipole_prediction_through_nep_reports_a_missing_executable(nep4_dipole):
    """A NEP executable that cannot be started raises an error naming the command."""
    structure = read('tests/example_files/dipole/test.xyz')
    with pytest.raises(RuntimeError, match='nonexistent_nep_command_xyz'):
        _predict_dipole_batch(
            structures=[structure], model_filename=nep4_dipole,
            nep_command='nonexistent_nep_command_xyz')


def test_dipole_prediction_through_nep_accepts_output_that_is_not_utf8(tmp_path, nep4_dipole):
    """Output of the NEP executable that is not valid UTF-8 does not stop a successful run."""
    command = _write_command(tmp_path, (
        "printf '\\377\\n'\n"
        "echo '1 2 3 0 0 0' > dipole_train.out\n"))
    structure = read('tests/example_files/dipole/test.xyz')
    dipoles = _predict_dipole_batch(
        structures=[structure], model_filename=nep4_dipole, nep_command=command)
    # `nep` writes the dipole per atom
    assert np.allclose(dipoles, len(structure) * np.array([[1, 2, 3]]))
