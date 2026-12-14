"""Tests of the CPU implementation with models in format 1 of ``nep.txt``.

The files in ``tests/nep_models/format_1/`` are described in ``test_nep_model_format_1.py``.
"""
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import _nepy
from calorine.calculators import CPUNEP
from calorine.nep import get_dipole, get_polarizability, read_model

FORMAT_1_DIRECTORY = Path('tests/nep_models/format_1')
ENERGY_REFERENCE_MODEL = FORMAT_1_DIRECTORY / 'nep_PbTe_energy_reference.txt'
ENERGY_REFERENCE_CHARGE_MODEL = FORMAT_1_DIRECTORY / 'qnep_PbTe_energy_reference.txt'


def _cpu_models(model_types):
    """Returns the converted models of the given types that the CPU implementation evaluates."""
    names = []
    for path in sorted(FORMAT_1_DIRECTORY.glob('*.txt')):
        model = read_model(path)
        if (not path.stem.endswith('_energy_reference') and model.model_type in model_types
                and not (model.vdw and model.charge_mode)):
            names.append(path.name)
    return names


def _structure(types):
    """Returns a periodic structure of eight atoms of the given species on a distorted cubic
    lattice."""
    positions = 2.6 * np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    positions += np.random.default_rng(42).uniform(-0.2, 0.2, positions.shape)
    symbols = [types[n % len(types)] for n in range(len(positions))]
    return Atoms(symbols, positions=positions, cell=np.diag([5.2, 5.3, 5.4]), pbc=True)


def _results(nep_file, structure):
    structure = structure.copy()
    structure.calc = CPUNEP(str(nep_file))
    structure.get_potential_energy()
    return structure.calc.results


@pytest.mark.parametrize('nep_file', _cpu_models(('potential', 'potential_with_charges')))
def test_format_1_evaluates_as_the_legacy_file(nep_file):
    """A converted model gives the energies, forces, virials and charges of the legacy file."""
    structure = _structure(read_model(FORMAT_1_DIRECTORY / nep_file).types)
    legacy = _results(f'tests/nep_models/{nep_file}', structure)
    converted = _results(FORMAT_1_DIRECTORY / nep_file, structure)
    assert set(legacy) == set(converted)
    for key in legacy:
        np.testing.assert_array_equal(converted[key], legacy[key], err_msg=key)


@pytest.mark.parametrize('n_max, basis_size, neurons, n_angular', [
    # 150 descriptor components, 135 of them angular, at the largest angular n_max and basis_size
    (14, 16, 120, 135),
    # the largest hidden layer
    (4, 8, 300, 45),
])
def test_format_1_model_at_the_limits_evaluates_as_the_legacy_file(tmp_path, n_max, basis_size,
                                                                   neurons, n_angular):
    """A model at the limits of format 1 is written in format 1 and gives the results of the
    legacy file."""
    n_descriptor = n_max + 1 + n_angular
    n_parameters = ((n_descriptor + 2) * neurons * 2 + 1
                    + 2 ** 2 * 2 * (n_max + 1) * (basis_size + 1))
    values = np.random.default_rng(42).uniform(-0.1, 0.1, n_parameters)
    legacy = tmp_path / 'legacy.txt'
    legacy.write_text('\n'.join(
        ['nep4 2 Te Pb', 'cutoff 5 4 100 50', f'n_max {n_max} {n_max}',
         f'basis_size {basis_size} {basis_size}', 'l_max 8 2 0', f'ANN {neurons} 0']
        + [f'{value:.7e}' for value in values] + ['1.0'] * n_descriptor) + '\n')
    converted = tmp_path / 'nep.txt'
    read_model(legacy).write(converted)
    model = read_model(converted)
    assert (model.n_max_angular, model.n_basis_angular, model.n_neuron) == (
        n_max, basis_size, neurons)
    assert (model.n_descriptor_radial, model.n_descriptor_angular) == (n_max + 1, n_angular)
    structure = _structure(['Te', 'Pb'])
    legacy_results = _results(legacy, structure)
    converted_results = _results(converted, structure)
    assert np.any(legacy_results['forces'] != 0)
    for key in legacy_results:
        np.testing.assert_array_equal(converted_results[key], legacy_results[key], err_msg=key)


@pytest.mark.parametrize('nep_file', _cpu_models(('temperature',)))
def test_format_1_temperature_model_evaluates_as_the_legacy_file(nep_file):
    """A converted temperature model gives the free energy, forces and virials of the legacy
    file."""
    structure = _structure(read_model(FORMAT_1_DIRECTORY / nep_file).types)
    structure.info['temperature'] = 600
    legacy = _results(f'tests/nep_models/{nep_file}', structure)
    converted = _results(FORMAT_1_DIRECTORY / nep_file, structure)
    assert set(legacy) == set(converted)
    for key in legacy:
        np.testing.assert_array_equal(converted[key], legacy[key], err_msg=key)


@pytest.mark.parametrize('nep_file', _cpu_models(('dipole', 'polarizability')))
def test_format_1_tensor_model_evaluates_as_the_legacy_file(nep_file):
    """A converted dipole or polarizability model gives the values of the legacy file."""
    model_type = read_model(FORMAT_1_DIRECTORY / nep_file).model_type
    get = get_dipole if model_type == 'dipole' else get_polarizability
    structure = _structure(read_model(FORMAT_1_DIRECTORY / nep_file).types)
    np.testing.assert_array_equal(get(structure, model_filename=str(FORMAT_1_DIRECTORY / nep_file)),
                                  get(structure, model_filename=f'tests/nep_models/{nep_file}'))


@pytest.mark.parametrize('model_file', [ENERGY_REFERENCE_MODEL, ENERGY_REFERENCE_CHARGE_MODEL])
def test_energy_reference_is_added_to_the_atomic_energies(tmp_path, model_file):
    """The energy reference of a species is added to the energy of each of its atoms and changes
    neither the forces nor the virial."""
    lines = Path(model_file).read_text().splitlines()
    files = {}
    for name, references in [('with', '-1.5 -4.25'), ('without', '0 0')]:
        files[name] = tmp_path / f'{name}.txt'
        files[name].write_text('\n'.join(
            f'energy_reference {references}' if line.startswith('energy_reference') else line
            for line in lines) + '\n')
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.4, cubic=True)
    structure.rattle(0.1, seed=1)

    with_reference = structure.copy()
    with_reference.calc = CPUNEP(str(files['with']))
    structure.calc = CPUNEP(str(files['without']))
    reference = {'Te': -1.5, 'Pb': -4.25}
    np.testing.assert_allclose(
        with_reference.get_potential_energies() - structure.get_potential_energies(),
        [reference[symbol] for symbol in structure.get_chemical_symbols()], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(with_reference.get_forces(), structure.get_forces())
    np.testing.assert_array_equal(with_reference.get_stress(), structure.get_stress())


def test_comments_blank_lines_case_and_values_per_line(tmp_path):
    """Comments, blank lines, the case of names, the order of the fields and several values per
    line do not change the evaluation."""
    lines = (FORMAT_1_DIRECTORY / 'nep4_PbTe.txt').read_text().splitlines()
    header, values = lines[1:9], lines[9:]
    joined = []
    for line in values:
        if line.startswith('@') or not joined or joined[-1].startswith('@'):
            joined.append(line)
        else:
            joined[-1] += ' ' + line
    header = [line.upper() + ' # comment' for line in reversed(header)]
    edited = [lines[0], '# comment', ''] + header + joined
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(edited) + '\n')
    expected = _nepy_results(FORMAT_1_DIRECTORY / 'nep4_PbTe.txt')
    for key, value in _nepy_results(p).items():
        np.testing.assert_array_equal(value, expected[key], err_msg=key)


def _nepy_results(filename):
    """Evaluates a model on two atoms through the extension directly, which bypasses the checks
    of the Python reader."""
    cell = [6.0, 0, 0, 0, 6.0, 0, 0, 0, 6.0]
    positions = [0.0, 1.5, 0.0, 0.0, 0.0, 2.5]
    nepy = _nepy.NEPY(str(filename), 2, cell, ['Pb', 'Te'], positions, [207.2, 127.6])
    energies, forces, virials = nepy.get_potential_forces_and_virials()
    return dict(energies=energies, forces=forces, virials=virials)


def _replace(lines, prefix, replacement):
    return [replacement if line.startswith(prefix) else line for line in lines
            if replacement is not None or not line.startswith(prefix)]


@pytest.mark.parametrize('change, message', [
    (lambda lines: _replace(lines, 'format_version', 'format_version 2'),
     'Only format_version 1 is supported'),
    (lambda lines: _replace(lines, 'model', 'model qnep3_vdw'),
     'qnep3_vdw is an unsupported NEP model'),
    (lambda lines: _replace(lines, 'model', None), 'should have a line model <value>'),
    (lambda lines: _replace(lines, 'energy_reference', None), 'if and only if the model'),
    (lambda lines: _replace(lines, 'energy_reference', 'energy_reference 0'),
     'one value per type'),
    (lambda lines: _replace(lines, 'cutoff', None), 'has no cutoff line'),
    (lambda lines: _replace(lines, 'l_max', 'l_max 4 two 0'), "Cannot read 'two' as an integer"),
    (lambda lines: lines[:2] + ['unknown 1'] + lines[2:], 'unknown is an unknown field'),
    (lambda lines: lines[:2] + ['N_MAX 4 4'] + lines[2:], 'n_max appears twice'),
    (lambda lines: lines[:2] + ['@ parameters'] + lines[2:], 'This line should be @ <block>'),
    (lambda lines: lines[:2] + ['@ other 1', '0'] + lines[2:], 'This line should be @ <block>'),
    (lambda lines: lines[:-1], 'fewer values than its header describes'),
    (lambda lines: lines[:-1] + [lines[-1] + ' 1'], 'holds more than 30 values'),
    (lambda lines: lines[:9] + ['@ parameters 2280'] + lines[10:2290] + ['@ q_scaler 31']
     + lines[2290:2291] + lines[2292:], 'block parameters of'),
    (lambda lines: lines + ['@ zbl_parameters 1', '0'], 'block zbl_parameters of'),
    (lambda lines: lines + ['@ zbl_parameters 0'], 'zbl_parameters .* requires flexible ZBL'),
    (lambda lines: lines[:10] + ['1e39'] + lines[11:], 'outside the range of single precision'),
    (lambda lines: lines[:10] + ['3.4028235e38'] + lines[11:],
     'outside the range of single precision'),
    (lambda lines: lines[:10] + ['1e-50'] + lines[11:], 'outside the range of single precision'),
])
def test_malformed_file_raises_in_the_backend(tmp_path, change, message):
    """The extension rejects a malformed file in format 1 with a message naming the defect."""
    lines = (FORMAT_1_DIRECTORY / 'nep4_PbTe.txt').read_text().splitlines()
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(change(lines)) + '\n')
    with pytest.raises(RuntimeError, match=message):
        _nepy_results(p)


def test_tensor_model_with_zbl_raises_in_the_backend(tmp_path):
    """The extension rejects a dipole model with ZBL."""
    lines = (FORMAT_1_DIRECTORY / 'nep4_dipole_water.txt').read_text().splitlines()
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines[:3] + ['zbl 1 2'] + lines[3:]) + '\n')
    with pytest.raises(RuntimeError, match='A dipole or polarizability model has no ZBL'):
        _nepy.NEPY(str(p), 2, [6.0, 0, 0, 0, 6.0, 0, 0, 0, 6.0], ['O', 'H'],
                   [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [16.0, 1.0])


def test_first_line_as_gpumd_reads_it(tmp_path):
    """The extension takes a comment on the first line, the first token and the symbols in any
    case, and a leading zero of the count."""
    lines = (FORMAT_1_DIRECTORY / 'nep4_PbTe.txt').read_text().splitlines()
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(['NEP 02 te PB  # comment'] + lines[1:]) + '\n')
    expected = _nepy_results(FORMAT_1_DIRECTORY / 'nep4_PbTe.txt')
    for key, value in _nepy_results(p).items():
        np.testing.assert_array_equal(value, expected[key], err_msg=key)


@pytest.mark.parametrize('nep_file, line, replacement, message', [
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0 1e-50',
     "Cannot read '1e-50' as a number in single precision"),
    # 1.00000001 is 1 in single precision
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 1 1.00000001',
     'should satisfy 0 <= rc_inner < rc_outer'),
    ('nep4_PbTe.txt', 'energy_reference', 'energy_reference 1e-400 0',
     "Cannot read '1e-400' as a number"),
    ('nep4_PbTe.txt', 'cutoff', 'cutoff 8 2.5 74 10',
     'should satisfy 3 <= rc_angular <= rc_radial <= 100'),
    ('nep4_PbTe.txt', 'cutoff', 'cutoff 8 4 -1 10', "Cannot read '-1' as an integer"),
    ('nep4_PbTe.txt', 'l_max', 'l_max 4 1 0', 'The q_222 value in l_max must be 0 or 2'),
    ('nep4_PbTe.txt', 'n_max', 'n_max 16 4', "Cannot read '16' as an integer from 0 to 15"),
    ('nep4_PbTe.txt', 'n_max', 'n_max 4 15', "Cannot read '15' as an integer from 0 to 14"),
    ('nep4_PbTe.txt', 'basis_size', 'basis_size 8 17',
     "Cannot read '17' as an integer from 0 to 16"),
    ('nep4_PbTe.txt', 'ann', 'ann 301 0', "Cannot read '301' as an integer from 1 to 300"),
    ('nep4_PbTe.txt', 'ann', 'ann 30 3', 'ann allows one hidden layer'),
    ('nep4_PbTe.txt', 'basis_size', 'basis_size +8 8', "Cannot read '\\+8' as an integer"),
])
def test_fields_that_gpumd_rejects_raise_in_the_backend(tmp_path, nep_file, line, replacement,
                                                        message):
    """The extension reads the fields of format 1 with the ranges and precision of GPUMD, as
    read_model does."""
    lines = _replace((FORMAT_1_DIRECTORY / nep_file).read_text().splitlines(), line,
                     replacement)
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(ValueError):
        read_model(p)
    with pytest.raises(RuntimeError, match=message):
        _nepy_results(p)


@pytest.mark.parametrize('model', ['nep_temperature', 'qnep1', 'qnep2', 'nep_vdw'])
def test_flexible_zbl_of_a_model_other_than_nep_raises(tmp_path, model):
    """GPUMD reads flexible ZBL for model nep only, and so do read_model and the extension."""
    lines = _replace((FORMAT_1_DIRECTORY / 'nep4_zbl_flexible_CH.txt').read_text().splitlines(),
                     'model', f'model {model}')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines) + '\n')
    message = 'Flexible ZBL is only supported for model nep'
    with pytest.raises(ValueError, match=message):
        read_model(p)
    with pytest.raises(RuntimeError, match=message):
        _nepy_results(p)


def test_second_ann_value_with_leading_zeros_is_read(tmp_path):
    """GPUMD reads the integers of format 1 as digits, so a second ann value of 00 is 0, as
    read_model and the extension read it."""
    lines = _replace((FORMAT_1_DIRECTORY / 'nep4_PbTe.txt').read_text().splitlines(), 'ann',
                     'ann 30 00')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines) + '\n')
    assert read_model(p).n_neuron == 30
    reference = tmp_path / 'reference.txt'
    reference.write_text((FORMAT_1_DIRECTORY / 'nep4_PbTe.txt').read_text())
    assert _nepy_results(p) == _nepy_results(reference)


def test_comment_on_the_first_line_of_a_legacy_file_raises_in_the_backend(tmp_path):
    """The extension rejects a comment on the first line of a legacy file, which only format 1
    allows, as read_model does."""
    lines = Path('tests/nep_models/nep4_PbTe.txt').read_text().splitlines()
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join([lines[0] + ' # comment'] + lines[1:]) + '\n')
    with pytest.raises(ValueError):
        read_model(p)
    with pytest.raises(RuntimeError, match='The first line of nep.txt'):
        _nepy_results(p)


@pytest.mark.parametrize('nep_file, change, message', [
    ('nep4_PbTe.txt', lambda lines: ['nep 2 Te Xx'] + lines[1:], 'Xx is not an element'),
    ('nep4_PbTe.txt', lambda lines: ['nep 2 Te te'] + lines[1:], 'Te is listed twice'),
    ('nep_cm1.txt', lambda lines: _replace(lines, 'cutoff', 'cutoff 8 4 8 4 8 4 256 44'),
     'A qnep model requires uniform cutoffs'),
    ('nep4_zbl_flexible_CH.txt', lambda lines: _replace(lines, 'zbl', 'zbl 0 0 0.7'),
     'Flexible ZBL takes no cutoff factor'),
    ('nep4_zbl_typewise_cutoff_factor.txt',
     lambda lines: _replace(lines, 'zbl', 'zbl 0.75 1.5 0.4'), 'at least 0.5'),
    ('nep4_zbl_flexible_CH.txt',
     lambda lines: lines[:lines.index('@ zbl_parameters 30') + 1]
     + lines[lines.index('@ zbl_parameters 30') + 2:lines.index('@ zbl_parameters 30') + 3]
     + lines[lines.index('@ zbl_parameters 30') + 1:lines.index('@ zbl_parameters 30') + 2]
     + lines[lines.index('@ zbl_parameters 30') + 3:], 'should satisfy 0 <= rc_inner < rc_outer'),
])
def test_settings_that_format_1_does_not_allow_raise_in_the_backend(tmp_path, nep_file, change,
                                                                    message):
    """The extension rejects what GPUMD rejects in a file in format 1."""
    model = read_model(FORMAT_1_DIRECTORY / nep_file)
    lines = (FORMAT_1_DIRECTORY / nep_file).read_text().splitlines()
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(change(lines)) + '\n')
    n_types = len(model.types)
    with pytest.raises(RuntimeError, match=message):
        _nepy.NEPY(str(p), n_types, [9.0, 0, 0, 0, 9.0, 0, 0, 0, 9.0], list(model.types),
                   [float(n) for n in range(3 * n_types)], [1.0] * n_types)
