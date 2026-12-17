"""Tests of reading NEP models in format 1 of ``nep.txt`` and ``nep.restart``.

The files in ``tests/nep_models/format_1/`` are the models of ``tests/nep_models/`` converted with
``potentials/nep/nep_model_converter.py`` of GPUMD, which sets the energy references to zero, and
``nep_PbTe_energy_reference`` and ``qnep_PbTe_energy_reference``, the models of
``examples/nep_train/`` and ``examples/qnep_train/`` of GPUMD, whose energy references GPUMD
fitted.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

from calorine.nep import read_model
from calorine.nep.model import _get_nep_header

FORMAT_1_DIRECTORY = Path('tests/nep_models/format_1')
CONVERTED_MODELS = sorted(p.name for p in FORMAT_1_DIRECTORY.glob('*.txt')
                          if not p.stem.endswith('_energy_reference'))
CONVERTED_RESTARTS = sorted(p.stem for p in FORMAT_1_DIRECTORY.glob('*.restart')
                            if not p.stem.endswith('_energy_reference'))
ENERGY_REFERENCE_MODEL = FORMAT_1_DIRECTORY / 'nep_PbTe_energy_reference.txt'
ENERGY_REFERENCE_RESTART = FORMAT_1_DIRECTORY / 'nep_PbTe_energy_reference.restart'


def _assert_same_values(first, second, path='model'):
    """Asserts that two nested structures of dicts, sequences and numbers hold the same values."""
    if isinstance(first, dict):
        assert isinstance(second, dict), path
        assert set(first) == set(second), path
        for key in first:
            _assert_same_values(first[key], second[key], f'{path}[{key!r}]')
    elif isinstance(first, (list, tuple, np.ndarray)) and not isinstance(first, str):
        assert type(first) is type(second), path
        np.testing.assert_array_equal(np.asarray(first), np.asarray(second), err_msg=path)
    else:
        assert first == second, path


@pytest.mark.parametrize('nep_file', CONVERTED_MODELS)
def test_format_1_reads_as_the_legacy_file(nep_file):
    """A converted file holds the model of the legacy file, with energy references of zero."""
    legacy = read_model(f'tests/nep_models/{nep_file}')
    converted = read_model(FORMAT_1_DIRECTORY / nep_file)
    for field in legacy.__dataclass_fields__:
        _assert_same_values(getattr(legacy, field), getattr(converted, field), field)
    if legacy.model_type in ('dipole', 'polarizability'):
        assert converted.energy_reference is None
    else:
        assert converted.energy_reference == {symbol: 0.0 for symbol in legacy.types}


@pytest.mark.parametrize('stem', CONVERTED_RESTARTS)
def test_format_1_restart_reads_as_the_legacy_restart(stem):
    """A converted restart holds the parameters of the legacy restart."""
    legacy = read_model(f'tests/nep_models/{stem}.txt',
                        restart_file=f'tests/nep_models/{stem}.restart')
    converted = read_model(FORMAT_1_DIRECTORY / f'{stem}.txt',
                           restart_file=FORMAT_1_DIRECTORY / f'{stem}.restart')
    _assert_same_values(legacy.restart_parameters, converted.restart_parameters)


def test_energy_reference_of_a_gpumd_model():
    """The energy references of nep.txt and nep.restart are read in full precision."""
    model = read_model(ENERGY_REFERENCE_MODEL, restart_file=ENERGY_REFERENCE_RESTART)
    assert model.types == ('Te', 'Pb')
    assert model.energy_reference == {'Te': -3.7720781279999978, 'Pb': -3.772078128}
    assert model.restart_parameters is not None


@pytest.mark.parametrize('model_name, model_type, charge_mode, vdw', [
    ('nep', 'potential', 0, False),
    ('nep_temperature', 'temperature', 0, False),
    ('qnep1', 'potential_with_charges', 1, False),
    ('qnep2', 'potential_with_charges', 2, False),
    ('nep_dipole', 'dipole', 0, False),
    ('nep_polarizability', 'polarizability', 0, False),
    ('nep_vdw', 'potential', 0, True),
    ('qnep3_vdw', 'potential_with_charges', 2, True),
])
def test_header_of_each_model(tmp_path, model_name, model_type, charge_mode, vdw):
    """The model field sets the model type, the charge mode and the van der Waals flag."""
    lines = ['nep 1 Si', 'format_version 1', f'model {model_name}', 'cutoff 5 4 10 8',
             'n_max 4 4', 'basis_size 4 4', 'l_max 4 2 0', 'ann 5 0', '@ parameters 0',
             '@ q_scaler 0']
    if model_type not in ('dipole', 'polarizability'):
        lines.append('energy_reference -1.5')
    filename = tmp_path / 'nep.txt'
    filename.write_text('\n'.join(lines) + '\n')
    header = _get_nep_header(filename)
    assert (header['model_type'], header['charge_mode'], header['vdw']) == (
        model_type, charge_mode, vdw)
    assert header['types'] == ('Si',)


def test_header_read_stops_at_the_first_block(tmp_path):
    """The header is read from the fields that precede the first block, and the values of the
    blocks are left to the reader of the whole file."""
    lines = _format_1_lines('nep4_PbTe.txt')
    start = next(k for k, line in enumerate(lines) if line.startswith('@ parameters'))
    filename = _write(tmp_path, lines[:start + 1] + ['x'] + lines[start + 2:])
    assert _get_nep_header(filename) == {
        'version': 4, 'types': ('Te', 'Pb'), 'model_type': 'potential', 'charge_mode': 0,
        'vdw': False, 'model_token': 'nep', 'ANN': (30, 0)}
    with pytest.raises(ValueError, match='followed by "x"'):
        read_model(filename)


def test_header_read_with_a_field_after_the_blocks(tmp_path):
    """A field that follows the blocks is found by reading the whole file."""
    lines = _format_1_lines('nep4_PbTe.txt')
    ann = next(line for line in lines if line.startswith('ann'))
    filename = _write(tmp_path, [line for line in lines if line != ann] + [ann])
    assert _get_nep_header(filename)['ANN'] == (30, 0)


def test_header_refuses_a_second_hidden_layer(tmp_path):
    """GPUMD reads one hidden layer, so the header of format 1 refuses a second one."""
    lines = _replace(_format_1_lines('nep4_PbTe.txt'), 'ann', 'ann 30 3')
    with pytest.raises(ValueError, match='ann allows one hidden layer'):
        _get_nep_header(_write(tmp_path, lines))


def _format_1_lines(nep_file='nep_cm0.txt'):
    return (FORMAT_1_DIRECTORY / nep_file).read_text().splitlines()


def _write(tmp_path, lines):
    filename = tmp_path / 'nep.txt'
    filename.write_text('\n'.join(lines) + '\n')
    return filename


def test_comments_blank_lines_case_and_order(tmp_path):
    """Comments, blank lines, the case of names, the order of the records and the distribution
    of the values of a block over lines do not change the model."""
    lines = _format_1_lines()
    start = lines.index(next(line for line in lines if line.startswith('@ parameters')))
    header, values = lines[1:start], lines[start + 1:]
    reordered = [lines[0], '', '# a comment'] + [
        f'{line.upper()}  # comment' if line.startswith('n_max') else line
        for line in reversed(header)]
    # three values per line in the blocks
    block_lines = []
    pending = []
    for line in values:
        if line.startswith('@'):
            block_lines.extend([' '.join(pending)] if pending else [])
            block_lines.append(line.replace('@ q_scaler', '@ Q_SCALER'))
            pending = []
        else:
            pending.append(line)
            if len(pending) == 3:
                block_lines.append(' '.join(pending))
                pending = []
    block_lines.extend([' '.join(pending)] if pending else [])
    filename = _write(tmp_path, reordered + ['', lines[start]] + block_lines)
    original = read_model(FORMAT_1_DIRECTORY / 'nep_cm0.txt')
    model = read_model(filename)
    for field in original.__dataclass_fields__:
        _assert_same_values(getattr(original, field), getattr(model, field), field)


def _replace(lines, prefix, replacement):
    return [replacement if line.startswith(prefix) else line for line in lines
            if replacement is not None or not line.startswith(prefix)]


@pytest.mark.parametrize('change, message', [
    (lambda lines: _replace(lines, 'format_version', 'format_version 2'),
     'unsupported format_version'),
    (lambda lines: _replace(lines, 'model', 'model nep5'), 'unsupported model'),
    (lambda lines: _replace(lines, 'model', None), 'model line is missing'),
    (lambda lines: _replace(lines, 'energy_reference', None), 'energy_reference line is missing'),
    (lambda lines: _replace(lines, 'energy_reference', 'energy_reference 0 0'),
     'energy_reference line must have 3 entries'),
    (lambda lines: _replace(lines, 'ann', 'ann 30'), 'ann line must have 2 entries'),
    (lambda lines: lines[:2] + ['unknown 1'] + lines[2:], 'unknown field unknown'),
    (lambda lines: lines[:2] + ['N_MAX 4 4'] + lines[2:], 'n_max appears twice'),
    (lambda lines: lines[:2] + ['@ parameters'] + lines[2:], 'malformed block marker'),
    (lambda lines: lines[:2] + ['@ other 1', '0'] + lines[2:], 'malformed block marker'),
    (lambda lines: [line for line in lines if not line.startswith('@ q_scaler')]
     [:lines.index(next(line for line in lines if line.startswith('@ q_scaler')))],
     'block q_scaler is missing'),
    (lambda lines: lines[:-1], 'holds 29 instead of 30 values'),
    (lambda lines: lines[:-1] + [lines[-1] + ' 1'], 'holds more than 30 values'),
    (lambda lines: lines + ['1'], 'unknown field 1'),
    (lambda lines: [line.replace('@ parameters 3691', '@ parameters 3690')
                    for line in lines], 'unknown field'),
    (lambda lines: ['nep', *lines[1:]], 'the first line must be'),
    (lambda lines: ['nep 3 Ba Ti Ti', *lines[1:]], 'distinct species'),
    (lambda lines: ['nep 2 Ba Ti O', *lines[1:]], 'distinct species'),
])
def test_malformed_file(tmp_path, change, message):
    """A malformed file is rejected with a message naming the defect."""
    lines = _format_1_lines()
    with pytest.raises(ValueError, match=message):
        read_model(_write(tmp_path, change(lines)))


def test_block_of_wrong_size(tmp_path):
    """A block with the wrong number of values is rejected even if the total is right."""
    lines = _format_1_lines()
    index = lines.index('@ q_scaler 30')
    lines = lines[:index - 1] + ['@ q_scaler 31', lines[index - 1]] + lines[index + 1:]
    lines = [line.replace('@ parameters 3691', '@ parameters 3690') for line in lines]
    with pytest.raises(ValueError, match='expected 3691 values in block parameters'):
        read_model(_write(tmp_path, lines))


def test_tensor_model_with_energy_reference(tmp_path):
    """A dipole or polarizability model has no energy references and no ZBL."""
    lines = _format_1_lines('nep4_dipole_water.txt')
    with pytest.raises(ValueError, match='has no energy_reference'):
        read_model(_write(tmp_path, lines[:3] + ['energy_reference 0 0'] + lines[3:]))
    with pytest.raises(ValueError, match='has no zbl'):
        read_model(_write(tmp_path, lines[:3] + ['zbl 1 2'] + lines[3:]))


@pytest.mark.parametrize('references', [
    '-3.7 -3.8',
    # the references of the model in the other order of the species
    '-3.772078128 -3.7720781279999978',
])
def test_restart_with_other_energy_references(tmp_path, references):
    """A restart whose energy references differ from those of the model is rejected."""
    lines = ENERGY_REFERENCE_RESTART.read_text().splitlines()
    lines[1] = f'energy_reference 2 {references}'
    restart = tmp_path / 'nep.restart'
    restart.write_text('\n'.join(lines) + '\n')
    with pytest.raises(ValueError, match='differ from those of the model'):
        read_model(ENERGY_REFERENCE_MODEL, restart_file=restart)


@pytest.mark.parametrize('line, number', [
    (1, 'energy_reference 3 -3.7 -3.8'),
    (1, 'reference 2 -3.7 -3.8'),
    (2, 'parameters 3032'),
    (2, 'count 3033'),
])
def test_malformed_restart_header(tmp_path, line, number):
    """A restart whose header does not match its contents is rejected."""
    lines = ENERGY_REFERENCE_RESTART.read_text().splitlines()
    lines[line] = number
    restart = tmp_path / 'nep.restart'
    restart.write_text('\n'.join(lines) + '\n')
    with pytest.raises(IOError, match='Failed to parse'):
        read_model(ENERGY_REFERENCE_MODEL, restart_file=restart)


def test_legacy_restart_with_format_1_model():
    """A legacy restart is read with a model in format 1 with energy references of zero."""
    model = read_model(FORMAT_1_DIRECTORY / 'nep4_PbTe.txt',
                       restart_file='tests/nep_models/nep4_PbTe.restart')
    legacy = read_model('tests/nep_models/nep4_PbTe.txt',
                        restart_file='tests/nep_models/nep4_PbTe.restart')
    _assert_same_values(legacy.restart_parameters, model.restart_parameters)


def test_species_methods_keep_the_energy_references():
    """remove_species drops the energy reference of a species, add_species adds zero, and
    reorder keeps the references by species."""
    model = read_model(ENERGY_REFERENCE_MODEL, restart_file=ENERGY_REFERENCE_RESTART)
    assert model.remove_species(['Te']).energy_reference == {'Pb': -3.772078128}
    assert model.add_species(['Se'], seed=1).energy_reference == {
        'Te': -3.7720781279999978, 'Pb': -3.772078128, 'Se': 0.0}
    reordered = model.reorder(['Pb', 'Te'])
    assert reordered.energy_reference == model.energy_reference
    assert reordered._energy_reference_values() == [-3.772078128, -3.7720781279999978]
    model.energy_reference = None
    assert model.add_species(['Se'], seed=1).energy_reference is None
    assert model.remove_species(['Te']).energy_reference is None


def test_write_charge_model_with_typewise_cutoffs(tmp_path):
    """Format 1 rejects typewise cutoffs for a model with charges, and so does Model.write."""
    model = read_model('tests/nep_models/nep_cm1.txt')
    model.radial_cutoff = [6.0, 6.0, 6.0]
    model.angular_cutoff = [4.0, 4.0, 4.0]
    with pytest.raises(ValueError, match='A qnep1 model cannot have typewise cutoffs'):
        model.write(tmp_path / 'nep.txt')


def test_write_keeps_values_in_double_precision(tmp_path):
    """A value that %.9g does not reproduce is written in full and reads back exactly."""
    model = read_model(FORMAT_1_DIRECTORY / 'nep4_PbTe.txt')
    value = 0.1 + 2**-40
    model.radial_cutoff = 6 + 2**-40
    model.ann_parameters['b1'] = value
    model.q_scaler[0] = value
    model.write(tmp_path / 'nep.txt')
    written = read_model(tmp_path / 'nep.txt')
    assert written.radial_cutoff == 6 + 2**-40
    assert written.ann_parameters['b1'] == value
    assert written.q_scaler[0] == value


def _set_zbl_factor(model, value):
    model.zbl_typewise_cutoff_factor = value


def _set_b1(model, value):
    model.ann_parameters['b1'] = value


@pytest.mark.parametrize('change, message', [
    (lambda model: _set_zbl_factor(model, float('nan')), 'invalid float value in zbl'),
    (lambda model: _set_zbl_factor(model, 0.3), 'factor must be at least 0.5'),
    (lambda model: setattr(model, 'zbl', (2.0, 1.0)), 'zbl requires 0 <= inner < outer'),
    (lambda model: _set_b1(model, 1e-50), 'block parameters'),
    (lambda model: _set_b1(model, 1e39), 'block parameters'),
    (lambda model: model.q_scaler.__setitem__(0, float('inf')), 'block q_scaler'),
    (lambda model: setattr(model, 'energy_reference', {'te': -5.0, 'Pb': -1.0}),
     r"energy_reference holds the species \['Pb', 'te'\]"),
])
def test_write_refuses_a_file_that_cannot_be_read_back(tmp_path, change, message):
    """A model that would be written to a file that GPUMD and calorine cannot read is refused
    before the file is opened, leaving an existing file as it was."""
    model = read_model(FORMAT_1_DIRECTORY / 'nep4_zbl_typewise_cutoff_factor.txt')
    change(model)
    filename = tmp_path / 'nep.txt'
    filename.write_text('existing')
    with pytest.raises(ValueError, match=message):
        model.write(filename)
    assert filename.read_text() == 'existing'


def test_write_restart_refuses_a_file_that_cannot_be_read_back(tmp_path):
    """A restart that could not be read back is refused before either file is opened."""
    model = read_model(ENERGY_REFERENCE_MODEL, restart_file=ENERGY_REFERENCE_RESTART)
    model.restart_parameters['ann_mu']['b1'] = 1e39
    filenames = [tmp_path / 'nep.txt', tmp_path / 'nep.restart']
    for filename in filenames:
        filename.write_text('existing')
    with pytest.raises(ValueError, match='mean and standard deviation'):
        model.write(filenames[0], restart_file=filenames[1])
    with pytest.raises(ValueError, match='mean and standard deviation'):
        model.write_restart(filenames[1])
    assert [filename.read_text() for filename in filenames] == ['existing', 'existing']


@pytest.mark.parametrize('change, message', [
    (lambda lines: _replace(lines, 'energy_reference', 'energy_reference nan 0 0'),
     'invalid double value in energy_reference'),
    (lambda lines: lines[:10] + ['nan'] + lines[11:], 'followed by "nan"'),
    (lambda lines: lines[:10] + ['1e40'] + lines[11:], 'followed by "1e40"'),
    (lambda lines: lines[:10] + ['1e-50'] + lines[11:], 'followed by "1e-50"'),
    (lambda lines: lines[:10] + lines[11:], 'holds 3690 instead of 3691 values, followed by "@"'),
    (lambda lines: ['nep 3 Ba Ti Xx'] + lines[1:], r"unknown elements \['Xx'\]"),
    (lambda lines: ['nep 3 Ba Ti ti'] + lines[1:], 'distinct species'),
])
def test_values_and_elements_that_gpumd_rejects(tmp_path, change, message):
    """Values that are not finite numbers in single precision and unknown or repeated
    elements are rejected, as GPUMD rejects them."""
    with pytest.raises(ValueError, match=message):
        read_model(_write(tmp_path, change(_format_1_lines())))


@pytest.mark.parametrize('nep_file, line, replacement, message', [
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0.75 1.5 nan',
     'invalid float value in zbl'),
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0.75 1.5 inf',
     'invalid float value in zbl'),
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0.75 inf', 'invalid float value in zbl'),
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0 1e-50', 'invalid float value in zbl'),
    # 1.00000001 is 1 in single precision
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 1 1.00000001',
     'requires 0 <= inner < outer'),
    ('nep_cm0.txt', 'energy_reference', 'energy_reference 1_0 0 0',
     'invalid double value in energy_reference'),
    ('nep_cm0.txt', 'energy_reference', 'energy_reference 1e-400 0 0',
     'invalid double value in energy_reference'),
    ('nep_cm0.txt', 'cutoff', 'cutoff 8 2.5 256 44', 'cutoff requires 3 <= angular <= radial'),
    ('nep_cm0.txt', 'cutoff', 'cutoff 4 5 256 44', 'cutoff requires 3 <= angular <= radial'),
    ('nep_cm0.txt', 'cutoff', 'cutoff 101 4 256 44', 'cutoff requires 3 <= angular <= radial'),
    ('nep_cm0.txt', 'cutoff', 'cutoff 8 4 -1 44', 'cutoff requires an integer'),
    ('nep_cm0.txt', 'l_max', 'l_max 4 1 0', 'the q_222 value in l_max must be 0 or 2'),
    ('nep_cm0.txt', 'l_max', 'l_max 9 2 0', 'l_max requires an integer in'),
    ('nep_cm0.txt', 'l_max', 'l_max 4 2', 'l_max line must have 3 to 7 entries'),
    ('nep_cm0.txt', 'n_max', 'n_max 16 4', 'n_max requires an integer in'),
    ('nep_cm0.txt', 'n_max', 'n_max 4 15', 'n_max requires an integer in'),
    ('nep_cm0.txt', 'basis_size', 'basis_size 8 17', 'basis_size requires an integer in'),
    ('nep_cm0.txt', 'basis_size', 'basis_size +8 8', 'basis_size requires an integer in'),
    ('nep_cm0.txt', 'ann', 'ann 0 0', 'ann requires an integer in'),
    ('nep_cm0.txt', 'ann', 'ann 301 0', r'ann requires an integer in \[1, 300\], got 301'),
    ('nep_cm0.txt', 'ann', 'ann 30 3', 'ann allows one hidden layer'),
])
def test_fields_that_gpumd_rejects(tmp_path, nep_file, line, replacement, message):
    """Fields outside the values and ranges that GPUMD reads are rejected."""
    lines = _replace(_format_1_lines(nep_file), line, replacement)
    with pytest.raises(ValueError, match=message):
        read_model(_write(tmp_path, lines))


@pytest.mark.parametrize('value', ['3.4028235e38', '1e39'])
def test_block_value_above_single_precision(tmp_path, value):
    """A value of a block above the largest value in single precision is rejected without a
    warning, comparing in double precision as GPUMD does."""
    lines = _format_1_lines()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match=f'followed by "{value}"'):
            read_model(_write(tmp_path, lines[:10] + [value] + lines[11:]))


def test_zbl_parameters_without_flexible_zbl(tmp_path):
    """A block zbl_parameters is rejected unless the model uses flexible ZBL, as GPUMD reports
    it as an unhandled block."""
    lines = _format_1_lines() + ['@ zbl_parameters 0']
    with pytest.raises(ValueError, match='block zbl_parameters requires flexible ZBL'):
        read_model(_write(tmp_path, lines))


def test_first_line_as_gpumd_reads_it(tmp_path):
    """The first line takes a comment, a leading zero of the count and the symbols in any
    case, which are returned as those of the elements."""
    lines = _format_1_lines()
    model = read_model(_write(tmp_path, ['NEP 03 ba TI o  # comment'] + lines[1:]))
    assert model.types == ('Ba', 'Ti', 'O')
    assert model.energy_reference == {'Ba': 0.0, 'Ti': 0.0, 'O': 0.0}


@pytest.mark.parametrize('nep_file, line, replacement, message', [
    ('nep_cm1.txt', 'cutoff', 'cutoff 8 4 8 4 8 4 256 44', 'requires uniform cutoffs'),
    ('nep4_zbl_flexible_CH.txt', 'zbl', 'zbl 0 0 0.7', 'flexible ZBL takes no cutoff factor'),
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 1.5 0.75', 'requires 0 <= inner < outer'),
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0.75 1.5 0.4', 'at least 0.5'),
    ('nep4_zbl_typewise_cutoff_factor.txt', 'zbl', 'zbl 0.75 1.5 0.7 1', '2 or 3 entries'),
])
def test_settings_that_format_1_does_not_allow(tmp_path, nep_file, line, replacement, message):
    lines = _replace(_format_1_lines(nep_file), line, replacement)
    with pytest.raises(ValueError, match=message):
        read_model(_write(tmp_path, lines))


def test_flexible_zbl_row_with_inner_beyond_outer(tmp_path):
    lines = _format_1_lines('nep4_zbl_flexible_CH.txt')
    start = lines.index('@ zbl_parameters 30')
    lines[start + 1], lines[start + 2] = lines[start + 2], lines[start + 1]
    with pytest.raises(ValueError, match='each row of zbl_parameters requires 0 <= inner < outer'):
        read_model(_write(tmp_path, lines))


def test_restart_is_read_as_tokens(tmp_path):
    """The pairs of a restart may take any lines, and blank lines are ignored."""
    lines = ENERGY_REFERENCE_RESTART.read_text().splitlines()
    restart = tmp_path / 'nep.restart'
    tokens = [token for line in lines[3:] for token in line.split()]
    restart.write_text('\n'.join(lines[:3] + tokens) + '\n\n')
    model = read_model(ENERGY_REFERENCE_MODEL, restart_file=restart)
    expected = read_model(ENERGY_REFERENCE_MODEL, restart_file=ENERGY_REFERENCE_RESTART)
    _assert_same_values(expected.restart_parameters, model.restart_parameters)


@pytest.mark.parametrize('index, replacement, message', [
    (3, '0.1 -0.5', 'must be non-negative'),
    (3, '0.1 nan', 'finite decimal values'),
    (1, 'energy_reference two 0 0', 'expected "energy_reference <count>"'),
    (1, 'energy_reference 2 0 inf', 'expected 2 finite energy references'),
])
def test_malformed_restart_values(tmp_path, index, replacement, message):
    lines = ENERGY_REFERENCE_RESTART.read_text().splitlines()
    lines[index] = replacement
    restart = tmp_path / 'nep.restart'
    restart.write_text('\n'.join(lines) + '\n')
    with pytest.raises(IOError, match=message):
        read_model(ENERGY_REFERENCE_MODEL, restart_file=restart)


@pytest.mark.parametrize('nep_file, species', [
    ('qnep_BTO.txt', 'Ba'),
    ('nep4_PbTe.txt', 'Pb'),
    ('nep4_v3.9.5_PbTe_typewise_cutoffs.txt', 'Pb'),
])
def test_one_species_has_global_cutoffs(tmp_path, nep_file, species):
    """The four values of the cutoff line of a model with one species are global cutoffs.
    The model read back is written again as the same file."""
    model = read_model(f'tests/nep_models/{nep_file}').keep_species([species])
    model.write(tmp_path / 'nep.txt')
    read_back = read_model(tmp_path / 'nep.txt')
    assert read_back.radial_cutoff == model.radial_cutoff
    assert read_back.angular_cutoff == model.angular_cutoff
    read_back.write(tmp_path / 'again.txt')
    assert (tmp_path / 'again.txt').read_text() == (tmp_path / 'nep.txt').read_text()


@pytest.mark.parametrize('order', [1, 2, 3, 4])
def test_smooth_cutoff_roundtrip(tmp_path, order):
    """smooth_cutoff 2..4 round-trips in format 1; default 1 is omitted on write."""
    model = read_model('tests/nep_models/format_1/nep4_PbTe.txt')
    assert model.smooth_cutoff == 1
    assert read_model('tests/nep_models/nep4_PbTe.txt').smooth_cutoff == 1
    model.smooth_cutoff = order
    out = tmp_path / f'nep_smooth_{order}.txt'
    model.write(out)
    text = out.read_text()
    if order == 1:
        assert 'smooth_cutoff' not in text
        assert 'smooth_cutoff' not in model.training_parameters
    else:
        assert f'\nsmooth_cutoff {order}\n' in text
        assert model.training_parameters['smooth_cutoff'] == order
    reloaded = read_model(out)
    assert reloaded.smooth_cutoff == order


@pytest.mark.parametrize(
    'bad', ['smooth_cutoff 0', 'smooth_cutoff 5', 'smooth_cutoff 2 3', 'smooth_cutoff 2.5']
)
def test_smooth_cutoff_invalid_rejected(tmp_path, bad):
    lines = _format_1_lines('nep4_PbTe.txt')
    idx = next(i for i, line in enumerate(lines) if line.startswith('cutoff '))
    lines.insert(idx + 1, bad)
    with pytest.raises(ValueError, match='smooth_cutoff'):
        read_model(_write(tmp_path, lines))


@pytest.mark.parametrize('bad_value', [0, 5, True, False, 2.5, 3.0, '3'])
def test_smooth_cutoff_invalid_attribute_rejected(tmp_path, bad_value):
    model = read_model('tests/nep_models/format_1/nep4_PbTe.txt')
    model.smooth_cutoff = bad_value
    with pytest.raises(ValueError, match='smooth_cutoff'):
        _ = model.training_parameters
    with pytest.raises(ValueError, match='smooth_cutoff'):
        model.write(str(tmp_path / 'nep.txt'))
    with pytest.raises(ValueError, match='smooth_cutoff'):
        model.write_nepfile(str(tmp_path / 'nep.in'))
    assert list(tmp_path.iterdir()) == []


def test_smooth_cutoff_write_nepfile_overrides(tmp_path):
    import warnings
    from calorine.nep import read_nepfile

    m3 = read_model('tests/nep_models/format_1/nep4_PbTe.txt')
    m3.smooth_cutoff = 3
    with pytest.warns(UserWarning, match='smooth_cutoff: 2 -> 3'):
        m3.write_nepfile(str(tmp_path / 'nep_3_override.in'), {'smooth_cutoff': 2})
    assert read_nepfile(str(tmp_path / 'nep_3_override.in'))['smooth_cutoff'] == 3

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        m3.write_nepfile(str(tmp_path / 'nep_3_match.in'), {'smooth_cutoff': 3})
    assert read_nepfile(str(tmp_path / 'nep_3_match.in'))['smooth_cutoff'] == 3

    m1 = read_model('tests/nep_models/format_1/nep4_PbTe.txt')
    with pytest.warns(UserWarning, match='smooth_cutoff: 3 -> 1'):
        m1.write_nepfile(str(tmp_path / 'nep_1_override.in'), {'smooth_cutoff': 3})
    assert 'smooth_cutoff' not in read_nepfile(str(tmp_path / 'nep_1_override.in'))

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        m1.write_nepfile(str(tmp_path / 'nep_1_match.in'), {'smooth_cutoff': 1})
    assert 'smooth_cutoff' not in read_nepfile(str(tmp_path / 'nep_1_match.in'))


def test_smooth_cutoff_native_evaluation(tmp_path):
    """Check native energies and force derivatives for cutoff orders 2 through 4."""
    from ase.build import bulk
    from calorine.nep import get_potential_forces_and_virials

    structure = bulk('PbTe', 'rocksalt', a=6.46).repeat((2, 2, 2))
    structure.positions[0] += np.array([0.08, -0.05, 0.04])

    base = read_model('tests/nep_models/format_1/nep4_PbTe.txt')
    p1 = tmp_path / 'nep_1.txt'
    base.write(str(p1))
    e1, f1, _ = get_potential_forces_and_virials(structure, str(p1))

    h = 1e-5
    for order in (2, 3, 4):
        m = read_model('tests/nep_models/format_1/nep4_PbTe.txt')
        m.smooth_cutoff = order
        p = tmp_path / f'nep_{order}.txt'
        m.write(str(p))
        e_ord, f_ord, _ = get_potential_forces_and_virials(structure, str(p))
        assert abs(e_ord.sum() - e1.sum()) > 1e-2
        assert np.max(np.abs(f_ord - f1)) > 1e-3

        for axis in range(3):
            sp = structure.copy()
            sm = structure.copy()
            sp.positions[0, axis] += h
            sm.positions[0, axis] -= h
            ep, _, _ = get_potential_forces_and_virials(sp, str(p))
            em, _, _ = get_potential_forces_and_virials(sm, str(p))
            fd = -(ep.sum() - em.sum()) / (2.0 * h)
            assert f_ord[0, axis] == pytest.approx(fd, rel=1e-6, abs=1e-6)
