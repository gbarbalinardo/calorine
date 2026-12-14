import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress

from calorine.nep import (get_parity_data, read_loss, read_nepfile, read_structures, write_nepfile,
                          write_structures)
from calorine.nep.tensor_conventions import nep_reduced6_to_ase_voigt6

from warning_utils import get_warning_messages


@pytest.fixture
def PbTe():
    PbTeBulk = bulk('PbTe', crystalstructure='rocksalt', a=4)
    PbTeBulk[0].position += np.array([0.03, 0.02, 0])
    return PbTeBulk


@pytest.fixture
def TenPbTeWithInfo(PbTe):
    n_structures = 10
    structures = []
    for i in range(n_structures):
        # Test with differently sized structures in the test set
        atoms = PbTe.copy().repeat(i + 1)
        natoms = len(atoms)
        atoms.info['energy_target'] = float(i)
        atoms.info['energy_predicted'] = float(i)
        v = np.arange(i, natoms * 3 + i).reshape((natoms, 3))
        atoms.new_array('force_target', v)
        atoms.new_array('force_predicted', v)
        v = np.arange(i, natoms * 9 + i).reshape((natoms, 9))
        atoms.new_array('bec_target', v)
        atoms.new_array('bec_predicted', v)
        v = np.arange(i, natoms * 6 + i).reshape((natoms, 6))
        atoms.new_array('atomic_v_target', v)
        atoms.new_array('atomic_v_predicted', v)
        v = -np.arange(i, 6 + i).reshape(6)
        atoms.info['virial_target'] = v
        atoms.info['virial_predicted'] = v
        v = -np.arange(i, 6 + i).reshape(6)
        atoms.info['stress_target'] = v
        atoms.info['stress_predicted'] = v
        v = -np.arange(i + 1, 6 + i + 1).reshape(6)
        atoms.info['polarizability_target'] = v
        atoms.info['polarizability_predicted'] = v
        v = -np.arange(i + 2, 3 + i + 2).reshape(3)
        atoms.info['dipole_target'] = v
        atoms.info['dipole_predicted'] = v
        structures.append(atoms)
    return structures


def sel2idx(select: str) -> int:
    # ASE's Voigt-6 order (xx,yy,zz,yz,xz,xy). read_structures() converts
    # virial/stress/polarizability to this order immediately upon parsing,
    # so get_parity_data() can assume it directly.
    map = {'x': 0, 'y': 1, 'z': 2, 'xx': 0, 'yy': 1, 'zz': 2, 'yz': 3, 'xz': 4, 'xy': 5}
    return map[select]


# --- read_nepfile ---
def test_read_nepfile_unknown_setting(tmpdir):
    """Reads a nep.in file with an unkwown setting"""
    p = tmpdir.join('nep.in')
    p.write('test 1\n')
    settings = read_nepfile(str(p))
    assert settings['test'] == '1'


def test_read_nepfile_run_comment(tmpdir):
    """Reads a nep.in file with a comment"""
    p = tmpdir.join('nep.in')
    p.write('#basis_size 10 6\n')
    p.write('# basis_size 10 6\n')
    settings = read_nepfile(str(p))
    assert settings == {}


@pytest.mark.parametrize('value, expected', [
    ('test 1 # this is a comment\n', {'test': '1'}),
    ('neuron 12 # this is a comment\n', {'neuron': 12}),
])
def test_read_nepfile_inline_comment(tmpdir, value, expected):
    """Reads a nep.in file with inline comments"""
    p = tmpdir.join('nep.in')
    p.write(value)
    settings = read_nepfile(str(p))
    for key, val in expected.items():
        assert settings[key] == val


@pytest.mark.parametrize('value, expected', [
    ('neuron 12\n', 12),
    ('neuron 12 8\n', [12, 8]),
    # nep reads a second hidden layer of zero neurons as one hidden layer
    ('neuron 12 0\n', 12),
])
def test_read_nepfile_neuron(tmpdir, value, expected):
    """neuron is an integer for one hidden layer and a list for two"""
    p = tmpdir.join('nep.in')
    p.write(value)
    assert read_nepfile(str(p))['neuron'] == expected


def test_read_nepfile_nep():
    """Reads a nep.in file"""
    settings = read_nepfile('tests/example_files/nep.in')
    assert settings['version'] == 4
    assert settings['type'] == [2, 'C', 'H']
    assert settings['cutoff'] == [8, 4]
    assert settings['n_max'] == [8, 6]
    assert settings['l_max'] == [4]
    assert settings['neuron'] == 50
    assert settings['lambda_1'] == 0.01
    assert settings['lambda_2'] == 0.01
    assert settings['batch'] == 100
    assert settings['population'] == 50
    assert settings['generation'] == 50000
    assert settings['lambda_e'] == 1
    assert 'lambda_f' not in settings.keys()


def test_read_nepfile_nep_blank_line(tmpdir):
    """Reads a nep.in file with a blank line"""
    p = tmpdir.join('nep.in')
    p.write('\n')
    settings = read_nepfile(str(p))
    assert settings == {}


def test_read_nepfile_atomic_v():
    """Reads atomic_v and model_type from nep.in file"""
    settings = read_nepfile('tests/example_files/atomic_polarizability/nep.in')
    assert settings['model_type'] == 2
    assert settings['atomic_v'] == 1


def test_read_nepfile_charge_mode_without_flip_charge(tmpdir):
    """Reads a nep.in file with a bare charge_mode line"""
    p = tmpdir.join('nep.in')
    p.write('charge_mode 1\n')
    settings = read_nepfile(str(p))
    assert settings['charge_mode'] == [1]


def test_read_nepfile_charge_mode_with_flip_charge(tmpdir):
    """Reads a nep.in file with the extended charge_mode <mode> <flip_charge> syntax"""
    p = tmpdir.join('nep.in')
    p.write('charge_mode 1 1\n')
    settings = read_nepfile(str(p))
    assert settings['charge_mode'] == [1, 1]


def test_read_nepfile_model_and_flip_charge(tmpdir):
    """Reads the model name as a string and flip_charge as an integer."""
    p = tmpdir.join('nep.in')
    p.write('model qnep1\nflip_charge 1\n')
    settings = read_nepfile(str(p))
    assert settings['model'] == 'qnep1'
    assert settings['flip_charge'] == 1


def test_read_nepfile_use_typewise_cutoff_zbl(tmpdir):
    """Reads use_typewise_cutoff_zbl with a factor and as a bare keyword.

    The `nep` executable accepts the keyword without a value, in which case it applies a
    factor of 0.7, so there is no number to return.
    """
    p = tmpdir.join('nep.in')
    p.write('zbl 2\nuse_typewise_cutoff_zbl 0.8\n')
    assert read_nepfile(str(p))['use_typewise_cutoff_zbl'] == 0.8
    p.write('zbl 2\nuse_typewise_cutoff_zbl\n')
    assert read_nepfile(str(p))['use_typewise_cutoff_zbl'] == ''


# --- read_loss ---
def test_read_loss():
    """Reads a loss.out file"""
    loss = read_loss('tests/example_files/loss.out')
    columns_check = loss.columns == [
        'total',
        'L1',
        'L2',
        'rmse_energy_train',
        'rmse_force_train',
        'rmse_virial_train',
        'rmse_energy_test',
        'rmse_force_test',
        'rmse_virial_test',
    ]
    assert columns_check.all()
    assert loss.index.dtype == int
    assert loss.index[0] == 100
    assert len(loss) == 95


def test_read_loss_polarizability():
    """Reads a loss.out file"""
    loss = read_loss('tests/example_files/loss_polarizability.out')
    columns_check = loss.columns == [
        'total',
        'L1',
        'L2',
        'rmse_tensor_train',
        'rmse_tensor_test',
    ]
    assert columns_check.all()
    assert loss.index.dtype == int
    assert loss.index[0] == 100
    assert len(loss) == 95


def test_read_loss_qnep():
    """Reads a loss.out file"""
    loss = read_loss('tests/example_files/loss_qnep.out')
    columns_check = loss.columns == [
        'total',
        'L1',
        'L2',
        'rmse_energy_train',
        'rmse_force_train',
        'rmse_virial_train',
        'rmse_charge_train',
        'rmse_bec_train',
        'rmse_energy_test',
        'rmse_force_test',
        'rmse_virial_test',
        'rmse_charge_test',
        'rmse_bec_test',
    ]
    assert columns_check.all()
    assert loss.index.dtype == int
    assert loss.index[0] == 100
    assert len(loss) == 15


def test_read_loss_single_row(tmpdir):
    """Tries to read a loss.out file that has only a single row"""
    p = tmpdir.join('loss.out')
    p.write('100 2 3 4 5 6 7 8 9 10\n')
    loss = read_loss(str(p))
    columns_check = loss.columns == [
        'total',
        'L1',
        'L2',
        'rmse_energy_train',
        'rmse_force_train',
        'rmse_virial_train',
        'rmse_energy_test',
        'rmse_force_test',
        'rmse_virial_test',
    ]
    assert columns_check.all()
    assert loss.index.dtype == int
    assert loss.index[0] == 100


def test_read_loss_single_polarizability_row(tmpdir):
    """Tries to read a loss.out file that has only a single row"""
    p = tmpdir.join('loss.out')
    p.write('100 2 3 4 5 6\n')
    loss = read_loss(str(p))
    columns_check = loss.columns == [
        'total',
        'L1',
        'L2',
        'rmse_tensor_train',
        'rmse_tensor_test',
    ]
    assert columns_check.all()
    assert loss.index.dtype == int
    assert loss.index[0] == 100


def test_read_loss_single_qnep_row(tmpdir):
    """Tries to read a loss.out file that has only a single row"""
    p = tmpdir.join('loss.out')
    p.write('100 2 3 4 5 6 7 8 9 10 11 12 13 14\n')
    loss = read_loss(str(p))
    columns_check = loss.columns == [
        'total',
        'L1',
        'L2',
        'rmse_energy_train',
        'rmse_force_train',
        'rmse_virial_train',
        'rmse_charge_train',
        'rmse_bec_train',
        'rmse_energy_test',
        'rmse_force_test',
        'rmse_virial_test',
        'rmse_charge_test',
        'rmse_bec_test',
    ]
    assert columns_check.all()
    assert loss.index.dtype == int
    assert loss.index[0] == 100


def test_read_loss_custom_output_interval(tmpdir):
    """Reads a loss.out file written with an output_interval other than 100"""
    p = tmpdir.join('loss.out')
    rows = [f'{generation} 2 3 4 5 6 7 8 9 10' for generation in range(5, 105, 5)]
    p.write('\n'.join(rows) + '\n')
    loss = read_loss(str(p))
    assert loss.index.dtype == int
    assert list(loss.index) == list(range(5, 105, 5))


def test_read_loss_restart(tmpdir):
    """Reads a loss.out file to which a restarted run has appended its own generations"""
    p = tmpdir.join('loss.out')
    run = [f'{generation} 2 3 4 5 6 7 8 9 10' for generation in range(5, 105, 5)]
    p.write('\n'.join(run + run + run) + '\n')
    loss = read_loss(str(p))
    assert loss.index.dtype == int
    assert list(loss.index) == list(range(5, 305, 5))


def test_read_loss_restart_of_unequal_length(tmpdir):
    """Reads a loss.out file whose runs stopped at different generations"""
    p = tmpdir.join('loss.out')
    rows = [f'{generation} 2 3 4 5 6 7 8 9 10' for generation in [50, 100, 150, 50, 100, 50]]
    p.write('\n'.join(rows) + '\n')
    loss = read_loss(str(p))
    assert list(loss.index) == [50, 100, 150, 200, 250, 300]


def test_read_loss_malformed_file(tmpdir):
    """Tries to read a malformed loss.out file"""
    p = tmpdir.join('loss_invalid.out')
    p.write('0 0 0 0 0 0 0\n')
    with pytest.raises(ValueError, match='Input file contains 7 data columns'):
        read_loss(str(p))


_LOSS_NEP_COLUMNS = (
    'rmse_energy_train rmse_force_train rmse_virial_train'
    ' rmse_energy_test rmse_force_test rmse_virial_test'
)
_LOSS_QNEP_COLUMNS = (
    'rmse_energy_train rmse_force_train rmse_virial_train rmse_charge_train rmse_bec_train'
    ' rmse_energy_test rmse_force_test rmse_virial_test rmse_charge_test rmse_bec_test'
)
_LOSS_EDIFF_COLUMNS = ' rmse_ediff_train rmse_ediff_test'
_LOSS_NEP_TAGS = [
    'total', 'L1', 'L2',
    'rmse_energy_train', 'rmse_force_train', 'rmse_virial_train',
    'rmse_energy_test', 'rmse_force_test', 'rmse_virial_test',
]
_LOSS_QNEP_TAGS = [
    'total', 'L1', 'L2',
    'rmse_energy_train', 'rmse_force_train', 'rmse_virial_train',
    'rmse_charge_train', 'rmse_bec_train',
    'rmse_energy_test', 'rmse_force_test', 'rmse_virial_test', 'rmse_charge_test', 'rmse_bec_test',
]
_LOSS_EDIFF_TAGS = ['rmse_ediff_train', 'rmse_ediff_test']
_LOSS_DIPOLE_TAGS = ['total', 'L1', 'L2', 'rmse_dipole_train', 'rmse_dipole_test']
_LOSS_POLARIZABILITY_TAGS = [
    'total', 'L1', 'L2', 'rmse_polarizability_train', 'rmse_polarizability_test']


def _write_loss_with_header(path, runs):
    """Writes a loss.out file the way GPUMD does, one header per run. Each run
    is a pair of the column names after `generation total L1 L2` and the
    generations of its rows. The value in column j of a row is j + generation.
    """
    lines = []
    for columns, generations in runs:
        names = f'generation total L1 L2 {columns}'.split()
        lines += ['# format_version 1', '# output_interval 100', f'# columns {" ".join(names)}']
        lines += [' '.join([str(generation)] + [str(j + generation) for j in range(1, len(names))])
                  for generation in generations]
    path.write('\n'.join(lines) + '\n')


@pytest.mark.parametrize('columns, expected_tags', [
    (_LOSS_NEP_COLUMNS, _LOSS_NEP_TAGS),
    (_LOSS_QNEP_COLUMNS, _LOSS_QNEP_TAGS),
    ('rmse_dipole_train rmse_dipole_test', _LOSS_DIPOLE_TAGS),
    ('rmse_polarizability_train rmse_polarizability_test', _LOSS_POLARIZABILITY_TAGS),
    (_LOSS_NEP_COLUMNS + _LOSS_EDIFF_COLUMNS, _LOSS_NEP_TAGS + _LOSS_EDIFF_TAGS),
    (_LOSS_QNEP_COLUMNS + _LOSS_EDIFF_COLUMNS, _LOSS_QNEP_TAGS + _LOSS_EDIFF_TAGS),
])
def test_read_loss_with_header(tmpdir, columns, expected_tags):
    """Reads the column names of a loss.out file from its header"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [(columns, [100, 200, 300])])
    loss = read_loss(str(p))
    assert list(loss.columns) == expected_tags
    assert loss.index.dtype == int
    assert list(loss.index) == [100, 200, 300]
    assert loss.iloc[1].tolist() == [j + 200 for j in range(1, len(expected_tags) + 1)]


def test_read_loss_with_header_keeps_labels_as_written(tmpdir):
    """Keeps the labels of the columns line exactly as written"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [('rmse_dipole_train rmse_dipole_test rmse_new_train', [100])])
    loss = read_loss(str(p))
    assert list(loss.columns) == _LOSS_DIPOLE_TAGS + ['rmse_new_train']


def test_read_loss_with_header_restart(tmpdir):
    """Offsets the generations of a run appended by a restart"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [(_LOSS_NEP_COLUMNS, [100, 200, 300]),
                                (_LOSS_NEP_COLUMNS, [100, 200])])
    loss = read_loss(str(p))
    assert list(loss.columns) == _LOSS_NEP_TAGS
    assert list(loss.index) == [100, 200, 300, 400, 500]


@pytest.mark.parametrize('first_run, second_run, expected_index', [
    ([100, 200], [1, 2], [100, 200, 201, 202]),
    ([100, 200], [200, 400], [100, 200, 400, 600]),
])
def test_read_loss_with_header_restart_at_any_generation(
        tmpdir, first_run, second_run, expected_index):
    """Offsets a run appended by a restart whose first generation does not exceed the last
    generation of the run before it"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [(_LOSS_NEP_COLUMNS, first_run), (_LOSS_NEP_COLUMNS, second_run)])
    loss = read_loss(str(p))
    assert list(loss.index) == expected_index


@pytest.mark.parametrize('first_run, second_run, expected_index', [
    ([1, 2], [3, 4], [1, 2, 3, 4]),
    ([100], [1000, 2000], [100, 1000, 2000]),
])
def test_read_loss_with_header_continued_generations(
        tmpdir, first_run, second_run, expected_index):
    """Keeps the generations of a run that continues the count of the run before it"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [(_LOSS_NEP_COLUMNS, first_run), (_LOSS_NEP_COLUMNS, second_run)])
    loss = read_loss(str(p))
    assert list(loss.index) == expected_index


def test_read_loss_with_header_continued_generations_of_neppo(tmpdir):
    """Reads a loss.out file of two calls of Trainer.train of neppo, which keeps counting"""
    columns = (
        'generation total L1 L2 rmse_energy_train rmse_force_train rmse_virial_train'
        ' rmse_energy_test rmse_force_test rmse_virial_test'
    )
    header = ['# format_version 1', '# output_interval 1', f'# columns {columns}']
    rows = [f'{generation} {total} 0 0 0.1 0.2 0.3 0 0 0'
            for generation, total in [(1, 0.5), (2, 0.4), (3, 0.3), (4, 0.2)]]
    p = tmpdir.join('loss.out')
    p.write('\n'.join(header + rows[:2] + header + rows[2:]) + '\n')
    loss = read_loss(str(p))
    assert list(loss.index) == [1, 2, 3, 4]
    assert list(loss.total) == [0.5, 0.4, 0.3, 0.2]


def test_read_loss_restart_at_equal_generation(tmpdir):
    """Offsets a run without header whose first generation equals the last one before it"""
    p = tmpdir.join('loss.out')
    rows = [f'{generation} 2 3 4 5 6 7 8 9 10' for generation in [100, 200, 200, 400]]
    p.write('\n'.join(rows) + '\n')
    loss = read_loss(str(p))
    assert list(loss.index) == [100, 200, 400, 600]


@pytest.mark.parametrize('runs', [
    [(_LOSS_NEP_COLUMNS, [100, 200]), (_LOSS_NEP_COLUMNS + _LOSS_EDIFF_COLUMNS, [])],
    [(_LOSS_NEP_COLUMNS + _LOSS_EDIFF_COLUMNS, []), (_LOSS_NEP_COLUMNS, [100, 200])],
])
def test_read_loss_with_header_ignores_runs_without_rows(tmpdir, runs):
    """Reads a file holding a run with other columns that stopped before its first output"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, runs)
    loss = read_loss(str(p))
    assert list(loss.columns) == _LOSS_NEP_TAGS
    assert list(loss.index) == [100, 200]


def test_read_loss_with_header_runs_with_different_columns(tmpdir):
    """Reads runs whose columns differ as the union of their columns, with NaN where a run
    does not name a column"""
    coexistence_columns = _LOSS_QNEP_COLUMNS.replace(
        'rmse_bec_train', 'rmse_bec_train rmse_coexistence_train').replace(
        'rmse_bec_test', 'rmse_bec_test rmse_coexistence_test')
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [(_LOSS_QNEP_COLUMNS, [100, 200]),
                                (_LOSS_NEP_COLUMNS, []),
                                (coexistence_columns, [100])])
    loss = read_loss(str(p))
    assert list(loss.columns) == _LOSS_QNEP_TAGS + [
        'rmse_coexistence_train', 'rmse_coexistence_test']
    assert list(loss.index) == [100, 200, 300]
    first_run = loss.loc[[100, 200]]
    assert first_run[['rmse_coexistence_train', 'rmse_coexistence_test']].isna().all().all()
    for generation in (100, 200):
        expected = [j + generation for j in range(1, len(_LOSS_QNEP_TAGS) + 1)]
        assert list(first_run.loc[generation, _LOSS_QNEP_TAGS]) == expected
    second_run_tags = _LOSS_QNEP_TAGS.copy()
    second_run_tags.insert(second_run_tags.index('rmse_bec_train') + 1, 'rmse_coexistence_train')
    second_run_tags.append('rmse_coexistence_test')
    expected = [j + 100 for j in range(1, len(second_run_tags) + 1)]
    assert list(loss.loc[300, second_run_tags]) == expected


def test_read_loss_with_header_dipole_and_polarizability_stay_distinct(tmpdir):
    """A dipole run and a polarizability run keep their own column names"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [('rmse_dipole_train rmse_dipole_test', [100]),
                                ('rmse_polarizability_train rmse_polarizability_test', [100])])
    loss = read_loss(str(p))
    assert list(loss.columns) == _LOSS_DIPOLE_TAGS + [
        'rmse_polarizability_train', 'rmse_polarizability_test']
    assert list(loss.index) == [100, 200]
    assert loss['rmse_dipole_train'].iloc[[0]].notna().all()
    assert loss['rmse_dipole_train'].iloc[[1]].isna().all()
    assert loss['rmse_polarizability_train'].iloc[[0]].isna().all()
    assert loss['rmse_polarizability_train'].iloc[[1]].notna().all()


def test_read_loss_with_header_run_names_a_column_twice(tmpdir):
    """A run that names a column twice is rejected when the other runs name other columns"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [('rmse_dipole_train rmse_dipole_train', [100]),
                                (_LOSS_NEP_COLUMNS, [100])])
    with pytest.raises(ValueError, match='names the columns rmse_dipole_train more than once'):
        read_loss(str(p))


def test_read_loss_with_header_without_rows(tmpdir):
    """Reads a loss.out file of a run stopped before its first output"""
    p = tmpdir.join('loss.out')
    _write_loss_with_header(p, [(_LOSS_NEP_COLUMNS, [])])
    loss = read_loss(str(p))
    assert list(loss.columns) == _LOSS_NEP_TAGS
    assert len(loss) == 0


# --- write_structures ---
def test_write_structures_single_structure(tmpdir, PbTe):
    """Writes a structure to a extxyz-file"""
    p = tmpdir.join('train.xyz')
    PbTe.calc = LennardJones()
    write_structures(str(p), [PbTe])
    read_structure = read(str(p), format='extxyz')
    assert np.isclose(
        read_structure.cell.volume, PbTe.cell.volume, atol=1e-12, rtol=1e-6
    )
    assert np.isclose(
        read_structure.get_potential_energy(),
        PbTe.get_potential_energy(),
        atol=1e-12,
        rtol=1e-6,
    )
    assert np.allclose(read_structure.positions, PbTe.positions, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        read_structure.get_forces(), PbTe.get_forces(), atol=1e-12, rtol=1e-6
    )
    # Written accuracy is around 2e-6
    assert np.allclose(
        read_structure.get_stress(), PbTe.get_stress(voigt=True), atol=1e-12, rtol=1e-5
    )


def test_write_structures_with_weight(tmpdir, PbTe):
    """Writes structures with weight to an extxyz-file"""
    p = tmpdir.join('train.xyz')
    structure1 = PbTe.copy()
    structure2 = PbTe.copy()
    structure1.calc = LennardJones()
    structure2.calc = LennardJones()
    structure1.info['weight'] = 1
    structure2.info['weight'] = 50
    write_structures(str(p), [structure1, structure2])
    with open(str(p), 'r') as f:
        lines = f.readlines()
        assert 'weight=1' in lines[1]
        assert 'weight=50' in lines[5]


def test_write_structure_with_filename(tmpdir, PbTe):
    """Writes with a filename to an extxyz-file"""
    p = tmpdir.join('train.xyz')
    PbTe.calc = LennardJones()
    PbTe.info['filename'] = 'result.testcar'
    write_structures(str(p), [PbTe])
    read_structure = read(str(p), format='extxyz')
    assert read_structure.info['filename'] == 'result.testcar'
    with open(str(p), 'r') as f:
        lines = f.readlines()
        assert 'filename=result.testcar' in lines[1]


def test_write_structure_without_energy_or_forces(tmpdir):
    """Tries to write a structure without a calculator attached"""
    p = tmpdir.join('train.xyz')
    C = Atoms('C', positions=[(0, 0, 0)])
    with pytest.raises(RuntimeError) as e:
        write_structures(str(p), [C])
    expected = str('Failed to retrieve target energies/forces,'
                   ' dipoles, or polarizabilities for structure')
    assert expected in str(e)


def test_write_structure_without_cell(tmpdir):
    """Tries to write a structure without a proper cell"""
    p = tmpdir.join('train.xyz')
    C = Atoms('C', positions=[(0, 0, 0)])
    C.calc = LennardJones()
    with pytest.raises(ValueError) as e:
        write_structures(str(p), [C])
    assert 'You have 0 lattice vectors: volume not defined' in str(e)


def test_write_structure_with_zero_cell_volume(tmpdir):
    """Tries to write a structure without a proper celld"""
    p = tmpdir.join('train.xyz')
    C = Atoms('C', positions=[(0, 0, 0)], cell=[1e-12, 1e-12, 1e-12])
    C.calc = LennardJones()
    with pytest.raises(ValueError) as e:
        write_structures(str(p), [C])
    assert 'Structure cell must have a non-zero volume' in str(e)


# get_parity_data
@pytest.mark.parametrize('property', ['energy', 'force', 'atomic_v', 'virial', 'stress'])
def test_get_parity_data(property, TenPbTeWithInfo):
    """Extracts parity data from a list of structures"""
    df = get_parity_data(structures=TenPbTeWithInfo, property=property, flatten=False)
    assert np.all(df.columns == ['predicted', 'target'])
    assert len(df['target']) == 10
    assert len(df['target']) == len(df['predicted'])
    if not property == 'energy':
        assert df['target'][0].shape == df['predicted'][0].shape


@pytest.mark.parametrize(
    'property, selection',
    [('force', ['x']),
     ('atomic_v', ['xx']),
     ('virial', ['x', 'y', 'z']),
     ('stress', ['xx', 'yy', 'zz'])],
)
def test_get_parity_data_diagonal_components(TenPbTeWithInfo, property, selection):
    """Extracts parity data from a list of structures, selecting properties on the diagonal."""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert np.shape(df['target'][i])[-1] == len(selection)
        assert np.shape(df['target'][i]) == np.shape(df['predicted'][i])
        for j, select in enumerate(selection):
            if property in ('force', 'atomic_v'):
                expected_target = structure.arrays[f'{property}_target'][
                    :, sel2idx(select)
                ]
                expected_predicted = structure.arrays[f'{property}_predicted'][
                    :, sel2idx(select)
                ]
            elif property in ('virial', 'stress'):
                expected_target = structure.info[f'{property}_target'][sel2idx(select)]
                expected_predicted = structure.info[f'{property}_predicted'][
                    sel2idx(select)
                ]
            assert np.all(df['target'][i][..., j] == expected_target)
            assert np.all(df['predicted'][i][..., j] == expected_predicted)


@pytest.mark.parametrize(
    'property, selection',
    [('virial', ['yz', 'xz', 'xy']), ('stress', ['yz', 'xz', 'xy'])],
)
def test_get_parity_data_off_diagonal_components(TenPbTeWithInfo, property, selection):
    """Extracts parity data from a list of structures, selecting properties on the off-diagonal."""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert len(df['target'][i]) == len(selection)
        assert len(df['target'][i]) == len(df['predicted'][i])
        for j, select in enumerate(selection):
            expected_target = structure.info[f'{property}_target'][sel2idx(select)]
            expected_predicted = structure.info[f'{property}_predicted'][
                sel2idx(select)
            ]
            assert np.all(df['target'][i][j] == expected_target)
            assert np.all(df['predicted'][i][j] == expected_predicted)


def test_get_parity_data_stress_selection_matches_converted_raw_file():
    """Non-circular check for the ordering bug fixed in read_structures/
    get_parity_data: reads stress_train.out independently via np.loadtxt
    (bypassing calorine's own parsing entirely), converts it from `nep`'s
    native order to ASE order, and checks that both read_structures'
    stored values and get_parity_data's named-component selection agree
    with it -- using a hardcoded ASE-Voigt index (5 for `xy`), not a second
    copy of any mapping dict that could drift in sync with a regression."""
    folder = './tests/example_files/nep/v3.7'
    train, _ = read_structures(folder)
    raw = np.loadtxt(f'{folder}/stress_train.out').reshape((-1, 12))
    for i, structure in enumerate(train):
        expected_predicted = nep_reduced6_to_ase_voigt6(raw[i, :6])
        expected_target = nep_reduced6_to_ase_voigt6(raw[i, 6:])
        assert np.allclose(structure.info['stress_predicted'], expected_predicted)
        assert np.allclose(structure.info['stress_target'], expected_target)

        df = get_parity_data([structure], 'stress', selection=['xy'], flatten=False)
        assert np.allclose(df['predicted'][0][0], expected_predicted[5])  # ASE's xy index
        assert np.allclose(df['target'][0][0], expected_target[5])


@pytest.mark.parametrize(
    'selection',
    [['xx', 'xy', 'xz', 'yx', 'yy', 'yz', 'zx', 'zy', 'zz']],
)
def test_get_parity_data_bec_components(TenPbTeWithInfo, selection):
    """Extracts parity data for BEC, selecting each of its 9 raw components.
    BEC is not symmetric, so it has its own index scheme (BEC_FULL9_ORDER),
    distinct from the reduced-6 scheme used by virial/stress/polarizability
    (previously, BEC selection incorrectly reused that reduced-6 mapping)."""
    from calorine.nep.tensor_conventions import BEC_FULL9_ORDER

    df = get_parity_data(
        structures=TenPbTeWithInfo, property='bec', selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert np.shape(df['target'][i])[-1] == len(selection)
        for j, select in enumerate(selection):
            index = BEC_FULL9_ORDER.index(select)
            expected_target = structure.arrays['bec_target'][:, index]
            expected_predicted = structure.arrays['bec_predicted'][:, index]
            assert np.all(df['target'][i][..., j] == expected_target)
            assert np.all(df['predicted'][i][..., j] == expected_predicted)


@pytest.mark.parametrize(
    'property, selection',
    [('polarizability', ['x', 'y', 'z']), ('polarizability', ['xx', 'yy', 'zz'])],
)
def test_get_parity_data_polarizability_components(
    TenPbTeWithInfo, property, selection
):
    """Extracts parity data from a list of structures, selecting properties on the diagonal."""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert len(df['target'][i]) == len(selection)
        assert len(df['target'][i]) == len(df['predicted'][i])
        for j, select in enumerate(selection):
            expected_target = structure.info[f'{property}_target'][sel2idx(select)]
            expected_predicted = structure.info[f'{property}_predicted'][
                sel2idx(select)
            ]
            assert np.all(df['target'][i][j] == expected_target)
            assert np.all(df['predicted'][i][j] == expected_predicted)


@pytest.mark.parametrize(
    'property, selection',
    [('dipole', ['x', 'y', 'z']), ('dipole', ['xx', 'yy', 'zz'])],
)
def test_get_parity_data_dipole_components(TenPbTeWithInfo, property, selection):
    """Extracts parity data from a list of structures, selecting properties on the diagonal."""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert len(df['target'][i]) == len(selection)
        assert len(df['target'][i]) == len(df['predicted'][i])
        for j, select in enumerate(selection):
            expected_target = structure.info[f'{property}_target'][sel2idx(select)]
            expected_predicted = structure.info[f'{property}_predicted'][
                sel2idx(select)
            ]
            assert np.all(df['target'][i][j] == expected_target)
            assert np.all(df['predicted'][i][j] == expected_predicted)


@pytest.mark.parametrize(
    'property, selection',
    [('force', ['norm']),
     ('atomic_v', ['norm']),
     ('virial', ['norm']),
     ('stress', ['norm']),
     ('dipole', ['norm'])],
)
def test_get_parity_data_norm(TenPbTeWithInfo, property, selection):
    """Extracts parity data from a list of structures, calculating the absolute value"""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert np.shape(df['target'][i])[-1] == len(selection)
        assert np.shape(df['target'][i]) == np.shape(df['predicted'][i])
        for j, _ in enumerate(selection):
            if property == 'force':
                expected_target = np.linalg.norm(
                    structure.arrays[f'{property}_target'], axis=1
                )
                expected_predicted = np.linalg.norm(
                    structure.arrays[f'{property}_predicted'], axis=1
                )
            elif property == 'atomic_v':
                # TenPbTeWithInfo's atomic_v is a 6-component (polarizability-like) array
                expected_target = np.linalg.norm(
                    voigt_6_to_full_3x3_stress(structure.arrays[f'{property}_target']),
                    axis=(1, 2),
                )
                expected_predicted = np.linalg.norm(
                    voigt_6_to_full_3x3_stress(structure.arrays[f'{property}_predicted']),
                    axis=(1, 2),
                )
            elif property in ('virial', 'stress'):
                expected_target = np.linalg.norm(
                    voigt_6_to_full_3x3_stress(structure.info[f'{property}_target'])
                )
                expected_predicted = np.linalg.norm(
                    voigt_6_to_full_3x3_stress(structure.info[f'{property}_predicted'])
                )
            elif property in ('dipole'):
                expected_target = np.linalg.norm(structure.info[f'{property}_target'])
                expected_predicted = np.linalg.norm(structure.info[f'{property}_predicted'])
            assert np.allclose(df['target'][i][..., j], expected_target)
            assert np.allclose(df['predicted'][i][..., j], expected_predicted)


@pytest.mark.parametrize(
    'property, selection',
    [('polarizability', ['norm'])],
)
def test_get_parity_data_norm_failure(TenPbTeWithInfo, property, selection):
    """Make sure error is raised when trying to calculate
    the absolute value for scalar properties."""
    with pytest.raises(ValueError) as e:
        _ = get_parity_data(
            structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False)
    assert f'Cannot handle selection=`norm` with property=`{property}`' in str(e)


def test_get_parity_data_norm_atomic_v_dipole(PbTe):
    """atomic_v norm for a 3-component (dipole-like) array is a plain vector norm."""
    atoms = PbTe.copy()
    v_target = np.array([[1., 2., 3.], [4., 5., 6.]])
    v_predicted = np.array([[1., 0., 0.], [0., 3., 4.]])
    atoms.new_array('atomic_v_target', v_target)
    atoms.new_array('atomic_v_predicted', v_predicted)

    df = get_parity_data(
        structures=[atoms], property='atomic_v', selection=['norm'], flatten=False
    )
    assert np.allclose(df['target'][0][:, 0], np.linalg.norm(v_target, axis=1))
    assert np.allclose(df['predicted'][0][:, 0], np.linalg.norm(v_predicted, axis=1))


def test_get_parity_data_norm_atomic_v_polarizability(PbTe):
    """atomic_v norm for a 6-component (polarizability-like) array must expand to the
    full symmetric 3x3 tensor before taking the Frobenius norm, not treat the raw
    reduced-Voigt components as a flat vector."""
    atoms = PbTe.copy()
    v = np.array([[1., 2., 3., 4., 5., 6.], [0., 0., 0., 1., 0., 0.]])
    atoms.new_array('atomic_v_target', v)
    atoms.new_array('atomic_v_predicted', v)

    df = get_parity_data(
        structures=[atoms], property='atomic_v', selection=['norm'], flatten=False
    )
    correct = np.linalg.norm(voigt_6_to_full_3x3_stress(v), axis=(1, 2))
    naive = np.linalg.norm(v, axis=1)
    assert not np.allclose(correct, naive)
    assert np.allclose(df['target'][0][:, 0], correct)
    assert np.allclose(df['predicted'][0][:, 0], correct)


def test_get_parity_data_norm_atomic_v_invalid_size(PbTe):
    """atomic_v norm raises ValueError for component counts other than 3 or 6."""
    atoms = PbTe.copy()
    v = np.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])
    atoms.new_array('atomic_v_target', v)
    atoms.new_array('atomic_v_predicted', v)

    with pytest.raises(ValueError) as e:
        get_parity_data(structures=[atoms], property='atomic_v', selection=['norm'],
                        flatten=False)
    assert '`atomic_v_predicted` has shape (2, 4)' in str(e)


@pytest.mark.parametrize('property, selection', [('stress', ['pressure'])])
def test_get_parity_data_pressure(TenPbTeWithInfo, property, selection):
    """Extracts parity data from a list of structures, calculating the pressure"""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=False
    )
    for i, structure in enumerate(TenPbTeWithInfo):
        assert len(df['target'][i]) == len(selection)
        assert len(df['target'][i]) == len(df['predicted'][i])
        for j, _ in enumerate(selection):
            expected_target = np.sum(structure.info[f'{property}_target'][:3]) / 3
            expected_predicted = np.sum(structure.info[f'{property}_predicted'][:3]) / 3
            assert np.all(df['target'][i][j] == expected_target)
            assert np.all(df['predicted'][i][j] == expected_predicted)


def test_get_parity_data_pressure_of_compressed_cell():
    """The pressure of a compressed cell is positive and equals the ASE pressure,
    with the stress stored as read_structures stores it, the negative of the ASE
    stress in GPa."""
    from ase.calculators.emt import EMT
    from ase.units import GPa
    structure = bulk('Cu', 'fcc', a=3.4, cubic=True)
    structure.calc = EMT()
    ase_pressure = -np.trace(structure.get_stress(voigt=False)) / 3 / GPa
    assert ase_pressure > 0
    stress = -structure.get_stress() / GPa
    structure.calc = None
    structure.info['stress_target'] = stress
    structure.info['stress_predicted'] = stress
    df = get_parity_data([structure], 'stress', selection=['pressure'])
    assert np.isclose(df['target'][0], ase_pressure)
    assert np.isclose(df['predicted'][0], ase_pressure)


@pytest.mark.parametrize(
    'property, selection, output',
    [
        ('energy', ['x'], 'Selection cannot be applied to scalars.'),
        ('force', ['pressure'], 'Cannot calculate pressure for `force`.'),
        ('force', ['xy'], 'Selection `xy` is not compatible with property `force`.'),
        ('virial', ['zy'], 'Selection `zy` is not allowed.'),
        ('force', ['yz'], 'Selection `yz` is not compatible with property `force`.'),
        ('bec', ['norm'], 'Cannot handle selection=`norm` with property=`bec`.'),
    ],
)
def test_get_parity_data_invalid_selection(
    TenPbTeWithInfo, property, selection, output
):
    """Tries to extract parity data from structures with an invalid selection"""
    with pytest.raises(ValueError) as e:
        get_parity_data(
            structures=TenPbTeWithInfo, property=property, selection=selection, flatten=True
        )
    assert output in str(e)


@pytest.mark.parametrize(
    'property, output',
    [
        (
            'bounciness',
            '`property` must be one of the following: energy',
        ),
    ],
)
def test_get_parity_data_invalid_property(TenPbTeWithInfo, property, output):
    """Tries to extract parity data from structures with an invalid property"""
    with pytest.raises(ValueError) as e:
        get_parity_data(structures=TenPbTeWithInfo, property=property, flatten=False)
    assert output in str(e)


def test_get_parity_data_missing_info():
    """Raises error when properties are missing from atom info dictionary"""
    n_structures = 10
    structures = []
    for _ in range(n_structures):
        # Test with differently sized structures in the test set
        natoms = np.random.randint(1, 10)
        atoms = Atoms('C' * natoms)
        atoms.info['energy_target'] = 1.0
        structures.append(atoms)
    with pytest.raises(KeyError) as e:
        get_parity_data(structures, property='energy', flatten=True)
    assert 'energy_predicted not available in info field of structure' in str(e)
    with pytest.raises(KeyError) as e:
        get_parity_data(structures, property='force', flatten=True)
    assert 'force_predicted not available in arrays of structure' in str(e)


@pytest.mark.parametrize(
    'property, flatten, columns', [
        ('energy', True, ['predicted', 'target']),
        ('energy', False, ['predicted', 'target']),
        ('force', True, ['predicted', 'target', 'species', 'component']),
        ('force', False, ['predicted', 'target']),
    ]
)
def test_get_parity_data_no_structures(property, flatten, columns):
    """An empty list of structures, as obtained for a missing test.xyz,
    should yield an empty DataFrame carrying the usual columns."""
    parity = get_parity_data([], property=property, flatten=flatten)
    assert len(parity) == 0
    assert list(parity.columns) == columns


@pytest.mark.parametrize(
    'property, count_wo_flatten, count_with_flatten',
    [
        ('energy', 10, 10),
        ('force', 10, 18150),
        ('virial', 10, 60),
        ('bec', 10, 54450),
    ],
)
def test_get_parity_data_flatten(
    property, count_wo_flatten, count_with_flatten, TenPbTeWithInfo
):
    """Checks the option to flatten the data."""
    df_wo_flatten = get_parity_data(
        structures=TenPbTeWithInfo, property=property, flatten=False
    )
    assert len(df_wo_flatten) == count_wo_flatten
    df_with_flatten = get_parity_data(
        structures=TenPbTeWithInfo, property=property, flatten=True
    )
    assert len(df_with_flatten) == count_with_flatten
    assert df_with_flatten['target'].dtype == 'float64'
    assert df_with_flatten['predicted'].dtype == 'float64'


@pytest.mark.parametrize(
    'property, selection',
    [
        ('stress', ['xx', 'yy', 'zz']),
        ('stress', ['yz', 'xz', 'xy']),
        ('virial', ['xx', 'yy', 'zz']),
    ],
)
def test_get_parity_data_flatten_with_selection(property, selection, TenPbTeWithInfo):
    """flatten=True with a partial selection must not raise and must produce a
    component column whose length matches the flattened target/predicted columns."""
    df = get_parity_data(
        structures=TenPbTeWithInfo, property=property, selection=selection, flatten=True
    )
    n_structures = len(TenPbTeWithInfo)
    assert len(df) == n_structures * len(selection)
    assert len(df['target']) == len(df['component'])
    assert len(df['predicted']) == len(df['component'])
    assert list(df['component']) == list(selection) * n_structures
    assert df['target'].dtype == 'float64'
    assert df['predicted'].dtype == 'float64'


@pytest.mark.parametrize(
    'property, selection',
    [
        ('force', ['x']),
        ('force', ['x', 'y', 'z']),
        ('force', ['z', 'norm']),
        ('bec', ['xy', 'yx']),
    ],
)
def test_get_parity_data_flatten_per_atom_selection(property, selection):
    """flatten=True with a selection of a per-atom property must interleave the
    components atom by atom, as the species and component columns do, also for
    structures with different numbers of atoms."""
    structures = [
        bulk('NaCl', 'rocksalt', a=5.64, cubic=True),
        bulk('MgO', 'rocksalt', a=4.21, cubic=True).repeat(2),
    ]
    size = 3 if property == 'force' else 9
    mapping = {'x': 0, 'y': 1, 'z': 2, 'xy': 1, 'yx': 3}
    expected = {'target': [], 'predicted': [], 'species': [], 'component': []}
    for structure in structures:
        # component c of atom i holds 100 * i + c in the target
        # and the negative of that in the prediction
        values = {'target': 100.0 * np.arange(len(structure))[:, None] + np.arange(size)}
        values['predicted'] = -values['target']
        for stype in ['target', 'predicted']:
            structure.arrays[f'{property}_{stype}'] = values[stype]
        for i, symbol in enumerate(structure.symbols):
            for select in selection:
                for stype in ['target', 'predicted']:
                    if select == 'norm':
                        expected[stype].append(np.linalg.norm(values[stype][i]))
                    else:
                        expected[stype].append(values[stype][i, mapping[select]])
                expected['species'].append(symbol)
                expected['component'].append(select)

    df = get_parity_data(structures, property, selection=selection, flatten=True)
    assert np.allclose(df['target'], expected['target'])
    assert np.allclose(df['predicted'], expected['predicted'])
    assert list(df['species']) == expected['species']
    assert list(df['component']) == expected['component']


@pytest.mark.parametrize(
    'property, n_components, labels',
    [
        ('force', 3, ['x', 'y', 'z']),
        ('atomic_v', 3, ['x', 'y', 'z']),
        ('atomic_v', 6, ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']),
        ('bec', 9, ['xx', 'xy', 'xz', 'yx', 'yy', 'yz', 'zx', 'zy', 'zz']),
        ('dipole', 3, ['x', 'y', 'z']),
        ('virial', 6, ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']),
        ('polarizability', 6, ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']),
    ],
)
def test_get_parity_data_flatten_default_labels(property, n_components, labels):
    """flatten=True without a selection labels each value with the component it holds."""
    structures = [
        bulk('NaCl', 'rocksalt', a=5.64, cubic=True),
        bulk('MgO', 'rocksalt', a=4.21, cubic=True).repeat(2),
    ]
    for structure in structures:
        # component c holds 100 * i + c, with i the atom index for a per-atom property
        if property in ['force', 'atomic_v', 'bec']:
            values = 100.0 * np.arange(len(structure))[:, None] + np.arange(n_components)
            container = structure.arrays
        else:
            values = np.arange(n_components, dtype=float)
            container = structure.info
        container[f'{property}_target'] = values
        container[f'{property}_predicted'] = -values

    df = get_parity_data(structures, property, flatten=True)
    assert len(df) > 0
    assert np.array_equal(df['predicted'], -df['target'])
    assert list(df['component']) == [labels[int(value) % 100] for value in df['target']]
    if property in ['force', 'bec']:
        expected_species = [symbol for structure in structures
                            for symbol in structure.symbols for _ in range(n_components)]
        assert list(df['species']) == expected_species


def test_get_parity_data_selection_as_string(TenPbTeWithInfo):
    """A selection given as a string instead of a list raises a TypeError."""
    with pytest.raises(TypeError, match='`selection` must be a list'):
        get_parity_data(TenPbTeWithInfo, 'virial', selection='xy')


@pytest.mark.parametrize('property', ['force', 'bec', 'atomic_v'])
def test_get_parity_data_per_atom_selection_without_flatten(TenPbTeWithInfo, property):
    """flatten=False with a selection of a per-atom property returns one row per atom
    and one column per selected component, as without a selection."""
    for structure in TenPbTeWithInfo:
        structure.arrays[f'{property}_predicted'] = -structure.arrays[f'{property}_target']
    selection = ['xx', 'yy'] if property in ['bec', 'atomic_v'] else ['z', 'x']
    indices = {'force': [2, 0], 'bec': [0, 4], 'atomic_v': [0, 1]}[property]
    df = get_parity_data(TenPbTeWithInfo, property, selection=selection, flatten=False)
    df_all = get_parity_data(TenPbTeWithInfo, property, flatten=False)
    for i, structure in enumerate(TenPbTeWithInfo):
        for stype in ['target', 'predicted']:
            stored = structure.arrays[f'{property}_{stype}']
            assert np.array_equal(df[stype][i], stored[:, indices])
            assert np.array_equal(df_all[stype][i], stored)


@pytest.mark.parametrize(
    'property, values, expected',
    [
        ('force', np.zeros((2, 4)), '(n_atoms, 3)'),
        ('atomic_v', np.zeros((2, 4)), '(n_atoms, 3) or (n_atoms, 6)'),
        ('bec', np.zeros((2, 3, 3)), '(n_atoms, 9)'),
        ('stress', np.zeros((3, 3)), '(6,)'),
        ('dipole', np.array(1.0), '(3,)'),
    ],
)
def test_get_parity_data_unexpected_shape(PbTe, property, values, expected):
    """An array of a shape the property does not have raises a ValueError naming both."""
    container = PbTe.arrays if property in ['force', 'atomic_v', 'bec'] else PbTe.info
    container[f'{property}_target'] = values
    container[f'{property}_predicted'] = values
    for selection in [None, ['norm']]:
        with pytest.raises(ValueError, match=f'`{property}_predicted` has shape') as e:
            get_parity_data([PbTe], property, selection=selection)
        assert expected in str(e.value)


@pytest.mark.parametrize('selection', [[], np.array(['z', 'x']), ('z', 'x')])
def test_get_parity_data_selection_types(TenPbTeWithInfo, selection):
    """An empty selection returns all components, and an array or a tuple of labels
    acts as the list of the same labels."""
    expected_selection = list(selection) or None
    for property in ['force', 'stress']:
        for flatten in [True, False]:
            df = get_parity_data(TenPbTeWithInfo, property, selection=selection,
                                 flatten=flatten)
            expected = get_parity_data(TenPbTeWithInfo, property,
                                       selection=expected_selection, flatten=flatten)
            assert list(df.columns) == list(expected.columns)
            for column in df.columns:
                assert all(np.array_equal(a, b) for a, b in zip(df[column], expected[column]))


def write_mock_nep_files(fname, data):
    with open(fname, 'w') as fd:
        data = np.array(data)
        for row in data.reshape((-1, data.shape[-1])):
            fd.write(' '.join([f'{q:8.5f}' for q in row]) + '\n')


def get_mock_structure(**results):
    structure = bulk('ZnS', crystalstructure='wurtzite', a=3.2, c=5.1)
    structure.rattle(stdev=0.01)
    calc = SinglePointCalculator(
        structure,
        energy=np.random.random(),
        forces=np.random.random(size=(len(structure), 3)),
        stress=np.random.random(size=(6)),
    )
    if results:
        for key, val in results.items():
            calc.results[key] = np.array(val, float)
    structure.calc = calc
    return structure


def set_up_output_for_testing(reference_structures, model_type, charge_mode, tmpdir):
    # set up mock nep input file
    p = tmpdir.join('nep.in')
    p.write(f'model_type {model_type}\n')
    if charge_mode > 0:
        p.write(f'charge_mode {charge_mode}\n')

    # generate reference data
    for stype in reference_structures:
        for k, structure in enumerate(reference_structures[stype]):
            data = structure.info
            data['name'] = f'{stype}_k{k}'
            if model_type in (0, 3):
                data['energy_target'] = [structure.get_potential_energy()]
                data['force_target'] = structure.get_forces()
                data['virial_target'] = \
                    structure.get_stress() * structure.get_volume() / len(structure)
                data['stress_target'] = structure.get_stress()
                if charge_mode > 0:
                    data['charge_target'] = np.random.random(size=(len(structure), 1))
                    if k == 0:
                        # No BEC target data, so GPUMD writes zeros in bec_*.out
                        becs = np.zeros((len(structure), 9))
                    else:
                        becs = np.random.random(size=(len(structure), 9))
                        # Presence of 'bec' in arrays signals BEC target data is available
                        structure.arrays['bec'] = becs
                    data['bec_target'] = becs  # used only for generating bec_*.out
            elif model_type == 1:
                data['dipole_target'] = np.random.random(size=(3))
            elif model_type == 2:
                data['polarizability_target'] = np.random.random(size=(6))
            data.update({k.replace('target', 'predicted'): v
                         for k, v in data.items() if k.endswith('_target')})
            for key in data:
                if key.endswith('_predicted'):
                    target = data[key.replace('predicted', 'target')]
                    data[key] = target + 0.01 * np.random.random(size=np.array(target).shape)
            if 'charge_target' in data:
                del data['charge_target']

    # compile reference data for writing
    reference_data = {}
    for stype, structures in reference_structures.items():
        reference_data[stype] = {}
        data = reference_data[stype]
        for structure in structures:
            for key, target in structure.info.items():
                if key.endswith('_predicted'):
                    prop = key.replace('_predicted', '')
                    if prop not in data:
                        data[prop] = {}
                    data[prop]['predicted'] = \
                        data[prop].get('predicted', []) + [structure.info[key]]
                    newkey = key.replace('predicted', 'target')
                    if newkey in structure.info:
                        data[prop]['target'] = \
                            data[prop].get('target', []) + [structure.info[newkey]]

    # prepare files for testing
    for stype, structures in reference_structures.items():
        if len(structures) > 0:
            write_structures(tmpdir.join(f'{stype}.xyz'), structures)
        for prop, vals in reference_data[stype].items():
            outfile = f'{prop}_{stype}.out'
            if 'target' in vals:
                data = np.concatenate([vals['predicted'], vals['target']], axis=-1)
            else:
                data = np.array(vals['predicted'])
            write_mock_nep_files(tmpdir.join(outfile), data)

    return reference_structures


@pytest.mark.parametrize(
    'model_type,charge_mode',
    [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3), (4, 0)]
)
def test_read_structures_potential(tmpdir, model_type, charge_mode):
    """Read output from NEP training."""

    # set up mock structures and output for testing
    reference_structures = dict(
        train=[get_mock_structure() for _ in range(7)],
        test=[get_mock_structure() for _ in range(5)]
    )
    set_up_output_for_testing(reference_structures, model_type, charge_mode, tmpdir)

    # check that we fail for non-supported model types
    if model_type > 3:
        with pytest.raises(ValueError) as e:
            _ = read_structures(tmpdir)
        assert 'Unknown model_type' in str(e)
        return

    # check that we fail for non-supported charge modes
    if charge_mode > 2:
        with pytest.raises(ValueError) as e:
            _ = read_structures(tmpdir)
        assert 'Unknown charge_mode' in str(e)
        return

    # read structures from file
    res = read_structures(tmpdir)
    structures_from_file = dict(train=res[0], test=res[1])

    # check that content read from file agrees with reference data generated above
    for stype, structures in reference_structures.items():
        assert len(structures_from_file[stype]) == len(structures)
        for s_ref in structures:
            ss_read = [s for s in structures_from_file[stype]
                       if s.info['name'] == s_ref.info['name']]
            assert len(ss_read) == 1
            s_read = ss_read[0]
            for key, val_ref in s_ref.info.items():
                if key.endswith('_target') or key.endswith('_predicted'):
                    if key in ('bec_target', 'bec_predicted'):
                        continue  # checked separately below via s_read.arrays
                    prop = key.rsplit('_', 1)[0]
                    if prop in ('virial', 'stress', 'polarizability'):
                        # read_structures() converts these from `nep`'s
                        # native reduced-6 order to ASE-Voigt order.
                        val_ref = nep_reduced6_to_ase_voigt6(val_ref)
                    assert np.allclose(val_ref, s_read.info[key], atol=1e-5)
            if 'bec_target' in s_read.arrays:
                if 'bec' not in s_ref.arrays:
                    assert np.isnan(s_read.arrays['bec_target']).all()
                    assert np.isnan(s_read.arrays['bec_predicted']).all()
                else:
                    assert np.allclose(s_ref.info['bec_target'],
                                       s_read.arrays['bec_target'], atol=1e-5)
                    assert np.allclose(s_ref.info['bec_predicted'],
                                       s_read.arrays['bec_predicted'], atol=1e-5)


@pytest.mark.parametrize('model_name, model_type, charge_mode', [
    ('nep', 0, 0),
    ('nep_temperature', 3, 0),
    ('nep_dipole', 1, 0),
    ('nep_polarizability', 2, 0),
    ('qnep1', 0, 1),
    ('qnep2', 0, 2),
])
def test_read_structures_with_model_keyword(tmpdir, model_name, model_type, charge_mode):
    """The files to read follow from the keyword model of nep.in."""
    reference_structures = dict(train=[get_mock_structure() for _ in range(3)], test=[])
    set_up_output_for_testing(reference_structures, model_type, charge_mode, tmpdir)
    tmpdir.join('nep.in').write(f'model {model_name}\n')
    train, _ = read_structures(tmpdir)
    if model_type == 1:
        assert 'dipole_predicted' in train[0].info
    elif model_type == 2:
        assert 'polarizability_predicted' in train[0].info
    else:
        assert 'energy_predicted' in train[0].info
        assert ('charge_predicted' in train[0].arrays) == (charge_mode > 0)


def test_read_structures_unsupported_model_raises(tmpdir):
    """A model whose output read_structures does not know is refused."""
    tmpdir.join('nep.in').write('model nep_spin\n')
    with pytest.raises(ValueError, match='read_structures does not support model nep_spin'):
        read_structures(tmpdir)


# --- read_structures
def test_read_structures_virials_3v7():
    """Read virials for GPUMD v3.7+"""
    folder = './tests/example_files/nep/v3.7'
    train, test = read_structures(folder)
    assert len(train) == 2
    assert len(test) == 1

    virials_train = np.loadtxt(f'{folder}/virial_train.out').reshape((-1, 12))
    virials_test = np.loadtxt(f'{folder}/virial_test.out').reshape((-1, 12))
    total = train + test
    virials = np.concatenate((virials_train, virials_test), axis=0)
    for i, structure in enumerate(total):
        assert structure.info['energy_predicted'] is not None
        assert structure.info['energy_target'] is not None
        assert structure.arrays['force_predicted'].shape == (2, 3)
        assert structure.arrays['force_target'].shape == (2, 3)
        assert structure.info['virial_predicted'].shape == (6,)
        assert structure.info['virial_target'].shape == (6,)
        assert structure.info['stress_predicted'].shape == (6,)
        assert structure.info['stress_target'].shape == (6,)
        # read_structures() converts virial/stress from `nep`'s native
        # reduced-6 order to ASE-Voigt order, so the raw file columns must
        # be permuted the same way before comparing.
        assert np.allclose(
            structure.info['virial_predicted'], nep_reduced6_to_ase_voigt6(virials[i, :6])
        )
        assert np.allclose(
            structure.info['virial_target'], nep_reduced6_to_ase_voigt6(virials[i, 6:])
        )


def test_read_structures_atomic_v_mode_2():
    """Read atomic polarizability"""
    folder = './tests/example_files/atomic_polarizability'
    train, test = read_structures(folder)
    assert len(train) == 2
    assert len(test) == 1

    apol_train = np.loadtxt(f'{folder}/polarizability_train.out').reshape((-1, 12))
    apol_test = np.loadtxt(f'{folder}/polarizability_test.out').reshape((-1, 12))
    total = train + test
    apol = np.concatenate((apol_train, apol_test), axis=0)
    for i, structure in enumerate(total):
        assert structure.arrays['atomic_v_predicted'].shape == (2, 6)
        assert structure.arrays['atomic_v_target'].shape == (2, 6)
    # read_structures() converts per-atom polarizability from `nep`'s
    # native reduced-6 order to ASE-Voigt order, same as global polarizability.
    assert np.allclose(
        train[0].arrays['atomic_v_predicted'][0], nep_reduced6_to_ase_voigt6(apol[0, :6])
    )
    assert np.allclose(
        test[0].arrays['atomic_v_target'][0], nep_reduced6_to_ase_voigt6(apol[i, 6:])
    )


def test_read_structures_atomic_v_mode_1():
    """Read atomic dipole"""
    folder = './tests/example_files/atomic_dipole'
    train, test = read_structures(folder)
    assert len(train) == 2
    assert len(test) == 1

    adip_train = np.loadtxt(f'{folder}/dipole_train.out').reshape((-1, 6))
    adip_test = np.loadtxt(f'{folder}/dipole_test.out').reshape((-1, 6))
    total = train + test
    adip = np.concatenate((adip_train, adip_test), axis=0)
    for i, structure in enumerate(total):
        assert structure.arrays['atomic_v_predicted'].shape == (2, 3)
        assert structure.arrays['atomic_v_target'].shape == (2, 3)
    assert np.allclose(train[0].arrays['atomic_v_predicted'][0], adip[0, :3])
    assert np.allclose(test[0].arrays['atomic_v_target'][0], adip[i, 3:])


def test_read_structures_temperature():
    """Read the output of a temperature model"""
    folder = './tests/example_files/temperature'
    train, test = read_structures(folder)
    assert [s.info['temperature'] for s in train] == [300, 600, 900, 1200, 1500, 1800]
    assert [s.info['temperature'] for s in test] == [450, 1050]

    for stype, structures in [('train', train), ('test', test)]:
        energy = np.loadtxt(f'{folder}/energy_{stype}.out')
        force = np.loadtxt(f'{folder}/force_{stype}.out').reshape(len(structures), -1, 6)
        virial = np.loadtxt(f'{folder}/virial_{stype}.out')
        stress = np.loadtxt(f'{folder}/stress_{stype}.out')
        for k, s in enumerate(structures):
            assert np.allclose(s.info['energy_predicted'], energy[k, :1])
            assert np.allclose(s.info['energy_target'], energy[k, 1:])
            assert np.allclose(s.arrays['force_predicted'], force[k, :, :3])
            assert np.allclose(s.arrays['force_target'], force[k, :, 3:])
            for sname, data in [('virial', virial), ('stress', stress)]:
                assert np.allclose(s.info[f'{sname}_predicted'],
                                   nep_reduced6_to_ase_voigt6(data[k, :6]))
                assert np.allclose(s.info[f'{sname}_target'],
                                   nep_reduced6_to_ase_voigt6(data[k, 6:]))


def test_read_structures_virials_invalid_virial_shape(tmp_path):
    folder = './tests/example_files/nep/v3.7'
    for file in Path(folder).glob('*'):
        destination = tmp_path / file.name
        shutil.copy(file, destination)

    # Modify virial_train.out
    with open(tmp_path / 'virial_train.out', 'w') as f:
        f.write('0 1 2 3 4 5\n')

    with pytest.raises(ValueError) as e:
        read_structures(tmp_path)
    assert 'virial_train.out has unexpected shape' in str(e)


def test_read_structures_malformed_file(tmp_path):
    """File has wrong number of columns."""
    folder = './tests/example_files/nep/v3.7'
    for file in Path(folder).glob('*'):
        destination = tmp_path / file.name
        shutil.copy(file, destination)

    # Overwrite energy_train.out
    p = tmp_path / 'energy_train.out'
    p.write_text('1 2 3')  # should have 2, 6 or 12 columns
    with pytest.raises(ValueError) as e:
        read_structures(tmp_path)
    assert 'Incorrect number of columns' in str(e)
    assert f'{str(p)}' in str(e)


def test_read_structures_missing_directory():
    with pytest.raises(FileNotFoundError) as e:
        read_structures('/lmao')
    assert 'Directory /lmao does not exist' in str(e)


@pytest.mark.parametrize(
    'ntrain,ntest', [(7, 0), (0, 4), (0, 0)]
)
def test_read_structures_missing_train_or_test(tmpdir, ntrain, ntest):
    """Should still be able to read the other file, and warn for a missing train.xyz only"""

    # set up mock structures and output for testing
    reference_structures = dict(
        train=[get_mock_structure() for _ in range(ntrain)],
        test=[get_mock_structure() for _ in range(ntest)]
    )
    set_up_output_for_testing(reference_structures, 0, 0, tmpdir)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        train, test = read_structures(tmpdir)
    messages = get_warning_messages(record)
    if (ntrain, ntest) == (7, 0):
        assert messages == []
        assert len(train) == 7
        assert len(test) == 0
    elif (ntrain, ntest) == (0, 4):
        assert messages == [f'File {tmpdir}/train.xyz not found.']
        assert len(train) == 0
        assert len(test) == 4
    else:
        assert messages == [f'File {tmpdir}/train.xyz not found.']
        assert len(train) == 0
        assert len(test) == 0


@pytest.mark.parametrize(
    'model_type,charge_mode,sname,mandatory', [
        (0, 0, 'energy', True),
        (0, 1, 'energy', True),
        (0, 1, 'charge', True),
        (0, 1, 'bec', False),
        (0, 1, 'charge', True),
        (0, 2, 'force', True),
        (1, 0, 'dipole', True),
        (2, 0, 'polarizability', True),
    ]
)
def test_read_structures_missing_nep_data(tmpdir, model_type, charge_mode, sname, mandatory):
    """Check error is raised if an output file is missing."""

    # set up mock structures and output for testing
    reference_structures = dict(
        train=[get_mock_structure() for _ in range(5)],
        test=[get_mock_structure() for _ in range(2)]
    )

    for stype in ['train', 'test']:
        set_up_output_for_testing(reference_structures, model_type, charge_mode, tmpdir)
        fname = f'{sname}_{stype}.out'
        f = tmpdir.join(fname)
        f.remove()
        if mandatory:
            with pytest.raises(FileNotFoundError) as e:
                _ = read_structures(tmpdir)
            assert f'File {tmpdir}/{fname} does not exist' in str(e)
        else:
            # Ensure not throws if file is not mandatory
            _ = read_structures(tmpdir)


@pytest.mark.parametrize(
    'model_type,charge_mode,sname', [
        (0, 0, 'energy'),
        (0, 0, 'force'),
        (0, 1, 'stress'),
        (0, 1, 'bec'),
        (1, 0, 'dipole'),
        (2, 0, 'polarizability'),
        (0, 1, 'charge'),
    ]
)
def test_read_structures_malformed_nep_files(tmpdir, model_type, charge_mode, sname):
    """Check error is raised if an output file is missing."""

    # set up mock structures and output for testing
    reference_structures = dict(
        train=[get_mock_structure() for _ in range(5)],
        test=[get_mock_structure() for _ in range(3)]
    )

    for stype in ['train', 'test']:
        set_up_output_for_testing(reference_structures, model_type, charge_mode, tmpdir)
        fname = f'{sname}_{stype}.out'
        f = tmpdir.join(fname)
        data = np.loadtxt(f)

        if len(data.shape) == 1:
            data_ = np.concatenate([data, data]).reshape((-1, 2))
        else:
            data_ = np.concatenate([data, data[:, :1]], axis=1)  # add column
        np.savetxt(f, data_)
        with pytest.raises(ValueError) as e:
            _ = read_structures(tmpdir)
        if len(data.shape) == 1:
            assert 'Predicted data in' in str(e)
            assert 'has unexpected shape' in str(e)
        else:
            assert f'Incorrect number of columns in {tmpdir}/{fname}' in str(e)

        data_ = data[1:]  # remove first row
        np.savetxt(f, data_)
        with pytest.raises(ValueError) as e:
            _ = read_structures(tmpdir)
        assert 'Number of' in str(e)
        assert fname in str(e)
        assert 'inconsistent' in str(e)


def test_write_nepfile_string_value(tmp_path):
    p = tmp_path / 'nep.in'
    params = {'save_potential': '5000 0 0'}
    write_nepfile(str(p), params)
    result = read_nepfile(str(p))
    assert result['save_potential'] == '5000 0 0'


def test_write_nepfile_accepts_arbitrary_filename(tmp_path):
    p = tmp_path / 'nep_stage2.in'
    params = {'save_potential': '5000 0 0'}
    write_nepfile(str(p), params)
    result = read_nepfile(str(p))
    assert result == params


def test_write_nepfile_missing_parent_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_nepfile(str(tmp_path / 'absent' / 'nep.in'), {'generation': 100})


def test_read_write_nepfile_int_vs_float_list_formatting(tmp_path):
    """n_max/l_max/basis_size/charge_mode round-trip as ints; cutoff/type_weight as floats."""
    p = tmp_path / 'nep.in'
    p.write_text(
        'n_max  8 6\n'
        'l_max  4\n'
        'basis_size  8 8\n'
        'charge_mode  1 1\n'
        'cutoff  8 4\n'
        'type_weight  1.5 2.5\n'
    )
    settings = read_nepfile(str(p))
    assert settings['n_max'] == [8, 6]
    assert settings['l_max'] == [4]
    assert settings['basis_size'] == [8, 8]
    assert settings['charge_mode'] == [1, 1]
    assert settings['cutoff'] == [8.0, 4.0]
    assert settings['type_weight'] == [1.5, 2.5]

    out_dir = tmp_path / 'roundtrip'
    out_dir.mkdir()
    write_nepfile(str(out_dir / 'nep.in'), settings)
    text = (out_dir / 'nep.in').read_text()
    assert 'n_max  8 6\n' in text
    assert 'l_max  4\n' in text
    assert 'basis_size  8 8\n' in text
    assert 'charge_mode  1 1\n' in text
    assert 'cutoff  8.0 4.0\n' in text
    assert 'type_weight  1.5 2.5\n' in text
