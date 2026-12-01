import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read

from calorine.calculators import CPUNEP
from calorine.nep import (
    get_descriptors,
    get_dipole,
    get_polarizability,
    get_potential_forces_and_virials,
    read_model,
    read_nepfile,
    write_nepfile,
)
from calorine.nep.model import (
    _get_nep_contents,
    _get_restart_contents,
    _number_of_network_inputs,
    _number_of_network_passes,
    _number_of_output_biases,
    _parse_nep_version,
    _read_format_1_records,
    _restart_leaf_for,
    _restart_leaves,
    _same_nepfile_value,
)

from warning_utils import get_warning_messages


def _format_1_file(nep_file):
    """Returns the copy in format 1 of a file of tests/nep_models/, which the converter of GPUMD
    wrote."""
    return f'tests/nep_models/format_1/{Path(nep_file).name}'


def _format_1_parameters(nep_file):
    """Returns the values of the block parameters of a file in format 1."""
    header, values = _get_nep_contents(str(nep_file))
    return values[:header['block_sizes']['parameters']]


def _assert_same_records(written, expected):
    """Asserts that two files in format 1 hold the same species, fields and blocks.

    Numbers are compared by value, since the converter of GPUMD keeps the digits of the legacy
    file, and l_max is padded with the flags that may be left out.
    """
    types, fields, blocks = _read_format_1_records(str(written))
    expected_types, expected_fields, expected_blocks = _read_format_1_records(str(expected))
    assert types == expected_types
    for record in (fields, expected_fields):
        record['l_max'] = record['l_max'] + ['0'] * (7 - len(record['l_max']))
    assert fields.keys() == expected_fields.keys()
    for name, values in fields.items():
        if name == 'model':
            assert values == expected_fields[name]
        else:
            assert list(map(float, values)) == list(map(float, expected_fields[name])), name
    assert blocks == expected_blocks


def test_read_potential_zbl_typewise_cutoff_factor():
    """Reads a NEP4 nep.txt file with a typewise cutoff factor on the zbl line"""
    potential = read_model('tests/nep_models/nep4_zbl_typewise_cutoff_factor.txt')
    assert potential.zbl == (0.75, 1.5)
    assert potential.zbl_typewise_cutoff_factor == 0.7

    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        rewritten = read_model(tmp.name)
    assert rewritten.zbl == (0.75, 1.5)
    assert rewritten.zbl_typewise_cutoff_factor == 0.7


FLEXIBLE_ZBL_FILE = 'tests/nep_models/nep4_zbl_flexible_CH.txt'
# the fixture is nep4_v3.8_CH_zbl.txt with `zbl 0 0` and a table with distinct cutoffs per pair
_FLEXIBLE_ZBL_CUTOFFS = {('C', 'C'): (1.0, 2.0), ('C', 'H'): (0.8, 1.6), ('H', 'H'): (0.6, 1.2)}


def test_read_flexible_zbl():
    """The table GPUMD appends after q_scaler for a flexible ZBL potential is read by pair."""
    model = read_model(FLEXIBLE_ZBL_FILE)
    reference = read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt')
    assert model.zbl == (0.0, 0.0)
    assert list(model.zbl_parameters) == [('C', 'C'), ('C', 'H'), ('H', 'H')]
    universal = [0.18175, 3.1998, 0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162]
    for pair, cutoffs in _FLEXIBLE_ZBL_CUTOFFS.items():
        assert np.array_equal(model.zbl_parameters[pair], list(cutoffs) + universal)
    # the table is not part of the trained parameters
    assert model.n_parameters == reference.n_parameters
    assert model.q_scaler == reference.q_scaler
    assert reference.zbl_parameters is None


def test_read_flexible_zbl_truncated_table(tmp_path):
    """A table with fewer values than one row per pair is reported."""
    lines = Path(FLEXIBLE_ZBL_FILE).read_text().splitlines()
    filename = tmp_path / 'nep.txt'
    filename.write_text('\n'.join(lines[:-1]) + '\n')
    with pytest.raises(ValueError, match='file may be truncated'):
        read_model(str(filename))


def _three_species_flexible_zbl_file(tmp_path):
    """Writes nep_cm0.txt (Ba, Ti, O) as a flexible ZBL model to tmp_path and returns its name.

    Row k of the table, counted in file order, has an inner cutoff of 0.5 + 0.1 k Å.
    """
    lines = Path('tests/nep_models/nep_cm0.txt').read_text().splitlines()
    assert lines[0].split() == ['nep4', '3', 'Ba', 'Ti', 'O']
    lines[0] = 'nep4_zbl 3 Ba Ti O'
    lines.insert(1, 'zbl 0 0')
    universal = [0.18175, 3.1998, 0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162]
    for k in range(6):
        rc_inner = 0.5 + 0.1 * k
        lines.extend(f'{v:15.7e}' for v in [rc_inner, 2 * rc_inner] + universal)
    filename = tmp_path / 'nep_flexible_zbl_BaTiO.txt'
    filename.write_text('\n'.join(lines) + '\n')
    return str(filename)


def test_read_flexible_zbl_pair_order_three_species(tmp_path):
    """The rows of the table follow the pairs 1-1, 1-2, 1-3, 2-2, 2-3, 3-3."""
    model = read_model(_three_species_flexible_zbl_file(tmp_path))
    expected_pairs = [('Ba', 'Ba'), ('Ba', 'Ti'), ('Ba', 'O'),
                      ('Ti', 'Ti'), ('Ti', 'O'), ('O', 'O')]
    assert list(model.zbl_parameters) == expected_pairs
    for k, pair in enumerate(expected_pairs):
        assert np.isclose(model.zbl_parameters[pair][0], 0.5 + 0.1 * k)


def test_reorder_flexible_zbl_three_species_prediction_invariance(tmp_path):
    """reorder() permutes the table in the order CPUNEP reads it for more than two species."""
    filename = _three_species_flexible_zbl_file(tmp_path)
    structure = Atoms('BaTiO', positions=[[0, 0, 0], [1.3, 0, 0], [0.4, 1.0, 0.3]],
                      cell=[10, 10, 10], pbc=True)
    structure.calc = CPUNEP(filename)
    reference_energy = structure.get_potential_energy()
    for order in (['O', 'Ba', 'Ti'], ['Ti', 'O', 'Ba']):
        read_model(filename).reorder(order).write(str(tmp_path / 'nep.txt'))
        structure.calc = CPUNEP(str(tmp_path / 'nep.txt'))
        assert np.isclose(structure.get_potential_energy(), reference_energy,
                          atol=1e-10, rtol=0)


def test_write_flexible_zbl_without_table_raises(tmp_path):
    """A model with `zbl 0 0` cannot be written without the table GPUMD reads after it."""
    model = read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt')
    model.zbl = [0, 0]
    with pytest.raises(ValueError, match='zbl_parameters'):
        model.write(str(tmp_path / 'nep.txt'))


@pytest.mark.parametrize('change, message', [
    (lambda table: table.pop(('H', 'H')), 'no entry for the pair H-H'),
    (lambda table: table.update({('C', 'H'): np.zeros(11)}), '10 values'),
])
def test_write_invalid_flexible_zbl_table_raises(tmp_path, change, message):
    """An incomplete or malformed table is refused before an existing file is replaced."""
    model = read_model(FLEXIBLE_ZBL_FILE)
    change(model.zbl_parameters)
    filename = tmp_path / 'nep.txt'
    filename.write_text('existing\n')
    with pytest.raises(ValueError, match=message):
        model.write(str(filename))
    assert filename.read_text() == 'existing\n'


def test_write_flexible_zbl_with_list_cutoffs(tmp_path):
    """The table is written whether zbl is held as a tuple or as a list."""
    model = read_model(FLEXIBLE_ZBL_FILE)
    model.write(str(tmp_path / 'tuple.txt'))
    model.zbl = [0.0, 0.0]
    model.write(str(tmp_path / 'nep.txt'))
    assert (tmp_path / 'nep.txt').read_text() == (tmp_path / 'tuple.txt').read_text()
    assert '@ zbl_parameters 30' in (tmp_path / 'nep.txt').read_text().splitlines()


def test_write_nepfile_writes_zblfile(tmp_path):
    """write_nepfile writes zbl.in beside nep.in, one row of ten values per pair, in the order
    nep reads it."""
    model = read_model(FLEXIBLE_ZBL_FILE).reorder(['H', 'C'])
    model.write_nepfile(str(tmp_path / 'nep.in'))
    rows = np.loadtxt(tmp_path / 'zbl.in')
    assert rows.shape == (3, 10)
    for row, pair in zip(rows, [('H', 'H'), ('C', 'H'), ('C', 'C')]):
        assert np.allclose(row[:2], _FLEXIBLE_ZBL_CUTOFFS[pair], rtol=1e-7, atol=0)


def test_write_nepfile_universal_zbl_writes_no_zblfile(tmp_path):
    """nep takes a zbl.in file for a flexible ZBL potential, so none is written otherwise."""
    read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt').write_nepfile(str(tmp_path / 'nep.in'))
    assert not (tmp_path / 'zbl.in').exists()


def test_write_nepfile_invalid_flexible_zbl_table_writes_nothing(tmp_path):
    """An incomplete table is refused before nep.in is written."""
    model = read_model(FLEXIBLE_ZBL_FILE)
    del model.zbl_parameters[('H', 'H')]
    with pytest.raises(ValueError, match='no entry for the pair H-H'):
        model.write_nepfile(str(tmp_path / 'nep.in'))
    assert list(tmp_path.iterdir()) == []


def test_keep_species_flexible_zbl(tmp_path):
    """keep_species() drops the ZBL pairs of the removed species."""
    model = read_model(FLEXIBLE_ZBL_FILE).keep_species(['H'])
    assert list(model.zbl_parameters) == [('H', 'H')]
    assert np.array_equal(model.zbl_parameters[('H', 'H')][:2], _FLEXIBLE_ZBL_CUTOFFS[('H', 'H')])
    model.write(str(tmp_path / 'nep.txt'))
    rewritten = read_model(str(tmp_path / 'nep.txt'))
    assert np.array_equal(rewritten.zbl_parameters[('H', 'H')],
                          model.zbl_parameters[('H', 'H')])


def test_read_potential_nep4_pbte():
    """Reads a NEP4 nep.txt file"""
    potential = read_model('tests/nep_models/nep4_PbTe.txt')
    assert potential.radial_cutoff == 8
    assert potential.angular_cutoff == 4
    assert potential.max_neighbors_radial == 74
    assert potential.max_neighbors_angular == 10
    assert potential.n_max_radial == 4
    assert potential.n_max_angular == 4
    assert potential.l_max_3b == 4
    assert potential.l_max_4b == 2
    assert potential.l_max_5b == 0
    assert potential.has_q_112 == 0
    assert potential.has_q_123 == 0
    assert potential.has_q_233 == 0
    assert potential.has_q_134 == 0
    assert potential.n_basis_radial == 8
    assert potential.n_basis_angular == 8
    assert potential.n_neuron == 30


@pytest.mark.parametrize('charge_mode', [1, 2])
def test_read_model_zbl_charge(tmp_path, charge_mode):
    """read_model reads the charge mode and the ZBL cutoffs of a legacy qNEP header with ZBL."""
    lines = Path(f'tests/nep_models/nep_cm{charge_mode}.txt').read_text().split('\n')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join([f'nep4_zbl_charge{charge_mode} 3 Ba Ti O', 'zbl 1 2'] + lines[1:]))
    model = read_model(p)
    assert model.model_type == 'potential_with_charges'
    assert model.charge_mode == charge_mode
    assert model.zbl == (1.0, 2.0)
    assert not model.vdw


@pytest.mark.parametrize('header_lines', [
    ['nep4_charge3 3 Ba Ti O'],
    ['nep4_zbl_charge3 3 Ba Ti O', 'zbl 1 2'],
    ['nep4_charge0 3 Ba Ti O'],
    ['nep4_charge 3 Ba Ti O'],
    ['nep4_charge01 3 Ba Ti O'],
    ['nep4_charge1_charge3 3 Ba Ti O'],
    ['nep4_dipole_charge1 3 Ba Ti O'],
    ['nep4_zbl_dipole 3 Ba Ti O', 'zbl 1 2'],
])
def test_read_model_rejects_unsupported_model_token(tmp_path, header_lines):
    """read_model accepts the first tokens of the legacy format that GPUMD and the C++ backend
    read, and no others."""
    lines = Path('tests/nep_models/nep_cm1.txt').read_text().split('\n')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(header_lines + lines[1:]))
    token = header_lines[0].split()[0]
    with pytest.raises(ValueError, match=f'{token} is an unsupported NEP model'):
        read_model(p)


@pytest.mark.parametrize('charge_mode', [0, 1, 2])
def test_read_model_charge(charge_mode):
    """Reads a qNEP nep.txt file"""
    potential = read_model(f'tests/nep_models/nep_cm{charge_mode}.txt')
    model_type = 'potential_with_charges' if charge_mode > 0 else 'potential'
    assert potential.model_type == model_type
    assert potential.charge_mode == charge_mode
    assert potential.radial_cutoff == 8
    assert potential.angular_cutoff == 4
    assert potential.max_neighbors_radial == 256
    assert potential.max_neighbors_angular == 44
    assert potential.n_max_radial == 4
    assert potential.n_max_angular == 4
    assert potential.l_max_3b == 4
    assert potential.l_max_4b == 2
    assert potential.l_max_5b == 0
    assert potential.has_q_112 == 0
    assert potential.has_q_123 == 0
    assert potential.has_q_233 == 0
    assert potential.has_q_134 == 0
    assert potential.n_basis_radial == 8
    assert potential.n_basis_angular == 8
    assert potential.n_neuron == 30


@pytest.mark.parametrize(
    'nep_file,expected',
    [
        ('tests/nep_models/nep4_PbTe.txt', None),
        ('tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt', ([8, 6], [4, 3])),
        (
            'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
            ([8, 6], [4, 3]),
        ),
    ],
)
def test_read_potential_typewise_cutoffs(nep_file, expected):
    """
    Reads NEP models with and without typewise cutoffs, both regular and zbl.
    """
    potential = read_model(nep_file)
    if expected is None:
        assert isinstance(potential.radial_cutoff, float)
        assert isinstance(potential.angular_cutoff, float)
    else:
        assert isinstance(potential.radial_cutoff, list)
        assert isinstance(potential.angular_cutoff, list)
        assert np.all(potential.radial_cutoff == expected[0])
        assert np.all(potential.angular_cutoff == expected[1])


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep4_PbTe.txt',
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
    ],
)
def test_potential_read_and_write_case1(nep_file):
    """
    Reads and rewrites a NEP nep.txt file, and verifies that
    the energies are consistent.
    """

    def get_energies(confs, fname):
        energies = []
        for conf in confs:
            conf.calc = CPUNEP(fname)
            energies.append(conf.get_potential_energy())
        return np.array(energies)

    fname = nep_file
    potential = read_model(fname)
    types = potential.types

    confs = []
    for s in types:
        confs.append(bulk(s, crystalstructure='fcc', a=4))
    print(types)
    ref_data = get_energies(confs, fname)

    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
    assert np.allclose(new_data, ref_data)

    # Reorder species, check if predictions are invariant
    # Note that in the case of typewise cutoffs, this also
    # requires flipping the cutoffs
    potential = read_model(fname)
    potential.types = np.flip(types)
    if isinstance(potential.radial_cutoff, list):
        potential.radial_cutoff = np.flip(potential.radial_cutoff)
        potential.angular_cutoff = np.flip(potential.angular_cutoff)
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
    assert np.allclose(new_data, ref_data)


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep4_PbTe.txt',
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
    ],
)
def test_reorder_prediction_invariance(nep_file):
    """
    Model.reorder() must leave predictions unchanged, including for
    typewise-cutoff models where the cutoff lists must follow the
    permutation. Covers NEP4 with and without typewise cutoffs and ZBL.
    """

    def get_energies(confs, fname):
        energies = []
        for conf in confs:
            conf.calc = CPUNEP(fname)
            energies.append(conf.get_potential_energy())
        return np.array(energies)

    fname = nep_file
    potential = read_model(fname)
    types = potential.types

    confs = [bulk(s, crystalstructure='fcc', a=4) for s in types]
    ref_data = get_energies(confs, fname)

    reordered = potential.reorder(list(reversed(types)))
    assert potential.types == types  # source unchanged
    assert reordered.types == tuple(reversed(types))
    with tempfile.NamedTemporaryFile() as tmp:
        reordered.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
    assert np.allclose(new_data, ref_data)


def test_potential_read_and_write_zero_parameters():
    """
    Reads a NEP.txt file and sets all parameters to zero.
    Verifies that the prediction is exactly zero.
    """
    nep_file = 'tests/nep_models/nep4_PbTe.txt'

    def get_energies(confs, fname):
        energies = []
        for conf in confs:
            conf.calc = CPUNEP(fname)
            energies.append(conf.get_potential_energy())
        return np.array(energies)

    confs = []
    confs.append(bulk('Pb', crystalstructure='fcc', a=4))
    confs.append(bulk('Te', crystalstructure='fcc', a=4))

    fname = nep_file
    ref_data = get_energies(confs, fname)

    model = read_model(fname)
    for key, params in model.ann_parameters.items():
        if isinstance(params, dict):
            for label, w in params.items():
                if 'b1' in label:
                    zeroed = 0.0
                else:
                    zeroed = np.zeros(w.shape)
                model.ann_parameters[key][label] = zeroed
        else:
            model.ann_parameters[key] = np.zeros(np.array(params).shape)

    with tempfile.NamedTemporaryFile() as tmp:
        model.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
        read_model(
            tmp.name
        )  # Read the model again to ensure it is still properly formatted.
    assert np.allclose(new_data, np.zeros(ref_data.shape))


@pytest.mark.parametrize(
    'nep_file,types,conf_file',
    [
        (
            'tests/nep_models/nep4_polarizability_water.txt',
            ['H', 'O'],
            'tests/example_files/polarizability/H2O.xyz',
        ),
    ],
)
def test_potential_read_and_write_polarizability_model(nep_file, types, conf_file):
    """
    Reads and rewrites a nep nep.txt file, and verifies that
    the predictions are consistant.
    """

    conf = read(conf_file)
    fname = nep_file
    ref_data = get_polarizability(conf, fname)

    potential = read_model(fname)
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_polarizability(conf, tmp.name)
    assert np.allclose(new_data, ref_data)

    # reorder species, check if predictions are invariant
    potential = read_model(fname)
    potential.types = types
    assert potential.model_type == 'polarizability'
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_polarizability(conf, tmp.name)
    assert np.allclose(new_data, ref_data)

    # Check that polarizability parameters are accessible and have correct shape.
    for s in types:
        par = potential.ann_parameters[s]
        assert np.all(par['w0'].shape == par['w0_polar'].shape)
        assert np.all(par['w1'].shape == par['w1_polar'].shape)
    assert isinstance(par['b0_polar'], np.ndarray)
    assert isinstance(potential.ann_parameters['b1_polar'], float)


@pytest.mark.parametrize('nep_file', ['tests/nep_models/nep4_dipole_water.txt'])
def test_potential_read_and_write_dipole_model(nep_file):
    """
    Reads and rewrites a NEP4 nep.txt file, and verifies that
    the predictions are consistant.
    """

    conf = read('./tests/example_files/dipole/test.xyz')
    fname = nep_file
    ref_data = get_dipole(conf, fname)

    potential = read_model(fname)
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_dipole(conf, tmp.name)
    assert np.allclose(new_data, ref_data)

    # Reorder species, check if predictions are invariant
    potential = read_model(fname)
    potential.types = ['H', 'O']
    assert potential.model_type == 'dipole'
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_dipole(conf, tmp.name)
    assert np.allclose(new_data, ref_data)


@pytest.mark.parametrize(
    'nep_file,nep_restart,expected_keys',
    [
        (
            'tests/nep_models/nep4_PbTe.txt',
            'tests/nep_models/nep4_PbTe.restart',
            ['Pb', 'Te', 'b1'],
        ),
    ],
)
def test_read_nep_restart(nep_file, nep_restart, expected_keys):
    """Reads a nep.restart file"""
    potential = read_model(nep_file, restart_file=nep_restart)
    restart = potential.restart_parameters
    assert set(restart.keys()) == set(
        [
            'ann_mu',
            'ann_sigma',
            'radial_descriptor_mu',
            'radial_descriptor_sigma',
            'angular_descriptor_mu',
            'angular_descriptor_sigma',
        ]
    )
    assert set(restart['ann_mu'].keys()) == set(expected_keys)
    assert set(potential.ann_parameters.keys()) == set(expected_keys)


@pytest.mark.parametrize(
    'nep_file,nep_restart',
    [('tests/nep_models/nep4_PbTe.txt', 'tests/nep_models/nep4_PbTe.restart')],
)
def test_write_nep_restart(tmp_path, nep_file, nep_restart):
    """Reads and writes a nep.restart file"""
    potential = read_model(nep_file, restart_file=nep_restart)

    new_nep = tmp_path / 'nep.txt'
    new_restart = tmp_path / 'nep.restart'
    potential.write(new_nep, restart_file=new_restart)
    assert (_get_restart_contents(str(new_restart))
            == _get_restart_contents(_format_1_file(nep_restart)))


# Every model in tests/nep_models/, collected by glob so a fixture added later is covered without
# touching this list. nep4_old_style_polarizability_header.txt is excluded because read_model
# rejects it on purpose: it is the fixture for the GPUMD <= 3.8 polarizability header error.
_ROUND_TRIP_MODELS = sorted(
    str(p) for p in Path('tests/nep_models').glob('*.txt')
    if p.name != 'nep4_old_style_polarizability_header.txt'
)


@pytest.mark.parametrize('nep_file', _ROUND_TRIP_MODELS)
def test_write_reproduces_nep_txt(tmp_path, nep_file):
    """read_model() followed by Model.write() must give the file in format 1 that the converter
    of GPUMD writes from the legacy file.

    This pins the writer against every shipped model at once, the way test_write_nep_restart does
    for nep.restart.
    """
    written = tmp_path / 'nep.txt'
    read_model(nep_file).write(written)
    _assert_same_records(written, _format_1_file(nep_file))


@pytest.mark.parametrize('stem', ['nep_PbTe_energy_reference', 'qnep_PbTe_energy_reference'])
def test_write_reproduces_files_of_gpumd(tmp_path, stem):
    """read_model() followed by Model.write() reproduces nep.txt and nep.restart as nep of GPUMD
    writes them."""
    model_file = Path(f'tests/nep_models/format_1/{stem}.txt')
    restart_file = model_file.with_suffix('.restart')
    read_model(model_file, restart_file=restart_file).write(
        tmp_path / 'nep.txt', restart_file=tmp_path / 'nep.restart')
    assert (tmp_path / 'nep.txt').read_text() == model_file.read_text()
    assert (tmp_path / 'nep.restart').read_text() == restart_file.read_text()


@pytest.mark.parametrize('charge_mode', [1, 2])
def test_write_charge_model_header_roundtrip(tmp_path, charge_mode):
    """The nep.txt header for a qNEP model must retain its charge_mode (1 or 2)
    through a read_model() -> write() roundtrip."""
    nep_file = f'tests/nep_models/nep_cm{charge_mode}.txt'
    potential = read_model(nep_file)

    new_nep = tmp_path / 'nep.txt'
    potential.write(new_nep)
    expected = Path(_format_1_file(nep_file)).read_text().splitlines()[:3]
    assert new_nep.read_text().splitlines()[:3] == expected
    assert expected[2] == f'model qnep{charge_mode}'


@pytest.mark.parametrize('nep_file, model_type, charge_mode', [
    ('nep_cm1.txt', 'potential_with_charges', 3),
    ('nep_cm1.txt', 'potential_with_charges', 0),
    ('nep_cm0.txt', 'potential', 1),
])
def test_write_rejects_model_absent_from_format_1(tmp_path, nep_file, model_type, charge_mode):
    """Model.write refuses a model type, charge mode and van der Waals flag that name no model
    of format 1."""
    model = read_model(f'tests/nep_models/{nep_file}')
    model.charge_mode = charge_mode
    with pytest.raises(ValueError, match=f'No NEP model has model_type {model_type}, '
                       f'charge_mode {charge_mode} and vdw False'):
        model.write(tmp_path / 'nep.txt')
    assert not (tmp_path / 'nep.txt').exists()


@pytest.mark.parametrize(
    'nep_file,nep_restart',
    [('tests/nep_models/nep4_PbTe.txt', 'tests/nep_models/nep4_PbTe.restart')],
)
def test_modify_sigma_nep_restart(tmp_path, nep_file, nep_restart):
    """Sets the standard deviation for the radial
    descriptor parameters to zero."""
    potential = read_model(nep_file, restart_file=nep_restart)
    # Set radial descriptor standard deviation to zero
    new_sigma = {}
    for key, vals in potential.restart_parameters['radial_descriptor_sigma'].items():
        new_sigma[key] = np.zeros(vals.shape)
    potential.restart_parameters['radial_descriptor_sigma'] = new_sigma
    new_nep = tmp_path / 'nep.txt'
    new_restart = tmp_path / 'nep.restart'
    potential.write(new_nep, restart_file=new_restart)
    # Parameters are written in the order of ann_params, then descriptor params
    # the descriptor params are in the following order for species s1 to sN:
    # radial_s1_s1, radial_s1_s2, ..., angular_s1_s1, ..., angular_sN_sN
    # for a total of (n_species)^2 * (n_radial + n_angular)
    descriptors_start = potential.n_ann_parameters
    n_radial = len(potential.types) ** 2 * (
        (potential.n_max_radial + 1) * (potential.n_basis_radial + 1)
    )
    angular_start = descriptors_start + n_radial
    original_mu, original_sigma, _ = _get_restart_contents(_format_1_file(nep_restart))
    mu, sigma, _ = _get_restart_contents(str(new_restart))
    assert mu == original_mu
    assert np.all(np.array(sigma[descriptors_start:angular_start]) == 0.0)
    assert np.all(np.array(original_sigma[descriptors_start:angular_start]) != 0.0)
    assert sigma[:descriptors_start] == original_sigma[:descriptors_start]
    assert sigma[angular_start:] == original_sigma[angular_start:]


@pytest.mark.parametrize(
    'nep_file,nep_restart,n_parameters,to_remove,remaining',
    [
        ('tests/nep_models/nep4_PbTe.txt', None, 1081, 'Te', ['Pb']),
        ('tests/nep_models/nep4_polarizability_water.txt', None, 1225, 'H', ['O']),
        (
            'tests/nep_models/nep4_PbTe.txt',
            'tests/nep_models/nep4_PbTe.restart',
            1081,
            'Te',
            ['Pb'],
        ),
    ],
)
def test_modify_species(
    tmp_path, nep_file, nep_restart, n_parameters, to_remove, remaining
):
    """Removing a species from the model should also remove
    the corresponding parameters from the ANN and restart data.
    """
    # 1. Load the initial model and restart data if provided
    model = read_model(nep_file, restart_file=nep_restart if nep_restart else None)

    species_to_remove = [to_remove]

    # --- Store original state for comparison ---
    original_n_types = len(model.types)
    original_n_params = model.n_parameters
    original_n_ann_params = model.n_ann_parameters
    original_n_desc_params = model.n_descriptor_parameters

    # 2. Call the function to remove the species
    model = model.remove_species(species_to_remove)

    # 3. Assertions to verify the changes
    # --- Check types tuple ---
    assert to_remove not in model.types
    assert len(model.types) == original_n_types - 1

    # --- Check parameter counts ---
    # The number of parameters should decrease after removing a species
    assert model.n_parameters < original_n_params
    assert model.n_descriptor_parameters < original_n_desc_params

    # ANN parameters should decrease after removing a species.
    assert model.n_ann_parameters < original_n_ann_params

    # Assert that the number of parameters matches the expected
    assert model.n_parameters == n_parameters

    # --- Check internal data structures ---
    # ANN parameters should not contain keys for the removed species
    for key in model.ann_parameters:
        assert to_remove not in key

    # Descriptor weights should not contain keys with the removed species
    for key in model.radial_descriptor_weights:
        assert to_remove not in key
    for key in model.angular_descriptor_weights:
        assert to_remove not in key

    # --- Check restart parameters if applicable ---
    if nep_restart:
        assert model.restart_parameters is not None
        for param_type in ['mu', 'sigma']:
            for key in model.restart_parameters[f'ann_{param_type}']:
                assert to_remove not in key

            # Check descriptor restart data
            for desc_type in ['radial', 'angular']:
                key_name = f'{desc_type}_descriptor_{param_type}'
                for key in model.restart_parameters[key_name]:
                    assert to_remove not in key

    # --- Test writing and re-reading the modified model ---
    # This ensures the model is still in a consistent state
    modified_nep = tmp_path / 'modified.txt'
    modified_restart = (tmp_path / 'modified.restart') if nep_restart else None
    model.write(modified_nep, restart_file=modified_restart)
    reloaded_model = read_model(modified_nep, restart_file=modified_restart)

    assert reloaded_model.types == model.types
    assert reloaded_model.n_parameters == model.n_parameters
    assert len(reloaded_model.types) == len(remaining)
    assert set(reloaded_model.types) == set(remaining)


@pytest.mark.parametrize(
    'nep_file,to_remove',
    [
        ('tests/nep_models/nep4_PbTe.txt', 'Ha'),
        ('tests/nep_models/nep4_polarizability_water.txt', 'P'),
        ('tests/nep_models/nep4_PbTe.txt', None),
    ],
)
def test_remove_species_invalid_species(nep_file, to_remove):
    """Should throw when trying to remove an invalid species"""
    model = read_model(nep_file)
    with pytest.raises(
        ValueError, match=f'{to_remove} is not a species supported by the NEP model'
    ):
        model.remove_species([to_remove])


def test_potential_str():
    fname = 'tests/nep_models/nep4_PbTe.txt'
    potential = read_model(fname)
    s = str(potential)
    for fld in [
        'radial_cutoff',
        'angular_cutoff',
        'max_neighbors_radial',
        'max_neighbors_angular',
        'n_max_radial',
        'l_max',
        'n_neuron',
    ]:
        assert fld in s


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep4_PbTe.txt',
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
    ],
)
def test_potential_repr_html_(nep_file):
    fname = nep_file
    potential = read_model(fname)
    s = potential._repr_html_()
    for fld in [
        'radial_cutoff',
        'angular_cutoff',
        'max_neighbors_radial',
        'max_neighbors_angular',
        'l_max',
        'n_neuron',
    ]:
        assert fld in s


def test_read_malformed_potential(tmp_path):
    """Should fail, raising an IOError."""
    p = tmp_path / 'nep.txt'
    rows = [str(i) for i in range(7)]
    rows.append('invalid parameter')
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(IOError) as e:
        read_model(p)
    assert 'Failed to parse line 7 from' in str(e)


def test_read_malformed_potential_empty_line(tmp_path):
    """Should fail, raising an IOError, for a blank line in nep.txt."""
    p = tmp_path / 'nep.txt'
    rows = ['nep4 2 C H', '', 'cutoff 8 4 12 12']
    p.write_text('\n'.join(rows))
    with pytest.raises(IOError) as e:
        read_model(p)
    assert 'Empty line number 1' in str(e)


def test_read_malformed_restart(tmp_path):
    """Should fail, raising an IOError."""
    nep_file = 'tests/nep_models/nep4_PbTe.txt'
    model = read_model(nep_file)

    p = tmp_path / 'nep.restart'
    rows = [str(i) for i in range(7)]
    text = '\n'.join(rows)
    p.write_text(text)

    with pytest.raises(IOError) as e:
        model.read_restart(p)
    assert 'Failed to parse line 0 from' in str(e)


def test_read_malformed_restart_empty_line(tmp_path):
    """Should fail, raising an IOError, for a blank line in nep.restart."""
    nep_file = 'tests/nep_models/nep4_PbTe.txt'
    model = read_model(nep_file)

    p = tmp_path / 'nep.restart'
    p.write_text('\n'.join(['1.0 2.0', '', '3.0 4.0']))
    with pytest.raises(IOError) as e:
        model.read_restart(p)
    assert 'Empty line number 1' in str(e)


@pytest.mark.parametrize('edit,message', [
    (lambda rows: rows[:-1], 'expected 2281 parameter values, found 2280 -- file may be truncated'),
    (lambda rows: rows + ['1.0 0.1'],
     'expected 2281 parameter values, found 2282 -- file may contain extra or corrupted data'),
])
def test_read_restart_with_wrong_number_of_parameters(tmp_path, edit, message):
    """The restart file must hold one row per parameter of the model."""
    model = read_model('tests/nep_models/nep4_PbTe.txt')
    rows = Path('tests/nep_models/nep4_PbTe.restart').read_text().splitlines()
    p = tmp_path / 'nep.restart'
    p.write_text('\n'.join(edit(rows)) + '\n')
    with pytest.raises(ValueError) as e:
        model.read_restart(p)
    assert message in str(e)


def test_read_polarizability_restart_with_one_network_pass(tmp_path):
    """A polarizability restart holding a single network pass is truncated."""
    model = read_model('tests/nep_models/nep4_polarizability_water.txt')
    model.set_restart_sigma(strategy='constant', value=0.1).write_restart(tmp_path / 'full')
    rows = (tmp_path / 'full').read_text().splitlines()
    p = tmp_path / 'nep.restart'
    # the rows of the parameters follow the three lines of the header
    p.write_text('\n'.join(rows[3 + model.n_ann_parameters:]) + '\n')
    with pytest.raises(ValueError) as e:
        model.read_restart(p)
    assert 'expected 2658 parameter values, found 1637 -- file may be truncated' in str(e)


@pytest.mark.parametrize('version_token', ['nep1337', 'nep3', 'nep5'])
def test_read_invalid_nep_version(tmp_path, version_token):
    """Should fail, raising a ValueError, for any NEP version other than 4."""
    p = tmp_path / 'nep.txt'
    rows = [
        f'{version_token} 2 C H',
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    rows.append('1.0')
    text = '\n'.join(rows)
    p.write_text(text)
    version = _parse_nep_version(version_token)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert (
        f'Unsupported NEP version {version}; only NEP4 models are supported.'
        in str(e)
    )


VDW_MODELS = [
    'tests/nep_models/nep4_vdw_PbTe.txt',
    'tests/nep_models/nep4_vdw_PbTe_typewise.txt',
    'tests/nep_models/nep4_zbl_vdw_PbTe.txt',
]
CHARGE_MODE_2_FILE = 'tests/nep_models/nep_cm2.txt'


def _write_charge_vdw_model(filename, zbl=False):
    """Writes a combined charge and van der Waals model built from the charge mode 2 model in
    CHARGE_MODE_2_FILE, by inserting C6 output weights after the charge output weights of
    each species, and returns the inserted weights by species."""
    source = read_model(CHARGE_MODE_2_FILE)
    lines = Path(CHARGE_MODE_2_FILE).read_text().splitlines()
    n_header = 6
    n_descriptor = source.n_descriptor_radial + source.n_descriptor_angular
    # w0, b0, and the energy and charge output weights of one species
    block = (n_descriptor + 3) * source.n_neuron
    token = 'nep4_zbl_charge_vdw' if zbl else 'nep4_charge_vdw'
    new_lines = [lines[0].replace('nep4_charge2', token)]
    if zbl:
        new_lines.append('zbl 1 2')
    new_lines += lines[1:n_header]
    rng = np.random.default_rng(42)
    weights = {}
    for t, symbol in enumerate(source.types):
        new_lines += lines[n_header + t * block:n_header + (t + 1) * block]
        c6_lines = [f'{v:15.7e}' for v in rng.uniform(-1, 1, source.n_neuron)]
        weights[symbol] = np.array([float(v) for v in c6_lines])
        new_lines += c6_lines
    new_lines += lines[n_header + len(source.types) * block:]
    Path(filename).write_text('\n'.join(new_lines) + '\n')
    return weights


def _assert_same_lines(written, original):
    """Asserts that two model files agree line by line, after rstrip, since GPUMD writes a
    trailing space on the type line."""
    original_lines = [line.rstrip() for line in Path(original).read_text().splitlines()]
    new_lines = [line.rstrip() for line in Path(written).read_text().splitlines()]
    assert len(new_lines) == len(original_lines)
    for index, (expected, actual) in enumerate(zip(original_lines, new_lines)):
        assert actual == expected, f'line {index} differs: {actual!r} != {expected!r}'


@pytest.mark.parametrize('nep_file', VDW_MODELS)
def test_read_model_vdw(nep_file):
    """A van der Waals model holds the energy and the C6 output weights of each species,
    in this order, followed by the global bias."""
    m = read_model(nep_file)
    assert m.vdw is True
    assert m.model_type == 'potential'
    assert m.charge_mode == 0
    assert m.sqrt_epsilon_infinity is None
    _, raw = _get_nep_contents(nep_file)
    assert m.n_parameters == len(raw)
    n_descriptor = m.n_descriptor_radial + m.n_descriptor_angular
    block = (n_descriptor + 3) * m.n_neuron
    assert m.n_ann_parameters == len(m.types) * block + 1
    for t in (0, len(m.types) - 1):
        start = t * block + (n_descriptor + 1) * m.n_neuron
        parameters = m.ann_parameters[m.types[t]]
        assert parameters['w1'].shape == parameters['w1_vdw'].shape == (m.n_neuron,)
        np.testing.assert_array_equal(parameters['w1'], raw[start:start + m.n_neuron])
        np.testing.assert_array_equal(parameters['w1_vdw'],
                                      raw[start + m.n_neuron:start + 2 * m.n_neuron])
    assert m.ann_parameters['b1'] == raw[len(m.types) * block]


@pytest.mark.parametrize('zbl', [False, True])
def test_read_model_charge_vdw(tmp_path, zbl):
    """A combined charge and van der Waals model holds the energy, charge and C6 output
    weights of each species, followed by sqrt_epsilon_infinity and the global bias."""
    filename = tmp_path / 'nep.txt'
    c6_weights = _write_charge_vdw_model(filename, zbl)
    m = read_model(filename)
    reference = read_model(CHARGE_MODE_2_FILE)
    assert m.vdw is True
    assert m.model_type == 'potential_with_charges'
    assert m.charge_mode == 2
    assert m.zbl == ((1.0, 2.0) if zbl else None)
    assert m.n_parameters == reference.n_parameters + len(m.types) * m.n_neuron
    for symbol in m.types:
        for name in ('w0', 'b0', 'w1', 'w1_charge'):
            np.testing.assert_array_equal(m.ann_parameters[symbol][name],
                                          reference.ann_parameters[symbol][name])
        np.testing.assert_array_equal(m.ann_parameters[symbol]['w1_vdw'], c6_weights[symbol])
    assert m.q_scaler == reference.q_scaler

    _, raw = _get_nep_contents(filename)
    n_descriptor = m.n_descriptor_radial + m.n_descriptor_angular
    n_species_parameters = len(m.types) * (n_descriptor + 4) * m.n_neuron
    assert m.sqrt_epsilon_infinity != m.ann_parameters['b1']
    assert m.sqrt_epsilon_infinity == raw[n_species_parameters]
    assert m.ann_parameters['b1'] == raw[n_species_parameters + 1]
    assert m.sqrt_epsilon_infinity == reference.sqrt_epsilon_infinity
    assert m.ann_parameters['b1'] == reference.ann_parameters['b1']


@pytest.mark.parametrize('nep_file', ['tests/nep_models/nep4_charge_vdw_BaTiO.txt',
                                      'tests/nep_models/nep4_zbl_charge_vdw_BaTiO.txt'])
def test_write_reproduces_charge_vdw_model(tmp_path, nep_file):
    """Writing a combined charge and van der Waals model gives the model qnep2_vdw, as the
    converter of GPUMD writes it."""
    written = tmp_path / 'nep.txt'
    read_model(nep_file).write(written)
    assert 'model qnep2_vdw' in written.read_text().splitlines()
    _assert_same_records(written, _format_1_file(nep_file))


@pytest.mark.parametrize('kind', ['vdw', 'charge_vdw'])
def test_write_restart_vdw(tmp_path, kind):
    """nep.restart of a van der Waals model holds the parameters of nep.txt without the
    scalers, in the same order, and reading it back reproduces it."""
    if kind == 'vdw':
        nep_file = VDW_MODELS[0]
    else:
        nep_file = tmp_path / 'charge_vdw.txt'
        _write_charge_vdw_model(nep_file)
    m = read_model(nep_file).set_restart_sigma(strategy='constant', value=0.01)
    restart = tmp_path / 'nep.restart'
    m.write_restart(restart)
    m.write(tmp_path / 'nep.txt')

    mu, sigma, _ = _get_restart_contents(restart)
    assert mu == _format_1_parameters(tmp_path / 'nep.txt')
    assert np.all(np.array(sigma) == 0.01)

    rewritten = tmp_path / 'rewritten.restart'
    read_model(nep_file, restart_file=restart).write_restart(rewritten)
    assert rewritten.read_text() == restart.read_text()


def _load_vdw(nep_file=VDW_MODELS[0]):
    return read_model(nep_file).set_restart_sigma()


def test_augment_neurons_vdw(tmp_path):
    """augment appends new neurons with zero C6 weights and unset sigma, and the energy and
    forces of the augmented model equal those of the original."""
    m = _load_vdw()
    augmented = m.augment(n_neuron=m.n_neuron + 3)
    for s in m.types:
        expected = np.concatenate([m.ann_parameters[s]['w1_vdw'], np.zeros(3)])
        np.testing.assert_array_equal(augmented.ann_parameters[s]['w1_vdw'], expected)
        np.testing.assert_array_equal(augmented.restart_parameters['ann_mu'][s]['w1_vdw'],
                                      expected)
        sigma = augmented.restart_parameters['ann_sigma'][s]['w1_vdw']
        assert not np.any(np.isnan(sigma[:-3]))
        assert np.all(np.isnan(sigma[-3:]))

    filename = tmp_path / 'nep.txt'
    augmented.write(filename)
    assert read_model(filename).n_parameters == augmented.n_parameters
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.0) * (2, 1, 1)
    structure.rattle(0.1, seed=7)
    structure.calc = CPUNEP(VDW_MODELS[0])
    energy, forces = structure.get_potential_energy(), structure.get_forces()
    structure.calc = CPUNEP(str(filename))
    assert np.isclose(structure.get_potential_energy(), energy, rtol=0, atol=1e-10)
    np.testing.assert_allclose(structure.get_forces(), forces, rtol=0, atol=1e-10)


def test_prune_neurons_vdw():
    """prune counts the C6 weights in the importance of a neuron, and removes them together
    with the other weights of that neuron."""
    m = _load_vdw()
    # A neuron whose only output is C6 is kept only if the C6 weights count
    for s in m.types:
        m.ann_parameters[s]['w1'][0] = 0.0
        m.ann_parameters[s]['w1_vdw'][0] = 100.0
    pruned = m.prune(n_neuron=m.n_neuron - 3)
    for s in m.types:
        rows = [np.flatnonzero((m.ann_parameters[s]['w0'] == row).all(axis=1))[0]
                for row in pruned.ann_parameters[s]['w0']]
        assert 0 in rows
        np.testing.assert_array_equal(pruned.ann_parameters[s]['w1_vdw'],
                                      m.ann_parameters[s]['w1_vdw'][rows])
        for key in ('ann_mu', 'ann_sigma'):
            np.testing.assert_array_equal(pruned.restart_parameters[key][s]['w1_vdw'],
                                          m.restart_parameters[key][s]['w1_vdw'][rows])


@pytest.mark.parametrize('kind', ['vdw', 'charge_vdw'])
def test_add_species_vdw(tmp_path, kind):
    """add_species draws the C6 weights of a new species like the energy weights, and starts
    them at zero in a model that also has charges, as GPUMD initializes the two."""
    if kind == 'vdw':
        m = _load_vdw()
    else:
        _write_charge_vdw_model(tmp_path / 'charge_vdw.txt')
        m = _load_vdw(tmp_path / 'charge_vdw.txt')
    extended = m.add_species(['Se'], seed=42)
    w1_vdw = extended.ann_parameters['Se']['w1_vdw']
    assert w1_vdw.shape == extended.ann_parameters['Se']['w1'].shape == (m.n_neuron,)
    assert np.any(w1_vdw != 0) == (kind == 'vdw')
    np.testing.assert_array_equal(extended.restart_parameters['ann_mu']['Se']['w1_vdw'], w1_vdw)
    assert np.all(np.isnan(extended.restart_parameters['ann_sigma']['Se']['w1_vdw']))

    filename = tmp_path / 'nep.txt'
    extended.set_restart_sigma().write(filename)
    rewritten = read_model(filename)
    assert rewritten.n_parameters == extended.n_parameters
    np.testing.assert_allclose(rewritten.ann_parameters['Se']['w1_vdw'], w1_vdw, rtol=1e-7)


def test_add_species_vdw_preserves_the_energy(tmp_path):
    """A species added to a van der Waals model leaves the energy of a structure without it
    unchanged."""
    filename = tmp_path / 'nep.txt'
    _load_vdw().add_species(['Se'], seed=42).write(filename)
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.0) * (2, 1, 1)
    structure.rattle(0.1, seed=7)
    structure.calc = CPUNEP(VDW_MODELS[0])
    energy = structure.get_potential_energy()
    structure.calc = CPUNEP(str(filename))
    assert np.isclose(structure.get_potential_energy(), energy, rtol=0, atol=1e-10)


def test_augment_charge_head_vdw_raises():
    """Adding a charge head to a van der Waals model is not implemented."""
    with pytest.raises(NotImplementedError, match='van der Waals'):
        _load_vdw().augment(charge_head=True, charge_mode=2)


def test_prune_charge_head_vdw_raises(tmp_path):
    """Removing the charge head of a combined charge and van der Waals model is not
    implemented."""
    _write_charge_vdw_model(tmp_path / 'nep.txt')
    with pytest.raises(NotImplementedError, match='van der Waals'):
        _load_vdw(tmp_path / 'nep.txt').prune(charge_head=True)


def test_read_missing_version_line(tmp_path):
    """Should fail, raising a ValueError, if the leading `nep*` line is missing."""
    p = tmp_path / 'nep.txt'
    rows = [
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Invalid model file; version line is missing' in str(e)


@pytest.mark.parametrize('bad_value', ['inf', 'nan'])
def test_read_non_finite_cutoff(tmp_path, bad_value):
    """Should fail, raising a ValueError, for a non-finite cutoff value."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4 2 C H',
        f'cutoff {bad_value} 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Invalid model file; cutoff values must be finite' in str(e)


def test_read_invalid_zbl_length(tmp_path):
    """Should fail, raising a ValueError, for a zbl line with neither 2 nor 3 entries."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4_zbl 2 C H',
        'zbl 1',
        'cutoff 8 4 374 54',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Invalid model file; zbl line must have 2 or 3 entries, got 1' in str(e)


def test_read_invalid_cutoff_length(tmp_path):
    """Should fail, raising a ValueError, for a cutoff line whose entry count is
    neither 4 (global cutoffs) nor 2*N_types+2 (typewise cutoffs)."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4 2 C H',
        'cutoff 8 4 12 12 1',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'cutoff line must have 4 entries (global cutoffs) or 6 entries' \
        ' (typewise cutoffs for 2 types), got 5' in str(e)


def test_read_invalid_basis_size_length(tmp_path):
    """Should fail, raising a ValueError, for a basis_size line without 2 entries."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4 2 C H',
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Invalid model file; basis_size line must have 2 entries, got 1' in str(e)


def test_read_invalid_n_max_length(tmp_path):
    """Should fail, raising a ValueError, for an n_max line without 2 entries."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4 2 C H',
        'cutoff 8 4 12 12',
        'n_max 8',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Invalid model file; n_max line must have 2 entries, got 1' in str(e)


def test_read_invalid_l_max_length(tmp_path):
    """Should fail, raising a ValueError, for an l_max line with more than 7 entries."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4 2 C H',
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 1 2 3 4 5 6 7 8',
        'ANN 50 0100',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Invalid model file; l_max line must have between 1 and 7 entries, got 8' in str(e)


def test_read_invalid_keyword(tmp_path):
    """Should fail, raising a ValueError."""
    p = tmp_path / 'nep.txt'
    p.write_text('unknown\n')
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Unknown field: unknown' in str(e)


def test_read_truncated_potential(tmp_path):
    """Should fail, raising a ValueError, if the file has a valid header
    but is missing all of the parameter lines that should follow it."""
    p = tmp_path / 'nep.txt'
    rows = [
        'nep4 1 C',
        'cutoff 7 4 358 71',
        'n_max 12 8',
        'basis_size 16 12',
        'l_max 4 2 1',
        'ANN 100 0',
    ]
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'expected 7306 parameter values, found 0 -- file may be truncated' in str(e)


def test_read_too_many_parameters(tmp_path):
    """Should fail, raising a ValueError, if the file has more parameter
    lines than expected from its header."""
    p = tmp_path / 'nep.txt'
    text = Path('tests/nep_models/nep4_PbTe.txt').read_text()
    p.write_text(text + '1.0\n')
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'file may contain extra or corrupted data' in str(e)


@pytest.mark.parametrize('edit,message', [
    (lambda lines: lines[:-1], 'found 2706 -- file may be truncated'),
    (lambda lines: lines[:-1021], 'found 1686 -- file may be truncated'),
    (lambda lines: lines + ['1.0'], 'found 2708 -- file may contain extra or corrupted data'),
    (lambda lines: lines + ['1.0'] * 1021,
     'found 3728 -- file may contain extra or corrupted data'),
])
def test_read_polarizability_model_with_wrong_number_of_parameters(tmp_path, edit, message):
    """The expected count of a polarizability model covers both network passes."""
    lines = Path('tests/nep_models/nep4_polarizability_water.txt').read_text().splitlines()
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(edit(lines)) + '\n')
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert f'expected 2707 parameter values, {message}' in str(e)


def test_potential_read_and_write_old_polarizability_model():
    """
    Tries to read an old polarizability model (GPUMD <=v3.8),
    which doesn't have model type in header.
    """
    fname = './tests/nep_models/nep4_old_style_polarizability_header.txt'
    with pytest.raises(ValueError) as e:
        read_model(fname)
    assert '`nep4_polarizability`' in str(e)


@pytest.mark.parametrize(
    'has_q_112,has_q_123,has_q_233,has_q_134,expected_line',
    [
        (0, 0, 0, 0, 'l_max 4 2 0 0 0 0 0'),
        (1, 0, 0, 0, 'l_max 4 2 0 1 0 0 0'),
        (0, 1, 0, 0, 'l_max 4 2 0 0 1 0 0'),
        (0, 0, 1, 0, 'l_max 4 2 0 0 0 1 0'),
        (1, 1, 1, 0, 'l_max 4 2 0 1 1 1 0'),
        (0, 0, 0, 1, 'l_max 4 2 0 0 0 0 1'),
        (1, 1, 1, 1, 'l_max 4 2 0 1 1 1 1'),
    ],
)
def test_extended_l_max_write_format(
    tmp_path, has_q_112, has_q_123, has_q_233, has_q_134, expected_line
):
    """Verify that the has_q_* flags are written as nep writes them, with all seven values of
    l_max."""
    model = read_model('tests/nep_models/nep4_PbTe.txt')
    model.has_q_112 = has_q_112
    model.has_q_123 = has_q_123
    model.has_q_233 = has_q_233
    model.has_q_134 = has_q_134

    out = tmp_path / 'nep.txt'
    model.write(str(out))
    text = out.read_text()
    l_max_line = [line for line in text.splitlines() if line.startswith('l_max')][0]
    assert l_max_line == expected_line


# ---------------------------------------------------------------------------
# augment() tests
# ---------------------------------------------------------------------------

NEP4_FILE = 'tests/nep_models/nep4_PbTe.txt'
NEP4_RESTART = 'tests/nep_models/nep4_PbTe.restart'

# Models whose architecture the structural methods and the CPU implementation do not support.
# Each ships a restart under the same stem and the nep.in it was trained with.
TEMPERATURE_FILES = [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
]
TWO_LAYER_FILES = [
    'tests/nep_models/nep4_two_layers_AuCu.txt',
    'tests/nep_models/nep4_zbl_two_layers_AuCu.txt',
    'tests/nep_models/nep4_dipole_two_layers_AuCu.txt',
    'tests/nep_models/nep4_polarizability_two_layers_AuCu.txt',
]
TEMPERATURE_AND_TWO_LAYER_FILES = TEMPERATURE_FILES + TWO_LAYER_FILES


def _restart_file_of(nep_file):
    return nep_file.replace('.txt', '.restart')


def _load_with_restart(nep_file):
    return read_model(nep_file, restart_file=_restart_file_of(nep_file))


def _load_nep4():
    return read_model(NEP4_FILE, restart_file=NEP4_RESTART)


def _load_qnep_bto():
    """Ternary charge model with no committed restart file.
    Bootstraps one via set_restart_sigma() instead."""
    return read_model('tests/nep_models/qnep_BTO.txt').set_restart_sigma()


def test_augment_no_op():
    """Calling augment() with no arguments should produce an identical model."""
    m = _load_nep4()
    aug = m.augment()
    # Counts unchanged
    assert aug.n_neuron == m.n_neuron
    assert aug.n_parameters == m.n_parameters
    assert aug.n_ann_parameters == m.n_ann_parameters
    assert aug.n_descriptor_parameters == m.n_descriptor_parameters
    # Descriptor shape unchanged
    assert aug.n_descriptor_angular == m.n_descriptor_angular
    # A pure no-op must leave mu AND sigma untouched; nothing is "new".
    s = list(m.types)[0]
    np.testing.assert_array_equal(
        aug.restart_parameters['ann_mu'][s]['w0'],
        m.restart_parameters['ann_mu'][s]['w0'],
    )
    np.testing.assert_array_equal(
        aug.restart_parameters['ann_sigma'][s]['w0'],
        m.restart_parameters['ann_sigma'][s]['w0'],
    )


def test_augment_expand_neurons_nep4():
    """Expanding n_neuron should grow w0, b0, w1 and update parameter counts."""
    m = _load_nep4()
    old_n = m.n_neuron  # 30
    new_n = old_n + 10  # 40
    n_desc = m.n_descriptor_radial + m.n_descriptor_angular

    aug = m.augment(n_neuron=new_n)

    assert aug.n_neuron == new_n
    for s in m.types:
        assert aug.ann_parameters[s]['w0'].shape == (new_n, n_desc)
        assert aug.ann_parameters[s]['b0'].shape == (new_n, 1)
        assert aug.ann_parameters[s]['w1'].shape == (1, new_n)
        # Existing weights preserved in the first old_n rows/cols
        np.testing.assert_array_equal(
            aug.ann_parameters[s]['w0'][:old_n, :],
            m.ann_parameters[s]['w0'],
        )
        np.testing.assert_array_equal(
            aug.ann_parameters[s]['w1'][0, :old_n],
            m.ann_parameters[s]['w1'][0, :],
        )
        # New rows/cols initialized to zero
        assert np.all(aug.ann_parameters[s]['w0'][old_n:, :] == 0.0)
        assert np.all(aug.ann_parameters[s]['b0'][old_n:, :] == 0.0)
        assert np.all(aug.ann_parameters[s]['w1'][0, old_n:] == 0.0)

    # Parameter counts
    n_types = len(m.types)
    expected_ann = ((n_desc + 1 + 1) * new_n) * n_types + 1
    assert aug.n_ann_parameters == expected_ann
    assert aug.n_parameters == expected_ann + m.n_descriptor_parameters + n_desc


def test_augment_expand_descriptors_enable_5b():
    """Enabling l_max_5b from 0 adds one angular descriptor group and grows w0 columns."""
    base = _load_nep4()  # l_max_4b=2, l_max_5b=0
    assert base.l_max_5b == 0
    old_n_desc = base.n_descriptor_radial + base.n_descriptor_angular
    aug = base.augment(l_max_5b=1)
    assert aug.l_max_5b == 1
    new_n_desc = aug.n_descriptor_radial + aug.n_descriptor_angular
    delta = base.n_max_angular + 1
    assert new_n_desc == old_n_desc + delta
    for s in base.types:
        assert aug.ann_parameters[s]['w0'].shape[1] == new_n_desc


@pytest.mark.parametrize('l_max_4b', [1, 3, 4, 2.0])
def test_augment_rejects_l_max_4b_other_than_0_or_2(l_max_4b):
    """nep writes the four-body term as a flag of 0 or 2, so no other value is accepted."""
    m = _load_nep4().prune(l_max_4b=0)
    with pytest.raises(ValueError, match='l_max_4b must be 0 or 2'):
        m.augment(l_max_4b=l_max_4b)


def test_augment_expand_descriptors_has_q_112():
    """Enabling has_q_112 adds one angular descriptor group."""
    m = _load_nep4()
    assert m.has_q_112 == 0
    old_n_desc = m.n_descriptor_radial + m.n_descriptor_angular
    aug = m.augment(has_q_112=True)
    assert aug.has_q_112 == 1
    new_n_desc = aug.n_descriptor_radial + aug.n_descriptor_angular
    assert new_n_desc == old_n_desc + (m.n_max_angular + 1)
    assert len(aug.q_scaler) == new_n_desc
    # Existing q_scaler values preserved
    assert aug.q_scaler[:old_n_desc] == list(m.q_scaler)
    # New q_scaler entries initialized to 1.0
    assert all(v == 1.0 for v in aug.q_scaler[old_n_desc:])


def test_augment_expand_descriptors_has_q_134():
    """Enabling has_q_134 adds one angular descriptor group."""
    m = _load_nep4()
    assert m.has_q_134 == 0
    old_n_desc = m.n_descriptor_radial + m.n_descriptor_angular
    aug = m.augment(has_q_134=True)
    assert aug.has_q_134 == 1
    new_n_desc = aug.n_descriptor_radial + aug.n_descriptor_angular
    assert new_n_desc == old_n_desc + (m.n_max_angular + 1)
    assert len(aug.q_scaler) == new_n_desc
    assert aug.q_scaler[:old_n_desc] == list(m.q_scaler)
    assert all(v == 1.0 for v in aug.q_scaler[old_n_desc:])


@pytest.mark.parametrize('kwargs', [{'has_q_112': True}, {'n_neuron': 12}])
def test_augment_polarizability_reproduces_the_model(kwargs, tmp_path):
    """Augmenting a polarizability model grows both of its networks, so the written model
    gives the polarizability of the original one and its restart reads back."""
    fname = 'tests/nep_models/nep4_polarizability_water.txt'
    m = read_model(fname).set_restart_sigma()
    aug = m.augment(**kwargs).set_restart_sigma(strategy='constant', value=0.1,
                                                target='unset')
    for s in aug.types:
        for suffix in ('', '_polar'):
            assert aug.ann_parameters[s][f'w0{suffix}'].shape == (
                aug.n_neuron, aug.n_descriptor_radial + aug.n_descriptor_angular)
            assert aug.restart_parameters['ann_sigma'][s][f'w0{suffix}'].shape == (
                aug.ann_parameters[s][f'w0{suffix}'].shape)
    aug.write(str(tmp_path / 'nep.txt'))
    aug.write_restart(str(tmp_path / 'nep.restart'))
    back = read_model(str(tmp_path / 'nep.txt'), restart_file=str(tmp_path / 'nep.restart'))
    assert back.n_parameters == aug.n_parameters

    conf = read('tests/example_files/polarizability/H2O.xyz')
    np.testing.assert_allclose(get_polarizability(conf, str(tmp_path / 'nep.txt')),
                               get_polarizability(conf, fname), atol=1e-10)


def test_augment_add_charge_head():
    """Adding a charge head changes model_type, adds w1_charge and sqrt_epsilon_infinity."""
    m = _load_nep4()
    aug = m.augment(charge_head=True)

    assert aug.model_type == 'potential_with_charges'
    assert aug.charge_mode == 1
    assert aug.sqrt_epsilon_infinity == 1.0
    for s in m.types:
        # w1 is now 1D (energy head)
        assert aug.ann_parameters[s]['w1'].ndim == 1
        assert aug.ann_parameters[s]['w1'].shape == (m.n_neuron,)
        # Charge head initialized to zero
        assert aug.ann_parameters[s]['w1_charge'].shape == (m.n_neuron,)
        assert np.all(aug.ann_parameters[s]['w1_charge'] == 0.0)
        # Existing energy weights preserved
        np.testing.assert_array_equal(
            aug.ann_parameters[s]['w1'],
            m.ann_parameters[s]['w1'][0, :],
        )

    n_desc = m.n_descriptor_radial + m.n_descriptor_angular
    n_types = len(m.types)
    expected_ann = ((n_desc + 1) * m.n_neuron + 2 * m.n_neuron) * n_types + 2
    assert aug.n_ann_parameters == expected_ann


def test_augment_charge_head_custom_sqrt_epsilon_infinity():
    """The starting point is settable, and reaches the model and the restart mean alike."""
    aug = _load_nep4().augment(charge_head=True, sqrt_epsilon_infinity=3.2)
    assert aug.sqrt_epsilon_infinity == 3.2
    assert aug.restart_parameters['ann_mu']['sqrt_epsilon_infinity'] == 3.2
    # the sigma stays unset, so set_restart_sigma() remains the only method that assigns it
    assert np.isnan(aug.restart_parameters['ann_sigma']['sqrt_epsilon_infinity'])


@pytest.mark.parametrize('bad_value', [0.0, -1.0])
def test_augment_charge_head_rejects_non_positive_sqrt_epsilon_infinity(bad_value):
    """epsilon_infinity is the square of this parameter, a dielectric constant, so a
    non-positive starting point is refused rather than written out."""
    with pytest.raises(ValueError, match='sqrt_epsilon_infinity must be positive'):
        _load_nep4().augment(charge_head=True, sqrt_epsilon_infinity=bad_value)


def test_augment_charge_head_round_trip_preserves_sqrt_epsilon_infinity(tmp_path):
    """A non-default starting point has to survive nep.txt and nep.restart."""
    aug = _load_nep4().augment(charge_head=True, sqrt_epsilon_infinity=2.5).set_restart_sigma()
    nep_out, restart_out = str(tmp_path / 'aug.txt'), str(tmp_path / 'aug.restart')
    aug.write(nep_out)
    aug.write_restart(restart_out)

    reread = read_model(nep_out, restart_file=restart_out)
    assert reread.sqrt_epsilon_infinity == pytest.approx(2.5)
    assert reread.restart_parameters['ann_mu']['sqrt_epsilon_infinity'] == pytest.approx(2.5)


@pytest.mark.parametrize('strategy,kwargs', [
    ('constant', dict(value=0.0)),
    ('uniform', dict(low=-1, high=1, seed=4)),
    ('normal', dict(mean=0.0, std=1.0, seed=0)),
])
def test_initialize_parameters_never_touches_sqrt_epsilon_infinity(strategy, kwargs):
    """No strategy, target, or component may reach sqrt_epsilon_infinity. A drawn value can be
    negative or close to zero, and epsilon_infinity is its square, a dielectric constant.
    seed=4 of the uniform case draws -6.15e-4 for the parameter it used to land on.
    """
    promoted = _load_nep4().augment(charge_head=True)
    for target in ('unset', 'set', 'all'):
        for component in (None, 'charge_head'):
            initialized = promoted.initialize_parameters(
                strategy=strategy, target=target, component=component, **kwargs
            )
            assert initialized.sqrt_epsilon_infinity == 1.0, (
                f'target={target}, component={component} overwrote sqrt_epsilon_infinity'
            )
            assert initialized.restart_parameters['ann_mu']['sqrt_epsilon_infinity'] == 1.0


def test_augment_combined_neurons_and_descriptors():
    """Expanding neurons and descriptor simultaneously is consistent (w0 grows in both dims)."""
    m = _load_nep4()
    new_n = m.n_neuron + 10
    aug = m.augment(n_neuron=new_n, has_q_112=True)

    n_desc_new = aug.n_descriptor_radial + aug.n_descriptor_angular
    for s in m.types:
        assert aug.ann_parameters[s]['w0'].shape == (new_n, n_desc_new)


def test_augment_preserves_source():
    """augment() must not mutate the source model."""
    m = _load_nep4()
    old_n_neuron = m.n_neuron
    old_params = m.n_parameters
    _ = m.augment(n_neuron=m.n_neuron + 5, has_q_112=True, charge_head=True)
    assert m.n_neuron == old_n_neuron
    assert m.n_parameters == old_params
    assert m.model_type == 'potential'
    assert 'w1_charge' not in m.ann_parameters[m.types[0]]


def test_augment_write_read_roundtrip(tmp_path):
    """Writing an augmented model and reading it back gives consistent parameter counts."""
    m = _load_nep4()
    aug = m.augment(n_neuron=m.n_neuron + 5, has_q_112=True).set_restart_sigma()

    nep_out = str(tmp_path / 'aug.txt')
    restart_out = str(tmp_path / 'aug.restart')
    aug.write(nep_out)
    aug.write_restart(restart_out)

    m2 = read_model(nep_out, restart_file=restart_out)
    assert m2.n_neuron == aug.n_neuron
    assert m2.has_q_112 == 1
    assert m2.n_parameters == aug.n_parameters
    assert m2.n_ann_parameters == aug.n_ann_parameters
    for s in aug.types:
        np.testing.assert_array_equal(
            m2.ann_parameters[s]['w0'],
            aug.ann_parameters[s]['w0'],
        )


def test_augment_charge_head_write_read_roundtrip(tmp_path):
    """Write and re-read a model augmented with a charge head."""
    m = _load_nep4()
    aug = m.augment(charge_head=True).set_restart_sigma()

    nep_out = str(tmp_path / 'aug_charge.txt')
    restart_out = str(tmp_path / 'aug_charge.restart')
    aug.write(nep_out)
    aug.write_restart(restart_out)

    m2 = read_model(nep_out, restart_file=restart_out)
    assert m2.model_type == 'potential_with_charges'
    assert m2.charge_mode == 1
    assert m2.n_ann_parameters == aug.n_ann_parameters
    assert m2.sqrt_epsilon_infinity == 1.0
    for s in aug.types:
        np.testing.assert_array_equal(
            m2.ann_parameters[s]['w1'], aug.ann_parameters[s]['w1']
        )
        np.testing.assert_array_equal(
            m2.ann_parameters[s]['w1_charge'], aug.ann_parameters[s]['w1_charge']
        )


@pytest.mark.parametrize('charge_mode', [1, 2])
def test_augment_charge_head_charge_mode(tmp_path, charge_mode):
    """augment(charge_head=True, charge_mode=...) records and roundtrips charge_mode."""
    m = _load_nep4()
    aug = m.augment(charge_head=True, charge_mode=charge_mode)
    assert aug.charge_mode == charge_mode

    nep_out = str(tmp_path / 'aug_charge.txt')
    aug.write(nep_out)
    m2 = read_model(nep_out)
    assert m2.charge_mode == charge_mode
    assert f'model qnep{charge_mode}' in Path(nep_out).read_text().splitlines()


def test_augment_charge_head_invalid_charge_mode_raises():
    """augment(charge_head=True, charge_mode=...) rejects modes other than 1 or 2."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='charge_mode'):
        m.augment(charge_head=True, charge_mode=3)


def test_augment_new_sigma_unset_existing_untouched():
    """augment() must leave existing mu/sigma untouched and mark new sigma as NaN."""
    m = _load_nep4()
    aug = m.augment(n_neuron=m.n_neuron + 2)
    s = m.types[0]
    old_n = m.n_neuron
    old_n_desc = m.n_descriptor_radial + m.n_descriptor_angular

    sigma_w0 = aug.restart_parameters['ann_sigma'][s]['w0']
    # Existing block: byte-identical, untouched
    np.testing.assert_array_equal(
        sigma_w0[:old_n, :old_n_desc], m.restart_parameters['ann_sigma'][s]['w0']
    )
    # New rows: unset (NaN)
    assert np.all(np.isnan(sigma_w0[old_n:, :]))

    sigma_b0 = aug.restart_parameters['ann_sigma'][s]['b0']
    np.testing.assert_array_equal(sigma_b0[:old_n, :], m.restart_parameters['ann_sigma'][s]['b0'])
    assert np.all(np.isnan(sigma_b0[old_n:, :]))

    sigma_w1 = aug.restart_parameters['ann_sigma'][s]['w1']
    np.testing.assert_array_equal(sigma_w1[:, :old_n], m.restart_parameters['ann_sigma'][s]['w1'])
    assert np.all(np.isnan(sigma_w1[:, old_n:]))

    # b1 scalar is global, not new: untouched
    assert aug.restart_parameters['ann_sigma']['b1'] == m.restart_parameters['ann_sigma']['b1']

    # one radial descriptor pair: unchanged dimensions → untouched
    pair = next(iter(m.restart_parameters['radial_descriptor_mu']))
    np.testing.assert_array_equal(
        aug.restart_parameters['radial_descriptor_sigma'][pair],
        m.restart_parameters['radial_descriptor_sigma'][pair],
    )

    # write_restart refuses to write while unset sigma remain
    with pytest.raises(ValueError, match='NaN'):
        aug.write_restart('/dev/null')

    # set_restart_sigma() fills only the new (NaN) entries by default
    sigma_factor, sigma_floor = 0.1, 1e-6
    filled = aug.set_restart_sigma(factor=sigma_factor, floor=sigma_floor)
    filled_w0 = filled.restart_parameters['ann_sigma'][s]['w0']
    np.testing.assert_array_equal(
        filled_w0[:old_n, :old_n_desc], m.restart_parameters['ann_sigma'][s]['w0']
    )
    mu_w0_new_rows = filled.restart_parameters['ann_mu'][s]['w0'][old_n:, :]
    np.testing.assert_allclose(
        filled_w0[old_n:, :], np.maximum(sigma_floor, sigma_factor * np.abs(mu_w0_new_rows))
    )


def test_augment_errors_no_restart():
    """augment() raises if restart is not loaded."""
    m = read_model(NEP4_FILE)  # no restart
    with pytest.raises(ValueError, match='restart_parameters'):
        m.augment(n_neuron=40)


def test_augment_errors_shrink_neurons():
    m = _load_nep4()
    with pytest.raises(ValueError, match='n_neuron'):
        m.augment(n_neuron=m.n_neuron - 1)


def test_augment_errors_disable_descriptor():
    m = _load_nep4()
    # l_max_4b is 2, so passing l_max_4b=1 (shrink) should raise
    with pytest.raises(ValueError, match='l_max_4b'):
        m.augment(l_max_4b=1)


def test_augment_errors_disable_q_flag():
    m = _load_nep4()
    m.has_q_112 = 1  # manually enable it
    with pytest.raises(ValueError, match='has_q_112'):
        m.augment(has_q_112=False)


HAS_Q_FLAGS = ['has_q_112', 'has_q_123', 'has_q_233', 'has_q_134']


@pytest.mark.parametrize('name', HAS_Q_FLAGS)
@pytest.mark.parametrize('disable', [False, 0, np.False_])
def test_augment_errors_disable_q_flag_by_truth_value(name, disable):
    m = _load_nep4().augment(**{name: True})
    with pytest.raises(ValueError, match=f'Cannot disable {name}'):
        m.augment(**{name: disable})


@pytest.mark.parametrize('name', HAS_Q_FLAGS)
@pytest.mark.parametrize('enable', [True, 1, 2, -1, 0.5, np.True_, np.int64(1)])
def test_augment_enables_q_flag_by_truth_value(name, enable):
    m = _load_nep4()
    aug = m.augment(**{name: enable})
    assert getattr(aug, name) == 1
    assert aug.n_descriptor_angular == m.n_descriptor_angular + m.n_max_angular + 1


@pytest.mark.parametrize('l_max_5b', [True, 1.0, np.float64(1.0), '1'])
def test_augment_errors_l_max_5b_not_an_integer(l_max_5b):
    with pytest.raises(ValueError, match='l_max_5b must be a non-negative integer'):
        _load_nep4().augment(l_max_5b=l_max_5b)


ALL_HIGHER_BODY_TERMS = dict(l_max_5b=1, has_q_112=True, has_q_123=True, has_q_233=True,
                             has_q_134=True)


def test_augment_errors_too_many_descriptor_components():
    """augment() refuses a model with more than 150 descriptor components, which neither the
    gpumd executable of GPUMD nor CPUNEP can evaluate."""
    m = read_model('tests/nep_models/nep4_dipole_Christian.txt').set_restart_sigma()
    assert m.augment(**ALL_HIGHER_BODY_TERMS).n_descriptor_angular == 90
    # No fixture reaches the limit through augment, so the header is edited. The descriptor
    # then has 61 radial components.
    m.n_max_radial, m.n_descriptor_radial = 60, 61
    with pytest.raises(ValueError, match='151 descriptor components, 90 of them angular'):
        m.augment(**ALL_HIGHER_BODY_TERMS)


def test_augment_errors_too_many_angular_descriptor_components():
    """augment() refuses a model with more than 135 angular descriptor components."""
    m = _load_nep4()
    # No fixture reaches the limit through augment, so the header is edited. The descriptor
    # then has 5 radial and 10 * 14 = 140 angular components.
    m.l_max_3b, m.n_max_angular = 8, 9
    with pytest.raises(ValueError, match='145 descriptor components, 140 of them angular'):
        m.augment(**ALL_HIGHER_BODY_TERMS)


def test_augment_errors_charge_head_on_charge_model():
    """Applying charge_head=True to an already-charged model raises."""
    m = _load_nep4()
    charge_model = m.augment(charge_head=True)
    with pytest.raises(ValueError, match='potential_with_charges'):
        charge_model.augment(charge_head=True)


def test_augment_errors_wrong_version():
    """augment() raises for a model whose version is not 4."""
    m = _load_nep4()
    m.version = 5
    with pytest.raises(ValueError, match='version'):
        m.augment(n_neuron=40)


def test_augment_errors_shrink_l_max_5b():
    """augment() raises when l_max_5b target is smaller than current."""
    m = _load_nep4()
    m_5b = m.augment(l_max_5b=1)
    with pytest.raises(ValueError, match='l_max_5b'):
        m_5b.augment(l_max_5b=0)


def test_augment_stores_l_max_5b_as_flag():
    """GPUMD and CPUNEP test the five-body term for truth, so augment() stores it as 1."""
    m = _load_nep4()
    aug = m.augment(l_max_5b=3)
    assert aug.l_max_5b == 1
    assert aug.n_descriptor_angular == m.n_descriptor_angular + m.n_max_angular + 1


def test_augment_compares_l_max_5b_as_flag():
    """augment() accepts any true l_max_5b on a model that holds another true value, as nep
    writes one from nep.in unchanged."""
    m = _load_nep4().augment(l_max_5b=1)
    m.l_max_5b = 3
    aug = m.augment(l_max_5b=1)
    assert aug.l_max_5b == 1
    assert aug.n_descriptor_angular == m.n_descriptor_angular


def test_augment_expand_neurons_charge_model():
    """Expanding neurons on an already-charged model covers the w1_charge code paths."""
    m = _load_nep4()
    charge = m.augment(charge_head=True)
    expanded = charge.augment(n_neuron=charge.n_neuron + 5)
    assert expanded.n_neuron == charge.n_neuron + 5
    for s in charge.types:
        assert expanded.ann_parameters[s]['w1_charge'].shape == (expanded.n_neuron,)
        assert np.all(expanded.ann_parameters[s]['w1_charge'][charge.n_neuron :] == 0.0)


# ---------------------------------------------------------------------------
# remove_species(), new behavior tests
# ---------------------------------------------------------------------------


def test_remove_species_returns_new_model():
    """remove_species() must not mutate the source model."""
    m = _load_nep4()
    old_types = m.types
    result = m.remove_species(['Te'])
    assert m.types == old_types  # source unchanged
    assert 'Te' not in result.types


def test_remove_species_charge_model_parameter_counts(tmp_path):
    """remove_species() on a potential_with_charges model must use correct n_ann_parameters."""
    m = _load_nep4()
    charge = m.augment(charge_head=True)

    reduced = charge.remove_species(['Te'])

    assert reduced.model_type == 'potential_with_charges'
    n_types = len(reduced.types)
    n_desc = reduced.n_descriptor_radial + reduced.n_descriptor_angular
    expected_ann = (
        (n_desc + 1) * reduced.n_neuron + 2 * reduced.n_neuron
    ) * n_types + 2
    assert reduced.n_ann_parameters == expected_ann
    assert (
        reduced.n_parameters == expected_ann + reduced.n_descriptor_parameters + n_desc
    )

    # roundtrip
    nep_out = str(tmp_path / 'reduced_charge.txt')
    restart_out = str(tmp_path / 'reduced_charge.restart')
    reduced.write(nep_out)
    reduced.set_restart_sigma().write_restart(restart_out)
    from calorine.nep import read_model as _rm

    m2 = _rm(nep_out, restart_file=restart_out)
    assert m2.n_parameters == reduced.n_parameters
    assert m2.model_type == 'potential_with_charges'


def test_remove_species_typewise_cutoffs():
    """remove_species() on a typewise-cutoff model keeps the cutoffs of the remaining species,
    as global cutoffs for a single species."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    assert isinstance(m.radial_cutoff, list)
    te_index = list(m.types).index('Te')
    pb_index = list(m.types).index('Pb')
    te_rc = m.radial_cutoff[te_index]
    pb_rc = m.radial_cutoff[pb_index]

    result = m.remove_species(['Te'])

    assert result.radial_cutoff == pb_rc  # Pb keeps its own cutoff, not Te's
    assert result.radial_cutoff != te_rc or te_rc == pb_rc


def test_remove_species_typewise_cutoffs_roundtrip(tmp_path):
    """Write and re-read a typewise-cutoff model after species removal."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    reduced = m.remove_species(['Te'])
    nep_out = str(tmp_path / 'reduced_tw.txt')
    reduced.write(nep_out)
    from calorine.nep import read_model as _rm

    m2 = _rm(nep_out)
    assert m2.types == reduced.types
    assert m2.radial_cutoff == reduced.radial_cutoff
    assert m2.n_parameters == reduced.n_parameters


def test_remove_species_restart_untouched_by_default():
    """remove_species() must leave surviving mu/sigma exactly as they were."""
    m = _load_nep4()
    result = m.remove_species(['Te'])
    s = 'Pb'
    np.testing.assert_array_equal(
        result.restart_parameters['ann_mu'][s]['w0'], m.restart_parameters['ann_mu'][s]['w0']
    )
    np.testing.assert_array_equal(
        result.restart_parameters['ann_sigma'][s]['w0'],
        m.restart_parameters['ann_sigma'][s]['w0'],
    )


def test_remove_species_then_reopen_sigma():
    """set_restart_sigma(target='all') explicitly re-opens surviving sigma."""
    sigma_factor, sigma_floor = 0.1, 1e-6
    m = _load_nep4()
    result = m.remove_species(['Te']).set_restart_sigma(
        factor=sigma_factor, floor=sigma_floor, target='all'
    )
    s = 'Pb'
    mu_w0 = m.restart_parameters['ann_mu'][s]['w0']
    sigma_w0 = result.restart_parameters['ann_sigma'][s]['w0']
    expected = np.maximum(sigma_floor, sigma_factor * np.abs(mu_w0))
    np.testing.assert_allclose(sigma_w0, expected)


# ---------------------------------------------------------------------------
# keep_species() tests
# ---------------------------------------------------------------------------


def test_keep_species_basic():
    """keep_species(['Te']) retains only Te, drops Pb; source is unchanged."""
    m = _load_nep4()
    result = m.keep_species(['Te'])

    assert result.types == ('Te',)
    assert result.n_parameters < m.n_parameters
    # Source unchanged
    assert m.types == ('Te', 'Pb')


def test_keep_species_equivalent_to_remove():
    """keep_species(['Te']) and remove_species(['Pb']) produce identical models."""
    m = _load_nep4()
    by_keep = m.keep_species(['Te'])
    by_remove = m.remove_species(['Pb'])

    assert by_keep.types == by_remove.types
    assert by_keep.n_parameters == by_remove.n_parameters
    assert set(by_keep.ann_parameters.keys()) == set(by_remove.ann_parameters.keys())


def test_keep_species_invalid():
    """Requesting a species not in the model raises ValueError."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='not in model'):
        m.keep_species(['Au'])


# ---------------------------------------------------------------------------
# reorder() tests
# ---------------------------------------------------------------------------


def test_reorder_returns_new_model():
    """reorder() must not mutate the source model."""
    m = _load_nep4()
    old_types = m.types
    result = m.reorder(['Pb', 'Te'])
    assert m.types == old_types  # source unchanged
    assert result.types == ('Pb', 'Te')


@pytest.mark.parametrize('order', [['Pb', 'Au'], ['Pb'], ['Pb', 'Pb']])
def test_reorder_invalid_permutation(order):
    """reorder() rejects inputs that are not a permutation of the current species."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='permutation'):
        m.reorder(order)


def test_reorder_typewise_cutoffs():
    """reorder() on a typewise-cutoff model must permute the cutoff lists to match."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    assert isinstance(m.radial_cutoff, list)
    assert m.types == ('Te', 'Pb')
    te_rc, pb_rc = m.radial_cutoff
    te_ac, pb_ac = m.angular_cutoff

    result = m.reorder(['Pb', 'Te'])

    assert result.types == ('Pb', 'Te')
    assert result.radial_cutoff == [pb_rc, te_rc]
    assert result.angular_cutoff == [pb_ac, te_ac]


def test_reorder_typewise_cutoffs_roundtrip(tmp_path):
    """Write and re-read a typewise-cutoff model after reordering."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    reordered = m.reorder(['Pb', 'Te'])
    nep_out = str(tmp_path / 'reordered_tw.txt')
    reordered.write(nep_out)

    m2 = read_model(nep_out)
    assert m2.types == reordered.types
    assert m2.radial_cutoff == reordered.radial_cutoff
    assert m2.angular_cutoff == reordered.angular_cutoff
    assert m2.n_parameters == reordered.n_parameters


@pytest.mark.parametrize('charge_mode', [1, 2])
def test_reorder_charge_model_header_roundtrip(tmp_path, charge_mode):
    """reorder() on a qNEP model must retain charge_mode and reflect the new species order."""
    nep_file = f'tests/nep_models/nep_cm{charge_mode}.txt'
    m = read_model(nep_file)
    assert m.types == ('Ba', 'Ti', 'O')

    reordered = m.reorder(['O', 'Ti', 'Ba'])
    new_nep = tmp_path / 'nep.txt'
    reordered.write(new_nep)

    lines = new_nep.read_text().splitlines()
    assert lines[0] == 'nep 3 O Ti Ba'
    assert lines[2] == f'model qnep{charge_mode}'


# ---------------------------------------------------------------------------
# add_species() tests
# ---------------------------------------------------------------------------


def test_add_species_basic():
    """Adding a species grows types, ANN, descriptor weights, and parameter counts."""
    m = _load_nep4()
    new = m.add_species(['Bi'])

    assert 'Bi' in new.types
    assert len(new.types) == len(m.types) + 1
    assert 'Bi' in new.ann_parameters
    n_desc = m.n_descriptor_radial + m.n_descriptor_angular
    assert new.ann_parameters['Bi']['w0'].shape == (m.n_neuron, n_desc)
    assert new.ann_parameters['Bi']['b0'].shape == (m.n_neuron, 1)
    assert new.ann_parameters['Bi']['w1'].shape == (1, m.n_neuron)
    # New weights are random in [-1, 1], not all zero
    assert np.all(np.abs(new.ann_parameters['Bi']['w0']) <= 1.0)
    assert not np.all(new.ann_parameters['Bi']['w0'] == 0.0)


def test_add_species_descriptor_pairs():
    """All new (species1, species2) descriptor pairs are created."""
    m = _load_nep4()
    new = m.add_species(['Bi'])

    old_types = list(m.types)
    all_types = old_types + ['Bi']
    for s1 in all_types:
        for s2 in all_types:
            assert (s1, s2) in new.radial_descriptor_weights
            assert (s1, s2) in new.angular_descriptor_weights
    # Existing pairs unchanged
    for s1 in old_types:
        for s2 in old_types:
            np.testing.assert_array_equal(
                new.radial_descriptor_weights[(s1, s2)],
                m.radial_descriptor_weights[(s1, s2)],
            )


def test_add_species_parameter_counts():
    """n_ann_parameters and n_parameters are correct after adding a species."""
    m = _load_nep4()
    new = m.add_species(['Bi'])

    n_types = len(new.types)
    n_desc = m.n_descriptor_radial + m.n_descriptor_angular
    expected_ann = ((n_desc + 1 + 1) * m.n_neuron) * n_types + 1
    assert new.n_ann_parameters == expected_ann
    expected_desc = n_types**2 * (
        (m.n_max_radial + 1) * (m.n_basis_radial + 1)
        + (m.n_max_angular + 1) * (m.n_basis_angular + 1)
    )
    assert new.n_descriptor_parameters == expected_desc
    assert new.n_parameters == expected_ann + expected_desc + n_desc


@pytest.mark.parametrize('loader', [_load_nep4, _load_qnep_bto], ids=['nep4_PbTe', 'qnep_BTO'])
def test_add_species_restart_sigma(loader):
    """New species get unset (NaN) sigma; existing species are untouched.
    Parametrized over a binary potential model and a ternary charge model so the
    per-species loops are not only ever exercised with two species."""
    m = loader()
    new = m.add_species(['Bi'], seed=0)

    # New species' sigma is unset
    assert np.all(np.isnan(new.restart_parameters['ann_sigma']['Bi']['w0']))
    assert np.all(np.isnan(new.restart_parameters['ann_sigma']['Bi']['w1']))

    # Existing species' mu/sigma are untouched
    s = m.types[0]
    np.testing.assert_array_equal(
        new.restart_parameters['ann_mu'][s]['w0'], m.restart_parameters['ann_mu'][s]['w0']
    )
    np.testing.assert_array_equal(
        new.restart_parameters['ann_sigma'][s]['w0'], m.restart_parameters['ann_sigma'][s]['w0']
    )

    # write_restart refuses to write while the new species' sigma is unset
    with pytest.raises(ValueError, match='NaN'):
        new.write_restart('/dev/null')

    # set_restart_sigma() fills only the new (unset) entries by default
    sigma_factor, sigma_floor = 0.1, 1e-6
    filled = new.set_restart_sigma(factor=sigma_factor, floor=sigma_floor)
    mu_w0_bi = filled.restart_parameters['ann_mu']['Bi']['w0']
    np.testing.assert_allclose(
        filled.restart_parameters['ann_sigma']['Bi']['w0'],
        np.maximum(sigma_floor, sigma_factor * np.abs(mu_w0_bi)),
    )
    np.testing.assert_array_equal(
        filled.restart_parameters['ann_sigma'][s]['w0'], m.restart_parameters['ann_sigma'][s]['w0']
    )


def test_add_species_mu_random():
    """New species mu values are uniform in [-1, 1]; seed makes them reproducible."""
    m = _load_nep4()

    # With a fixed seed, two calls produce identical mu arrays
    a = m.add_species(['Bi'], seed=42)
    b = m.add_species(['Bi'], seed=42)
    np.testing.assert_array_equal(
        a.ann_parameters['Bi']['w0'],
        b.ann_parameters['Bi']['w0'],
    )

    # With a different seed, values differ
    c = m.add_species(['Bi'], seed=99)
    assert not np.allclose(a.ann_parameters['Bi']['w0'], c.ann_parameters['Bi']['w0'])

    # Values are in [-1, 1]
    w0 = a.ann_parameters['Bi']['w0']
    assert np.all(w0 >= -1.0) and np.all(w0 <= 1.0)

    # mu and the parameter arrays are consistent
    np.testing.assert_array_equal(
        a.ann_parameters['Bi']['w0'],
        a.restart_parameters['ann_mu']['Bi']['w0'],
    )


def test_add_species_preserves_source():
    """add_species() must not mutate the source model."""
    m = _load_nep4()
    old_types = m.types
    old_params = m.n_parameters
    _ = m.add_species(['Bi'])
    assert m.types == old_types
    assert m.n_parameters == old_params
    assert 'Bi' not in m.ann_parameters


def test_add_species_write_read_roundtrip(tmp_path):
    """Writing and re-reading an add_species model gives consistent counts."""
    m = _load_nep4()
    new = m.add_species(['Bi']).set_restart_sigma()

    nep_out = str(tmp_path / 'add.txt')
    restart_out = str(tmp_path / 'add.restart')
    new.write(nep_out)
    new.write_restart(restart_out)

    from calorine.nep import read_model as _rm

    m2 = _rm(nep_out, restart_file=restart_out)
    assert m2.types == new.types
    assert m2.n_parameters == new.n_parameters
    assert m2.n_ann_parameters == new.n_ann_parameters
    for s in new.types:
        np.testing.assert_allclose(
            m2.ann_parameters[s]['w0'],
            new.ann_parameters[s]['w0'],
            rtol=1e-6,
        )


def test_add_species_then_remove_roundtrip():
    """add_species followed by remove_species restores the original counts."""
    m = _load_nep4()
    new = m.add_species(['Bi']).remove_species(['Bi'])
    assert new.types == m.types
    assert new.n_parameters == m.n_parameters
    assert new.n_ann_parameters == m.n_ann_parameters


def test_add_species_charge_model():
    """Adding a species to a charge model creates w1_charge for the new species."""
    m = _load_nep4()
    charge = m.augment(charge_head=True)
    new = charge.add_species(['Bi'])

    assert new.model_type == 'potential_with_charges'
    assert 'w1_charge' in new.ann_parameters['Bi']
    assert np.all(new.ann_parameters['Bi']['w1_charge'] == 0.0)
    assert new.ann_parameters['Bi']['w1'].ndim == 1


def test_add_species_typewise_cutoffs():
    """add_species with typewise cutoffs appends the new cutoff correctly."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    assert isinstance(m.radial_cutoff, list)
    new = m.add_species(['Bi'], radial_cutoff=7.5, angular_cutoff=5.0)
    assert isinstance(new.radial_cutoff, list)
    assert len(new.radial_cutoff) == len(m.types) + 1
    assert new.radial_cutoff[-1] == 7.5
    assert new.angular_cutoff[-1] == 5.0


def test_add_species_cutoffs_turn_global_cutoffs_typewise():
    """add_species with cutoffs turns global cutoffs into typewise cutoffs."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    reduced = m.keep_species(['Pb'])
    assert reduced.radial_cutoff == 6.0
    new = reduced.add_species(['Bi'], radial_cutoff=7.5, angular_cutoff=5.0)
    assert new.radial_cutoff == [6.0, 7.5]
    assert new.angular_cutoff == [3.0, 5.0]

    m = _load_nep4()
    assert m.add_species(['Bi']).radial_cutoff == 8.0
    new = m.add_species(['Bi'], radial_cutoff=7.5, angular_cutoff=5.0)
    assert new.radial_cutoff == [8.0, 8.0, 7.5]
    assert new.angular_cutoff == [4.0, 4.0, 5.0]


def test_add_species_errors_one_cutoff():
    m = _load_nep4()
    with pytest.raises(ValueError, match='both radial_cutoff and angular_cutoff'):
        m.add_species(['Bi'], radial_cutoff=7.5)


def test_add_species_errors_already_present():
    m = _load_nep4()
    with pytest.raises(ValueError, match='already in the model'):
        m.add_species(['Te'])


def test_add_species_errors_no_restart():
    m = read_model(NEP4_FILE)  # no restart
    with pytest.raises(ValueError, match='restart_parameters'):
        m.add_species(['Bi'])


def test_add_species_errors_wrong_version():
    m = _load_nep4()
    m.version = 3
    with pytest.raises(ValueError, match='NEP4'):
        m.add_species(['Bi'])


def test_remove_species_flexible_zbl_incomplete_table(tmp_path):
    """remove_species() drops the pairs of the removed species and leaves the validation of
    the table to the writers."""
    model = read_model(_three_species_flexible_zbl_file(tmp_path))
    del model.zbl_parameters[('Ba', 'O')]
    removed = model.remove_species(['Ti'])
    assert list(removed.zbl_parameters) == [('Ba', 'Ba'), ('O', 'O')]
    with pytest.raises(ValueError, match='no entry for the pair Ba-O'):
        removed.write(str(tmp_path / 'nep.txt'))


def test_add_species_errors_flexible_zbl():
    m = read_model(FLEXIBLE_ZBL_FILE)
    with pytest.raises(ValueError, match='flexible ZBL'):
        m.add_species(['O'])


def test_add_species_errors_typewise_without_cutoffs():
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    with pytest.raises(ValueError, match='typewise cutoffs'):
        m.add_species(['Bi'])


def test_add_species_errors_typewise_wrong_length():
    """add_species raises when cutoff list length does not match species count."""
    m = read_model(
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
        restart_file=NEP4_RESTART,
    )
    with pytest.raises(ValueError, match='Length'):
        m.add_species(['Bi', 'Sb'], radial_cutoff=[7.5], angular_cutoff=[5.0, 5.0])


# ---------------------------------------------------------------------------
# training_parameters() tests
# ---------------------------------------------------------------------------


def test_training_parameters_basic():
    """training_parameters() returns correct architecture fields for a plain model."""
    m = read_model(NEP4_FILE)
    p = m.training_parameters
    assert p['version'] == 4
    assert p['neuron'] == m.n_neuron
    assert p['n_max'] == [m.n_max_radial, m.n_max_angular]
    assert p['basis_size'] == [m.n_basis_radial, m.n_basis_angular]
    assert p['type'] == [len(m.types)] + list(m.types)
    assert p['cutoff'] == [m.radial_cutoff, m.angular_cutoff]
    assert p['l_max'][0] == m.l_max_3b
    assert 'zbl' not in p


def test_training_parameters_l_max_trailing_zeros():
    """Trailing zeros in l_max are stripped (l_max_5b=0 and has_q_*=0 not emitted)."""
    m = read_model(NEP4_FILE)  # l_max_4b=2, l_max_5b=0, has_q_*=0
    p = m.training_parameters
    assert p['l_max'] == [m.l_max_3b, m.l_max_4b]  # trailing zero stripped


def test_training_parameters_keeps_a_zero_four_body_term():
    """A zero l_max_4b is written, since nep includes the four-body term unless told otherwise."""
    m = _load_nep4().prune(l_max_4b=0)
    assert m.training_parameters['l_max'] == [m.l_max_3b, 0]


def test_training_parameters_after_augment():
    """training_parameters() reflects augmented architecture."""
    m = _load_nep4()
    aug = m.augment(n_neuron=40, l_max_5b=1)
    p = aug.training_parameters
    assert p['neuron'] == 40
    assert p['l_max'] == [aug.l_max_3b, aug.l_max_4b, 1]


def test_training_parameters_has_q_flags():
    """has_q_* flags appear in l_max when enabled."""
    m = _load_nep4()
    aug = m.augment(has_q_112=True)
    p = aug.training_parameters
    assert p['l_max'] == [aug.l_max_3b, aug.l_max_4b, aug.l_max_5b, 1]


def test_training_parameters_after_add_species():
    """training_parameters() reflects new species after add_species."""
    m = _load_nep4()
    new = m.add_species(['Bi'])
    p = new.training_parameters
    assert p['type'] == [3, 'Te', 'Pb', 'Bi']


def test_training_parameters_typewise_cutoffs():
    """training_parameters() returns interleaved per-type cutoffs for typewise models."""
    m = read_model('tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt')
    p = m.training_parameters
    expected = []
    for rc, ac in zip(m.radial_cutoff, m.angular_cutoff):
        expected += [rc, ac]
    assert p['cutoff'] == expected


def test_training_parameters_zbl():
    """training_parameters() includes zbl when model has ZBL potential.

    The nep.in `zbl` keyword takes a single outer-cutoff value (the inner
    cutoff is always half of it), not the (inner, outer) pair stored in
    Model.zbl.
    """
    m = read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt')
    p = m.training_parameters
    assert 'zbl' in p
    assert p['zbl'] == m.zbl[1]


def test_training_parameters_roundtrip(tmp_path):
    """Write nep.in via write_nepfile(training_parameters()), read back and compare."""
    from calorine.nep import read_nepfile

    m = _load_nep4()
    p = m.training_parameters
    write_nepfile(str(tmp_path / 'nep.in'), p)
    p2 = read_nepfile(str(tmp_path / 'nep.in'))
    assert p2['neuron'] == m.n_neuron
    assert p2['version'] == m.version
    assert int(p2['type'][0]) == len(m.types)
    assert p2['n_max'] == [m.n_max_radial, m.n_max_angular]


@pytest.mark.parametrize('filename, expected', [
    ('tests/nep_models/nep4_PbTe.txt', 0),
    ('tests/nep_models/qnep_BTO.txt', 0),
    ('tests/nep_models/nep4_dipole_water.txt', 1),
    ('tests/nep_models/nep4_polarizability_water.txt', 2),
    ('tests/nep_models/nep4_temperature_AuCu.txt', 3),
    ('tests/nep_models/nep4_zbl_temperature_AuCu.txt', 3),
])
def test_training_parameters_model_type(filename, expected):
    """model_type is emitted as the integer that nep.in expects."""
    assert read_model(filename).training_parameters['model_type'] == expected


def test_training_parameters_unknown_model_type_raises():
    """An unrecognized model_type is reported rather than written out as a wrong value."""
    m = _load_nep4()
    m.model_type = 'something_else'
    with pytest.raises(ValueError, match='Unknown model_type'):
        m.training_parameters


def test_training_parameters_charge_mode():
    """charge_mode is emitted for a charge-aware model and omitted otherwise."""
    assert read_model('tests/nep_models/qnep_BTO.txt').training_parameters['charge_mode'] == 1
    assert 'charge_mode' not in read_model(NEP4_FILE).training_parameters


def test_training_parameters_type_precedes_cutoff():
    """cutoff is sized by the number of types, so type has to be written first."""
    keys = list(read_model('tests/nep_models/qnep_BTO.txt').training_parameters)
    assert keys.index('type') < keys.index('cutoff')


def test_training_parameters_use_typewise_cutoff_zbl():
    """A typewise cutoff factor on the zbl line becomes use_typewise_cutoff_zbl."""
    p = read_model('tests/nep_models/nep4_v3.8_CH_zbl_typewise.txt').training_parameters
    assert p['zbl'] == 2
    assert p['use_typewise_cutoff_zbl'] == 0.7
    p = read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt').training_parameters
    assert 'use_typewise_cutoff_zbl' not in p


def test_training_parameters_flexible_zbl():
    """The zbl keyword enables ZBL, and nep requires a value from 1 to 4 Å, which it does not
    use when zbl.in is present, so the value does not depend on the table."""
    m = read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt')
    m.zbl = (0.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        p = m.training_parameters
    assert p['zbl'] == 2.0


def test_training_parameters_inconsistent_zbl_cutoffs_warn():
    """nep.in ties the inner ZBL cutoff to half the outer one, so a model that
    does not follow that relation cannot be reproduced exactly."""
    m = read_model('tests/nep_models/nep4_v3.8_CH_zbl.txt')
    m.zbl = (1.5, 2.0)
    with pytest.warns(UserWarning, match='not expressible in nep.in'):
        p = m.training_parameters
    assert p['zbl'] == 2.0


_ALWAYS_WRITTEN_KEYWORDS = {'version', 'model_type', 'type', 'cutoff', 'n_max', 'basis_size',
                            'l_max', 'neuron'}


@pytest.mark.parametrize('filename, optional', [
    ('tests/nep_models/nep4_PbTe.txt', set()),
    ('tests/nep_models/qnep_BTO.txt', {'charge_mode'}),
    ('tests/nep_models/nep4_v3.8_CH_zbl.txt', {'zbl'}),
    ('tests/nep_models/nep4_v3.8_CH_zbl_typewise.txt', {'zbl', 'use_typewise_cutoff_zbl'}),
    ('tests/nep_models/nep4_vdw_PbTe.txt', {'vdw'}),
    ('tests/nep_models/nep4_zbl_vdw_PbTe.txt', {'zbl', 'vdw'}),
    ('tests/nep_models/nep4_temperature_AuCu.txt', set()),
    ('tests/nep_models/nep4_zbl_temperature_AuCu.txt', {'zbl'}),
    ('tests/nep_models/nep4_two_layers_AuCu.txt', set()),
    ('tests/nep_models/nep4_zbl_two_layers_AuCu.txt', {'zbl'}),
])
def test_training_parameters_covers_every_checked_keyword(filename, optional):
    """training_parameters covers every nep.in keyword that the nep executable compares
    against the nep.txt header, so a file written from it cannot be flagged as inconsistent.

    The reference is Parameters::compare_with_nep_txt in src/main_nep/parameters.cu of GPUMD.
    The cases below cover the keywords that are always written together with each of the
    optional ones, and nothing beyond them, so a keyword that stops being written or that
    starts being written for the wrong kind of model is caught here.
    """
    p = read_model(filename).training_parameters
    assert set(p) == _ALWAYS_WRITTEN_KEYWORDS | optional


def test_training_parameters_vdw():
    """A van der Waals model writes vdw 1."""
    assert read_model('tests/nep_models/nep4_vdw_PbTe.txt').training_parameters['vdw'] == 1


def test_training_parameters_charge_vdw(tmp_path):
    """A combined charge and van der Waals model writes charge_vdw 1, and no charge_mode,
    which nep rejects together with it."""
    _write_charge_vdw_model(tmp_path / 'nep.txt')
    p = read_model(tmp_path / 'nep.txt').training_parameters
    assert set(p) == _ALWAYS_WRITTEN_KEYWORDS | {'charge_vdw'}
    assert p['charge_vdw'] == 1
    assert p['model_type'] == 0


def test_write_nepfile_drops_vdw_keywords_of_another_model(tmp_path):
    """vdw and charge_vdw describe the model, so a value for a model without the van der
    Waals term is dropped with a warning."""
    from calorine.nep import read_nepfile

    with pytest.warns(UserWarning) as record:
        _load_nep4().write_nepfile(str(tmp_path / 'nep.in'), {'vdw': 1, 'charge_vdw': 1})
    message = get_warning_messages(record)[0]
    assert 'vdw: 1 -> dropped, this model has no vdw' in message
    assert 'charge_vdw: 1 -> dropped, this model has no charge_vdw' in message
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert 'vdw' not in written
    assert 'charge_vdw' not in written


# ---------------------------------------------------------------------------
# write_nepfile() tests
# ---------------------------------------------------------------------------


def test_write_nepfile_model_parameters_only(tmp_path):
    """Without any training parameters the file holds exactly the model keywords."""
    from calorine.nep import read_nepfile

    m = _load_nep4()
    m.write_nepfile(str(tmp_path / 'nep.in'))
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert set(written) == set(m.training_parameters)
    assert written['neuron'] == m.n_neuron
    assert written['type'] == [len(m.types)] + list(m.types)


def test_write_nepfile_keeps_training_parameters(tmp_path):
    """Parameters that do not describe the model are passed through unchanged."""
    from calorine.nep import read_nepfile

    m = _load_nep4()
    parameters = {'generation': 50000, 'batch': 1000, 'lambda_e': 1.0, 'population': 60}
    m.write_nepfile(str(tmp_path / 'nep.in'), parameters)
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert written['generation'] == 50000
    assert written['batch'] == 1000
    assert written['lambda_e'] == 1.0
    assert written['population'] == 60
    assert written['neuron'] == m.n_neuron


def test_write_nepfile_overrides_model_parameters(tmp_path):
    """A model keyword taken from another nep.in is replaced by the value of the model."""
    from calorine.nep import read_nepfile

    m = _load_nep4()
    parameters = {'neuron': 100, 'cutoff': [6.0, 5.0], 'generation': 10}
    with pytest.warns(UserWarning, match='overridden by the model'):
        m.write_nepfile(str(tmp_path / 'nep.in'), parameters)
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert written['neuron'] == m.n_neuron != 100
    assert written['cutoff'] == [m.radial_cutoff, m.angular_cutoff]
    assert written['generation'] == 10


def test_write_nepfile_warning_names_both_values(tmp_path):
    """The warning states which keyword changed, from what, and to what."""
    m = _load_nep4()
    with pytest.warns(UserWarning) as record:
        m.write_nepfile(str(tmp_path / 'nep.in'), {'neuron': 100})
    message = get_warning_messages(record)[0]
    assert 'neuron: 100 -> 30' in message


def test_write_nepfile_drops_keyword_the_model_does_not_have(tmp_path):
    """A keyword that does not apply to this model is removed rather than carried over.

    This is the case that makes a hand-merged nep.in inconsistent most easily: the
    supplied file describes a model with ZBL or with charges and this one has neither.
    """
    from calorine.nep import read_nepfile

    m = _load_nep4()
    parameters = {'zbl': 2.0, 'charge_mode': [1], 'generation': 10}
    with pytest.warns(UserWarning) as record:
        m.write_nepfile(str(tmp_path / 'nep.in'), parameters)
    message = get_warning_messages(record)[0]
    assert 'zbl: 2.0 -> dropped, this model has no zbl' in message
    assert 'charge_mode: 1 -> dropped, this model has no charge_mode' in message
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert 'zbl' not in written
    assert 'charge_mode' not in written


def test_write_nepfile_no_warning_when_values_agree(tmp_path):
    """Reusing the nep.in of the very same model is silent, including 6 vs 6.0."""
    import warnings

    m = read_model('tests/nep_models/qnep_BTO.txt')
    parameters = dict(m.training_parameters)
    parameters['cutoff'] = [6, 6]  # written as 6.0 by the model
    parameters['generation'] = 10
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        m.write_nepfile(str(tmp_path / 'nep.in'), parameters)


def test_write_nepfile_replaces_mode_by_model_type(tmp_path):
    """A supplied `mode`, which the nep executable rejects, is written as `model_type` of the
    model."""
    from calorine.nep import read_nepfile

    m = read_model('tests/nep_models/nep4_dipole_water.txt')
    with pytest.warns(UserWarning, match='mode: 0 -> 1'):
        m.write_nepfile(str(tmp_path / 'nep.in'), {'mode': 0})
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert 'mode' not in written
    assert written['model_type'] == 1


def test_write_nepfile_keeps_flip_charge(tmp_path):
    """`charge_mode <mode> [flip_charge]` configures the model and the training run at once,
    so the mode comes from the model while flip_charge is kept."""
    from calorine.nep import read_nepfile

    m = read_model('tests/nep_models/qnep_BTO.txt')  # charge_mode 1
    with pytest.warns(UserWarning, match='charge_mode: 2 -> 1'):
        m.write_nepfile(str(tmp_path / 'nep.in'), {'charge_mode': [2, 1]})
    written = read_nepfile(str(tmp_path / 'nep.in'))
    assert written['charge_mode'] == [1, 1]


def test_write_nepfile_bare_use_typewise_cutoff_zbl_agrees_with_default(tmp_path):
    """The bare keyword requests the default factor of 0.7 and therefore does not conflict
    with a model that carries exactly that factor."""
    import warnings

    m = read_model('tests/nep_models/nep4_v3.8_CH_zbl_typewise.txt')
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        m.write_nepfile(str(tmp_path / 'nep.in'), {'use_typewise_cutoff_zbl': ''})


@pytest.mark.parametrize('model_l_max, supplied', [
    ((4, 2, 0), [4, 2, 0]),
    ((4, 2, 0), '4 2 0 0 0 0 0'),
    ((4, 2, 0), [4, 1]),
    ((4, 0, 0), [4, 0, 0]),
    ((4, 2, 1), [4, 1, 1, 0]),
    ((4, 2, 0), '+4 0x2'),
    ((8, 2, 0), '010 2'),
])
def test_write_nepfile_no_warning_for_l_max_nep_reads_alike(tmp_path, model_l_max, supplied):
    """`nep` reads the fields as C integers, pads the l_max line with its defaults and reads
    the four-body flag as a truth value, so these lines describe the same model."""
    import warnings

    m = _load_nep4()
    m.l_max_3b, m.l_max_4b, m.l_max_5b = model_l_max
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        m.write_nepfile(str(tmp_path / 'nep.in'), {'l_max': supplied})


@pytest.mark.parametrize('model_l_max, supplied, message', [
    ((4, 0, 0), [4], 'l_max: 4 -> 4 0'),
    ((4, 0, 0), [4, 0, 1], 'l_max: 4 0 1 -> 4 0'),
    ((4, 0, 0), [4, 'x'], 'l_max: 4 x -> 4 0'),
    ((4, 0, 0), [4.0, 0], r'l_max: 4\.0 0 -> 4 0'),
    ((4, 0, 0), '４ ０', 'l_max: ４ ０ -> 4 0'),
    ((8, 2, 0), '08 2', 'l_max: 08 2 -> 8 2'),
    ((4, 2, 1.0), '4 x', r'l_max: 4 x -> 4 2 1\.0'),
])
def test_write_nepfile_warns_for_l_max_nep_reads_differently(
        tmp_path, model_l_max, supplied, message):
    """A bare `l_max 4` includes the four-body term, and `nep` rejects a field that is not a
    C integer in ASCII digits, such as `4.0`, a fullwidth digit, or `08`."""
    m = _load_nep4()
    m.l_max_3b, m.l_max_4b, m.l_max_5b = model_l_max
    with pytest.warns(UserWarning, match=message):
        m.write_nepfile(str(tmp_path / 'nep.in'), {'l_max': supplied})


def test_write_nepfile_type_precedes_cutoff(tmp_path):
    """The nep executable rejects a cutoff line that precedes the type line, so the order
    has to hold even when the supplied parameters list cutoff first."""
    m = read_model('tests/nep_models/qnep_BTO.txt')
    parameters = {'cutoff': [6.0, 5.0], 'type': [3, 'O', 'Ti', 'Ba'], 'generation': 10}
    with pytest.warns(UserWarning, match='overridden by the model'):
        m.write_nepfile(str(tmp_path / 'nep.in'), parameters)
    keywords = [line.split()[0] for line in
                (tmp_path / 'nep.in').read_text().splitlines() if line.split()]
    assert keywords.index('type') < keywords.index('cutoff')


def test_write_nepfile_after_augment_is_consistent_with_nep_txt(tmp_path):
    """The nep.in and nep.txt written for an augmented model agree with each other, which
    is what the consistency check of the nep executable verifies."""
    from calorine.nep import read_nepfile

    m = _load_nep4()
    augmented = m.augment(n_neuron=40, l_max_5b=1)
    augmented.write(str(tmp_path / 'nep.txt'))
    augmented.write_nepfile(str(tmp_path / 'nep.in'))

    written = read_nepfile(str(tmp_path / 'nep.in'))
    from_nep_txt = read_model(str(tmp_path / 'nep.txt')).training_parameters
    for key, value in from_nep_txt.items():
        assert _same_nepfile_value(written[key], value), key
    assert written['neuron'] == 40
    assert written['l_max'][2] == 1


def test_write_nepfile_roundtrips_through_read_nepfile(tmp_path):
    """Reading back what was written reproduces the model keywords for every shipped model."""
    checked = 0
    for filename in sorted(Path('tests/nep_models').glob('*.txt')):
        try:
            model = read_model(str(filename))
        except ValueError:
            # nep4_old_style_polarizability_header.txt carries a header that read_model
            # rejects on purpose, so there is no model to write a nep.in for
            continue
        checked += 1
        model.write_nepfile(str(tmp_path / 'nep.in'))
        written = read_nepfile(str(tmp_path / 'nep.in'))
        for key, value in model.training_parameters.items():
            assert _same_nepfile_value(written[key], value), f'{filename.name}: {key}'
    assert checked > 10


@pytest.mark.parametrize('version', [1337, 3, 5])
def test_write_invalid_nep_version(tmp_path, version):
    """Should fail, raising a ValueError, for any NEP version other than 4, without
    truncating a pre-existing file at the target path."""
    m = read_model('tests/nep_models/qnep_BTO.txt')
    m.version = version
    target = tmp_path / 'fail.txt'
    target.write_text('pre-existing content')
    with pytest.raises(ValueError) as e:
        m.write(target)
    assert (
        f'Unsupported NEP version {version}; only NEP4 models are supported.'
        in str(e)
    )
    assert target.read_text() == 'pre-existing content'


# ---------------------------------------------------------------------------
# prune() tests
# ---------------------------------------------------------------------------

def test_prune_neurons_basic():
    """Pruning neurons reduces n_neuron, w0/b0/w1 shapes, and parameter counts."""
    m = _load_nep4()
    old_n = m.n_neuron          # 30
    new_n = old_n - 10          # 20
    n_desc = m.n_descriptor_radial + m.n_descriptor_angular

    pruned = m.prune(n_neuron=new_n)

    assert pruned.n_neuron == new_n
    for s in m.types:
        assert pruned.ann_parameters[s]['w0'].shape == (new_n, n_desc)
        assert pruned.ann_parameters[s]['b0'].shape == (new_n, 1)
        assert pruned.ann_parameters[s]['w1'].shape == (1, new_n)

    n_types = len(m.types)
    expected_ann = ((n_desc + 1 + 1) * new_n) * n_types + 1
    assert pruned.n_ann_parameters == expected_ann
    assert pruned.n_parameters == expected_ann + m.n_descriptor_parameters + n_desc


def test_prune_neurons_keeps_most_important():
    """Neurons are selected by importance score; least-important are dropped."""
    m = _load_nep4()
    # Zero out all weights, then give neuron 5 a dominant importance score
    for s in m.types:
        m.ann_parameters[s]['w0'][:] = 0.0
        m.ann_parameters[s]['w1'][:] = 0.0
        m.restart_parameters['ann_mu'][s]['w0'][:] = 0.0
        m.restart_parameters['ann_mu'][s]['w1'][:] = 0.0
    for s in m.types:
        m.ann_parameters[s]['w0'][5, 0] = 100.0
        m.ann_parameters[s]['w1'][0, 5] = 100.0
        m.restart_parameters['ann_mu'][s]['w0'][5, 0] = 100.0
        m.restart_parameters['ann_mu'][s]['w1'][0, 5] = 100.0

    pruned = m.prune(n_neuron=1)

    assert pruned.n_neuron == 1
    for s in pruned.types:
        assert pruned.ann_parameters[s]['w0'][0, 0] == 100.0


def test_prune_neurons_charge_model():
    """w1_charge is sliced together with w1 during neuron pruning."""
    m = _load_nep4()
    charge = m.augment(charge_head=True)
    new_n = charge.n_neuron - 5
    pruned = charge.prune(n_neuron=new_n)

    assert pruned.n_neuron == new_n
    for s in charge.types:
        assert pruned.ann_parameters[s]['w1'].shape == (new_n,)
        assert pruned.ann_parameters[s]['w1_charge'].shape == (new_n,)
        assert pruned.restart_parameters['ann_mu'][s]['w1_charge'].shape == (new_n,)


def test_prune_charge_model_importance_uses_w1_charge():
    """Neuron selection uses |w1| + |w1_charge|; a neuron survives via w1_charge alone."""
    m = _load_nep4()
    charge = m.augment(charge_head=True)

    # Zero all weights; give neuron 7 a dominant score only through w1_charge
    for s in charge.types:
        charge.ann_parameters[s]['w0'][:] = 0.0
        charge.ann_parameters[s]['w1'][:] = 0.0
        charge.ann_parameters[s]['w1_charge'][:] = 0.0
        charge.restart_parameters['ann_mu'][s]['w0'][:] = 0.0
        charge.restart_parameters['ann_mu'][s]['w1'][:] = 0.0
        charge.restart_parameters['ann_mu'][s]['w1_charge'][:] = 0.0
    for s in charge.types:
        charge.ann_parameters[s]['w0'][7, 0] = 1.0
        charge.ann_parameters[s]['w1_charge'][7] = 100.0
        charge.restart_parameters['ann_mu'][s]['w0'][7, 0] = 1.0
        charge.restart_parameters['ann_mu'][s]['w1_charge'][7] = 100.0

    pruned = charge.prune(n_neuron=1)

    assert pruned.n_neuron == 1
    for s in pruned.types:
        assert pruned.ann_parameters[s]['w1_charge'][0] == 100.0


def test_prune_disable_l_max_4b():
    """Setting l_max_4b=0 removes the 4-body descriptor block from w0 and q_scaler."""
    m = _load_nep4()   # l_max_4b=2
    n_per = m.n_max_angular + 1
    old_n_desc = m.n_descriptor_radial + m.n_descriptor_angular

    pruned = m.prune(l_max_4b=0)

    assert pruned.l_max_4b == 0
    new_n_desc = pruned.n_descriptor_radial + pruned.n_descriptor_angular
    assert new_n_desc == old_n_desc - n_per
    for s in m.types:
        assert pruned.ann_parameters[s]['w0'].shape[1] == new_n_desc
    assert len(pruned.q_scaler) == new_n_desc
    # q_scaler values for kept columns (radial + 3b prefix) match originals
    np.testing.assert_array_equal(pruned.q_scaler, list(m.q_scaler)[:new_n_desc])
    assert pruned.n_parameters == (
        pruned.n_ann_parameters + pruned.n_descriptor_parameters + new_n_desc
    )


@pytest.mark.parametrize('l_max_4b', [1, 0.0, False])
def test_prune_rejects_l_max_4b_other_than_0_or_2(l_max_4b):
    """nep writes the four-body term as a flag of 0 or 2, so no other value is accepted."""
    m = _load_nep4()   # l_max_4b=2
    with pytest.raises(ValueError, match='l_max_4b must be 0 or 2'):
        m.prune(l_max_4b=l_max_4b)


@pytest.mark.parametrize('four_body_flag', [1, 4])
def test_read_model_reads_a_nonzero_four_body_flag_as_2(tmp_path, four_body_flag):
    """A nonzero four-body field includes the four-body term, which nep writes as 2."""
    text = Path(NEP4_FILE).read_text()
    assert 'l_max 4 2 0' in text
    filename = tmp_path / 'nep.txt'
    filename.write_text(text.replace('l_max 4 2 0', f'l_max 4 {four_body_flag} 0', 1))
    m = read_model(str(filename))
    assert m.l_max_4b == 2
    m.write(str(tmp_path / 'written.txt'))
    assert 'l_max 4 2 0' in (tmp_path / 'written.txt').read_text()


def test_prune_disable_has_q_134():
    """Disabling has_q_134 removes the corresponding descriptor block."""
    m = _load_nep4()
    aug = m.augment(has_q_134=True)    # adds one descriptor block
    n_per = m.n_max_angular + 1
    old_n_desc = aug.n_descriptor_radial + aug.n_descriptor_angular

    pruned = aug.prune(has_q_134=False)

    assert pruned.has_q_134 == 0
    new_n_desc = pruned.n_descriptor_radial + pruned.n_descriptor_angular
    assert new_n_desc == old_n_desc - n_per
    for s in m.types:
        assert pruned.ann_parameters[s]['w0'].shape[1] == new_n_desc
    assert len(pruned.q_scaler) == new_n_desc


def test_prune_disable_multiple_terms():
    """Disabling 4b and has_q_134 simultaneously removes two descriptor blocks."""
    m = _load_nep4()
    aug = m.augment(has_q_134=True)    # m has l_max_4b=2; aug adds q134
    n_per = m.n_max_angular + 1
    old_n_desc = aug.n_descriptor_radial + aug.n_descriptor_angular

    pruned = aug.prune(l_max_4b=0, has_q_134=False)

    new_n_desc = pruned.n_descriptor_radial + pruned.n_descriptor_angular
    assert new_n_desc == old_n_desc - 2 * n_per
    assert pruned.l_max_4b == 0
    assert pruned.has_q_134 == 0
    for s in m.types:
        assert pruned.ann_parameters[s]['w0'].shape[1] == new_n_desc


def test_prune_charge_head():
    """Removing the charge head converts potential_with_charges -> potential."""
    m = _load_nep4()
    charge = m.augment(charge_head=True)

    pruned = charge.prune(charge_head=True)

    assert pruned.model_type == 'potential'
    assert pruned.charge_mode == 0
    assert pruned.sqrt_epsilon_infinity is None
    for s in m.types:
        assert pruned.ann_parameters[s]['w1'].ndim == 2
        assert pruned.ann_parameters[s]['w1'].shape == (1, m.n_neuron)
        assert 'w1_charge' not in pruned.ann_parameters[s]
    assert 'sqrt_epsilon_infinity' not in pruned.restart_parameters['ann_mu']
    assert 'sqrt_epsilon_infinity' not in pruned.restart_parameters['ann_sigma']


def test_prune_charge_head_write_read_roundtrip(tmp_path):
    """Writing and re-reading a charge-pruned model gives consistent parameter counts."""
    m = _load_nep4()
    pruned = m.augment(charge_head=True).prune(charge_head=True)

    nep_out = str(tmp_path / 'pruned_ch.txt')
    restart_out = str(tmp_path / 'pruned_ch.restart')
    pruned.write(nep_out)
    pruned.write_restart(restart_out)

    from calorine.nep import read_model as _rm
    m2 = _rm(nep_out, restart_file=restart_out)
    assert m2.model_type == 'potential'
    assert m2.charge_mode == 0
    assert m2.n_parameters == pruned.n_parameters
    assert m2.n_ann_parameters == pruned.n_ann_parameters
    for s in pruned.types:
        np.testing.assert_array_equal(m2.ann_parameters[s]['w1'], pruned.ann_parameters[s]['w1'])


def test_prune_source_immutable():
    """prune() must not mutate the source model."""
    m = _load_nep4()
    old_n_neuron = m.n_neuron
    old_params = m.n_parameters
    old_desc = m.n_descriptor_angular
    _ = m.prune(n_neuron=m.n_neuron - 5, l_max_4b=0)
    assert m.n_neuron == old_n_neuron
    assert m.n_parameters == old_params
    assert m.n_descriptor_angular == old_desc
    assert m.l_max_4b == 2


def test_prune_survivors_untouched():
    """Surviving parameters keep their exact prior mu/sigma; prune() never assigns sigma."""
    m = _load_nep4()
    new_n = m.n_neuron - 5

    # Reproduce the importance calculation to find keep_idx
    importances = []
    for s in m.types:
        w0 = m.ann_parameters[s]['w0']
        w1_flat = m.ann_parameters[s]['w1'].ravel()
        importances.append(np.linalg.norm(w0, axis=1) * np.abs(w1_flat))
    keep_idx = np.sort(np.argsort(np.mean(importances, axis=0))[-new_n:])

    pruned = m.prune(n_neuron=new_n)

    s = m.types[0]
    mu_w0_kept = m.restart_parameters['ann_mu'][s]['w0'][keep_idx, :]
    sigma_w0_kept = m.restart_parameters['ann_sigma'][s]['w0'][keep_idx, :]
    np.testing.assert_array_equal(pruned.restart_parameters['ann_mu'][s]['w0'], mu_w0_kept)
    np.testing.assert_array_equal(pruned.restart_parameters['ann_sigma'][s]['w0'], sigma_w0_kept)

    # b0: kept rows are untouched
    sigma_b0_kept = m.restart_parameters['ann_sigma'][s]['b0'][keep_idx, :]
    np.testing.assert_array_equal(pruned.restart_parameters['ann_sigma'][s]['b0'], sigma_b0_kept)

    # w1: kept cols are untouched
    sigma_w1_kept = m.restart_parameters['ann_sigma'][s]['w1'][:, keep_idx]
    np.testing.assert_array_equal(pruned.restart_parameters['ann_sigma'][s]['w1'], sigma_w1_kept)

    # b1 scalar: unaffected by neuron pruning, still untouched
    assert pruned.restart_parameters['ann_sigma']['b1'] == m.restart_parameters['ann_sigma']['b1']

    # one radial descriptor pair: descriptors unchanged, still untouched
    pair = next(iter(m.restart_parameters['radial_descriptor_mu']))
    np.testing.assert_array_equal(
        pruned.restart_parameters['radial_descriptor_sigma'][pair],
        m.restart_parameters['radial_descriptor_sigma'][pair],
    )


def test_prune_then_reopen_sigma():
    """set_restart_sigma(target='all') explicitly re-opens surviving sigma after prune()."""
    sigma_factor, sigma_floor = 0.1, 1e-6
    m = _load_nep4()
    new_n = m.n_neuron - 5

    importances = []
    for s in m.types:
        w0 = m.ann_parameters[s]['w0']
        w1_flat = m.ann_parameters[s]['w1'].ravel()
        importances.append(np.linalg.norm(w0, axis=1) * np.abs(w1_flat))
    keep_idx = np.sort(np.argsort(np.mean(importances, axis=0))[-new_n:])

    pruned = m.prune(n_neuron=new_n).set_restart_sigma(
        factor=sigma_factor, floor=sigma_floor, target='all'
    )

    s = m.types[0]
    mu_w0_kept = m.restart_parameters['ann_mu'][s]['w0'][keep_idx, :]
    sigma_w0 = pruned.restart_parameters['ann_sigma'][s]['w0']
    expected = np.maximum(sigma_floor, sigma_factor * np.abs(mu_w0_kept))
    np.testing.assert_allclose(sigma_w0, expected)


def test_prune_write_read_roundtrip(tmp_path):
    """Writing and re-reading a neuron-pruned model gives consistent arrays."""
    m = _load_nep4()
    pruned = m.prune(n_neuron=m.n_neuron - 5)

    nep_out = str(tmp_path / 'pruned.txt')
    restart_out = str(tmp_path / 'pruned.restart')
    pruned.write(nep_out)
    pruned.write_restart(restart_out)

    from calorine.nep import read_model as _rm
    m2 = _rm(nep_out, restart_file=restart_out)
    assert m2.n_neuron == pruned.n_neuron
    assert m2.n_parameters == pruned.n_parameters
    for s in pruned.types:
        np.testing.assert_array_equal(
            m2.ann_parameters[s]['w0'], pruned.ann_parameters[s]['w0']
        )


def test_prune_descriptor_write_read_roundtrip(tmp_path):
    """Write and re-read a descriptor-pruned model."""
    m = _load_nep4()
    pruned = m.prune(l_max_4b=0)

    nep_out = str(tmp_path / 'pruned_desc.txt')
    restart_out = str(tmp_path / 'pruned_desc.restart')
    pruned.write(nep_out)
    pruned.write_restart(restart_out)

    from calorine.nep import read_model as _rm
    m2 = _rm(nep_out, restart_file=restart_out)
    assert m2.l_max_4b == 0
    assert m2.n_parameters == pruned.n_parameters
    assert m2.n_descriptor_angular == pruned.n_descriptor_angular


@pytest.mark.parametrize('augment_kwargs, prune_kwargs', [
    ({'has_q_112': True}, {'has_q_112': False}),
    ({'n_neuron': 12}, {'n_neuron': 10}),
])
def test_prune_polarizability_inverts_augment(augment_kwargs, prune_kwargs):
    """Pruning what augment added to a polarizability model trims both of its networks,
    so the original parameters are recovered exactly."""
    m = read_model('tests/nep_models/nep4_polarizability_water.txt').set_restart_sigma()
    pruned = m.augment(**augment_kwargs).prune(**prune_kwargs)
    for s in m.types:
        for name, value in m.ann_parameters[s].items():
            np.testing.assert_array_equal(pruned.ann_parameters[s][name], value)
            for pk in ('ann_mu', 'ann_sigma'):
                np.testing.assert_array_equal(pruned.restart_parameters[pk][s][name],
                                              m.restart_parameters[pk][s][name])
    assert pruned.n_parameters == m.n_parameters


def test_prune_polarizability_removes_descriptor_columns_from_both_networks():
    """Disabling a descriptor term removes the same columns from w0 and w0_polar."""
    m = read_model('tests/nep_models/nep4_polarizability_water.txt').set_restart_sigma()
    n_per = m.n_max_angular + 1
    start = m.n_descriptor_radial + n_per * m.l_max_3b   # the four-body block
    pruned = m.prune(l_max_4b=0)
    for s in m.types:
        for name in ('w0', 'w0_polar'):
            np.testing.assert_array_equal(
                pruned.ann_parameters[s][name],
                np.delete(m.ann_parameters[s][name], range(start, start + n_per), axis=1))


@pytest.mark.parametrize('kwargs', [{'n_neuron': 8}, {'l_max_4b': 0}])
def test_prune_polarizability_write_read_roundtrip(kwargs, tmp_path):
    """A pruned polarizability model writes a model and a restart that read back."""
    pruned = read_model(
        'tests/nep_models/nep4_polarizability_water.txt').set_restart_sigma().prune(**kwargs)
    pruned.write(str(tmp_path / 'nep.txt'))
    pruned.write_restart(str(tmp_path / 'nep.restart'))
    back = read_model(str(tmp_path / 'nep.txt'), restart_file=str(tmp_path / 'nep.restart'))
    assert back.n_parameters == pruned.n_parameters
    for s in pruned.types:
        for name, value in pruned.ann_parameters[s].items():
            np.testing.assert_array_equal(back.ann_parameters[s][name], value)


def test_prune_no_restart_raises():
    """prune() raises if restart_parameters is not loaded."""
    m = read_model(NEP4_FILE)
    with pytest.raises(ValueError, match='restart_parameters'):
        m.prune(n_neuron=20)


def test_prune_expand_neurons_raises():
    """prune() raises when n_neuron target exceeds current value."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='n_neuron'):
        m.prune(n_neuron=m.n_neuron + 1)


def test_prune_expand_l_max_4b_raises():
    """prune() raises when l_max_4b target exceeds current value."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='l_max_4b'):
        m.prune(l_max_4b=m.l_max_4b + 1)


def test_prune_expand_l_max_5b_raises():
    """prune() raises when l_max_5b target exceeds current value."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='l_max_5b'):
        m.prune(l_max_5b=m.l_max_5b + 1)


@pytest.mark.parametrize('name', HAS_Q_FLAGS)
@pytest.mark.parametrize('enable', [True, 1, 0.5, np.True_])
def test_prune_enable_descriptor_raises(name, enable):
    """prune() raises when a has_q_* flag is true."""
    m = _load_nep4()
    with pytest.raises(ValueError, match=f'Cannot enable {name}'):
        m.prune(**{name: enable})


@pytest.mark.parametrize('name', HAS_Q_FLAGS)
@pytest.mark.parametrize('disable', [False, 0, np.False_])
def test_prune_disables_descriptor_term(name, disable):
    """prune() removes a has_q_* term for any false value of the flag."""
    m = _load_nep4()
    pruned = m.augment(**{name: True}).prune(**{name: disable})
    assert getattr(pruned, name) == 0
    assert pruned.n_descriptor_angular == m.n_descriptor_angular


@pytest.mark.parametrize('l_max_5b', [False, 0.0, -1])
def test_prune_errors_l_max_5b_not_a_non_negative_integer(l_max_5b):
    m = _load_nep4().augment(l_max_5b=1)
    with pytest.raises(ValueError, match='l_max_5b must be a non-negative integer'):
        m.prune(l_max_5b=l_max_5b)


@pytest.mark.parametrize('l_max_5b', [1, 2, 3])
def test_prune_stores_l_max_5b_as_flag(l_max_5b):
    """prune() keeps the five-body term for any true l_max_5b and stores it as 1."""
    m = _load_nep4().augment(l_max_5b=1)
    m.l_max_5b = 2
    pruned = m.prune(l_max_5b=l_max_5b)
    assert pruned.l_max_5b == 1
    assert pruned.n_descriptor_angular == m.n_descriptor_angular


def test_prune_charge_head_on_noncharge_raises():
    """prune(charge_head=True) on a plain potential model raises."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='potential_with_charges'):
        m.prune(charge_head=True)


def test_prune_wrong_version_raises():
    """prune() raises for a model whose version is not 4."""
    m = _load_nep4()
    m.version = 5
    with pytest.raises(ValueError, match='version'):
        m.prune(n_neuron=20)


def test_prune_combined_neuron_and_descriptor(tmp_path):
    """Combining n_neuron reduction with l_max_4b=0 applies both steps correctly."""
    m = _load_nep4()
    old_n = m.n_neuron
    new_n = old_n - 5
    n_per = m.n_max_angular + 1
    old_n_desc = m.n_descriptor_radial + m.n_descriptor_angular
    new_n_desc = old_n_desc - n_per

    pruned = m.prune(n_neuron=new_n, l_max_4b=0)

    assert pruned.n_neuron == new_n
    assert pruned.l_max_4b == 0
    for s in m.types:
        assert pruned.ann_parameters[s]['w0'].shape == (new_n, new_n_desc)
        assert pruned.ann_parameters[s]['b0'].shape == (new_n, 1)
        assert pruned.ann_parameters[s]['w1'].shape == (1, new_n)
    assert len(pruned.q_scaler) == new_n_desc

    # Round-trip: write and re-read
    nep_out = str(tmp_path / 'pruned.txt')
    restart_out = str(tmp_path / 'pruned.restart')
    pruned.write(nep_out)
    pruned.write_restart(restart_out)
    from calorine.nep import read_model as _rm
    m2 = _rm(nep_out, restart_file=restart_out)
    assert m2.n_neuron == new_n
    assert m2.n_parameters == pruned.n_parameters
    for s in pruned.types:
        np.testing.assert_array_equal(m2.ann_parameters[s]['w0'], pruned.ann_parameters[s]['w0'])


# ---------------------------------------------------------------------------
# set_restart_sigma() tests
# ---------------------------------------------------------------------------


def test_set_restart_sigma_bootstraps_when_missing():
    """set_restart_sigma() creates restart_parameters from scratch when absent."""
    m = read_model(NEP4_FILE)  # no restart file
    assert m.restart_parameters is None

    new = m.set_restart_sigma()
    assert new.restart_parameters is not None
    assert m.restart_parameters is None  # source untouched

    s = m.types[0]
    np.testing.assert_array_equal(
        new.restart_parameters['ann_mu'][s]['w0'], m.ann_parameters[s]['w0']
    )
    assert not np.any(np.isnan(new.restart_parameters['ann_sigma'][s]['w0']))

    # A freshly bootstrapped + filled restart can be written out.
    new.write_restart('/dev/null')


def test_set_restart_sigma_scale_mu_default_factor():
    """strategy='scale_mu' (the default) uses factor=0.1, floor=1e-6 by default."""
    m = _load_nep4()
    s = m.types[0]
    added = m.add_species(['Bi'], seed=0)
    filled = added.set_restart_sigma()
    mu_bi_w0 = filled.restart_parameters['ann_mu']['Bi']['w0']
    expected = np.maximum(1e-6, 0.1 * np.abs(mu_bi_w0))
    np.testing.assert_allclose(filled.restart_parameters['ann_sigma']['Bi']['w0'], expected)
    # Existing species untouched (target='unset' is the default)
    np.testing.assert_array_equal(
        filled.restart_parameters['ann_sigma'][s]['w0'], m.restart_parameters['ann_sigma'][s]['w0']
    )


def test_set_restart_sigma_constant():
    """strategy='constant' sets sigma to a fixed value at the selected positions."""
    m = _load_nep4()
    new = m.set_restart_sigma(strategy='constant', value=0.25, target='all')
    for s in m.types:
        assert np.all(new.restart_parameters['ann_sigma'][s]['w0'] == 0.25)


def test_set_restart_sigma_uniform():
    """strategy='uniform' draws sigma from U(low, high)."""
    m = _load_nep4()
    new = m.set_restart_sigma(strategy='uniform', low=0.2, high=0.3, target='all', seed=0)
    for s in m.types:
        sigma = new.restart_parameters['ann_sigma'][s]['w0']
        assert np.all(sigma >= 0.2) and np.all(sigma <= 0.3)


def test_set_restart_sigma_normal():
    """strategy='normal' draws sigma from |N(mean, std)|, always non-negative."""
    m = _load_nep4()
    new = m.set_restart_sigma(strategy='normal', mean=0.1, std=0.01, target='all', seed=0)
    for s in m.types:
        sigma = new.restart_parameters['ann_sigma'][s]['w0']
        assert np.all(sigma >= 0.0)


def test_set_restart_sigma_scale_sigma():
    """strategy='scale_sigma' multiplies existing sigma values by factor."""
    m = _load_nep4()
    s = m.types[0]
    old_sigma = m.restart_parameters['ann_sigma'][s]['w0']
    new = m.set_restart_sigma(strategy='scale_sigma', factor=2.0, target='all')
    np.testing.assert_allclose(new.restart_parameters['ann_sigma'][s]['w0'], old_sigma * 2.0)


def test_set_restart_sigma_scale_sigma_requires_set_values():
    """strategy='scale_sigma' raises if any selected sigma is still unset (NaN)."""
    m = _load_nep4()
    added = m.add_species(['Bi'], seed=0)
    with pytest.raises(ValueError, match='scale_sigma'):
        added.set_restart_sigma(strategy='scale_sigma', factor=2.0, target='unset')


def test_set_restart_sigma_target_semantics():
    """target='unset'/'set'/'all' select disjoint/overlapping positions correctly."""
    m = _load_nep4()
    added = m.add_species(['Bi'], seed=0)

    only_unset = added.set_restart_sigma(strategy='constant', value=0.5, target='unset')
    s = m.types[0]
    # Existing species (already set) untouched
    np.testing.assert_array_equal(
        only_unset.restart_parameters['ann_sigma'][s]['w0'],
        m.restart_parameters['ann_sigma'][s]['w0'],
    )
    # New species (was unset) filled with the constant
    assert np.all(only_unset.restart_parameters['ann_sigma']['Bi']['w0'] == 0.5)

    only_set = added.set_restart_sigma(strategy='constant', value=0.5, target='set')
    # Existing species (already set) overwritten
    assert np.all(only_set.restart_parameters['ann_sigma'][s]['w0'] == 0.5)
    # New species (was unset) left unset
    assert np.all(np.isnan(only_set.restart_parameters['ann_sigma']['Bi']['w0']))

    everything = added.set_restart_sigma(strategy='constant', value=0.5, target='all')
    assert np.all(everything.restart_parameters['ann_sigma'][s]['w0'] == 0.5)
    assert np.all(everything.restart_parameters['ann_sigma']['Bi']['w0'] == 0.5)


def test_set_restart_sigma_species_filter():
    """species= restricts the update to the named species only."""
    m = _load_nep4()
    types = list(m.types)
    other = [t for t in types if t != types[0]][0]

    new = m.set_restart_sigma(strategy='constant', value=0.5, target='all', species=types[0])
    assert np.all(new.restart_parameters['ann_sigma'][types[0]]['w0'] == 0.5)
    np.testing.assert_array_equal(
        new.restart_parameters['ann_sigma'][other]['w0'],
        m.restart_parameters['ann_sigma'][other]['w0'],
    )
    # Global scalar (b1) is untouched when species is given
    assert new.restart_parameters['ann_sigma']['b1'] == m.restart_parameters['ann_sigma']['b1']


def test_set_restart_sigma_component_filter():
    """component= restricts the update to the named component(s) only."""
    m = _load_nep4()
    s = m.types[0]
    pair = next(iter(m.restart_parameters['radial_descriptor_mu']))

    new = m.set_restart_sigma(strategy='constant', value=0.5, target='all', component='descriptor')
    assert np.all(new.restart_parameters['radial_descriptor_sigma'][pair] == 0.5)
    # network_weights untouched
    np.testing.assert_array_equal(
        new.restart_parameters['ann_sigma'][s]['w0'], m.restart_parameters['ann_sigma'][s]['w0']
    )

    new2 = m.set_restart_sigma(
        strategy='constant', value=0.5, target='all', component='network_weights'
    )
    assert np.all(new2.restart_parameters['ann_sigma'][s]['w0'] == 0.5)
    # descriptor untouched
    np.testing.assert_array_equal(
        new2.restart_parameters['radial_descriptor_sigma'][pair],
        m.restart_parameters['radial_descriptor_sigma'][pair],
    )


def test_set_restart_sigma_invalid_strategy_raises():
    m = _load_nep4()
    with pytest.raises(ValueError, match='strategy'):
        m.set_restart_sigma(strategy='bogus')


def test_set_restart_sigma_invalid_target_raises():
    m = _load_nep4()
    with pytest.raises(ValueError, match='target'):
        m.set_restart_sigma(target='bogus')


def test_set_restart_sigma_invalid_component_raises():
    m = _load_nep4()
    with pytest.raises(ValueError, match='component'):
        m.set_restart_sigma(component='bogus')


def test_set_restart_sigma_missing_required_kwargs_raise():
    m = _load_nep4()
    with pytest.raises(ValueError, match='constant'):
        m.set_restart_sigma(strategy='constant')
    with pytest.raises(ValueError, match='scale_sigma'):
        m.set_restart_sigma(strategy='scale_sigma')
    with pytest.raises(ValueError, match='uniform'):
        m.set_restart_sigma(strategy='uniform')
    with pytest.raises(ValueError, match='normal'):
        m.set_restart_sigma(strategy='normal')


@pytest.mark.parametrize('low', [-1.0, 0.0])
def test_set_restart_sigma_uniform_rejects_non_positive_low(low):
    """A sigma is a standard deviation, so the lower bound must be positive."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='positive low'):
        m.set_restart_sigma(strategy='uniform', low=low, high=1.0)


@pytest.mark.parametrize('low,high', [(1.0, -1.0), (0.3, 0.2), (0.2, 0.2)])
def test_set_restart_sigma_uniform_rejects_low_not_below_high(low, high):
    """low > 0 alone does not bound the draw: numpy samples between the two bounds whatever
    their order, so low=1, high=-1 would otherwise yield negative sigma values."""
    m = _load_nep4()
    with pytest.raises(ValueError, match='low < high'):
        m.set_restart_sigma(strategy='uniform', low=low, high=high)


def test_initialize_parameters_uniform_still_accepts_negative_bounds():
    """The bounds check belongs to set_restart_sigma alone. initialize_parameters draws
    parameter values, which take either sign."""
    m = _load_nep4()
    grown = m.augment(n_neuron=m.n_neuron + 2)
    initialized = grown.initialize_parameters(
        strategy='uniform', low=-1.0, high=1.0, target='all', seed=0
    )
    values = np.concatenate(
        [np.asarray(initialized.ann_parameters[s]['w0']).ravel() for s in m.types]
    )
    assert np.any(values < 0.0), 'expected negative parameter values to remain reachable'


def test_write_restart_raises_on_unset_sigma():
    """write_restart() refuses to serialize a model with any unset (NaN) sigma."""
    m = _load_nep4()
    added = m.add_species(['Bi'], seed=0)
    with pytest.raises(ValueError, match='NaN'):
        added.write_restart('/dev/null')


def test_write_restart_raises_when_not_loaded():
    """write_restart() raises a clear error when restart_parameters is None."""
    m = read_model(NEP4_FILE)  # no restart file
    assert m.restart_parameters is None
    with pytest.raises(ValueError, match='restart_parameters'):
        m.write_restart('/dev/null')


# ---------------------------------------------------------------------------
# n_frozen_parameters / n_unset_parameters / parameter_counts
# ---------------------------------------------------------------------------

def _count_restart_entries(model):
    """Count the restart sigma entries of a model directly, without going through
    the _restart_leaves helper that the properties under test use."""
    restart = model.restart_parameters
    ann_sigma = restart['ann_sigma']
    species_keys = model.types
    total = 0
    for key, value in ann_sigma.items():
        if key in species_keys:
            for array in value.values():
                total += np.asarray(array).size
        else:
            # global scalars, i.e. b1 (b1_polar) and sqrt_epsilon_infinity
            total += np.asarray(value).size
    for descriptor_type in ('radial', 'angular'):
        for array in restart[f'{descriptor_type}_descriptor_sigma'].values():
            total += np.asarray(array).size
    return total


def test_parameter_state_counts_none_without_restart():
    """The two sigma-derived counts are None when restart_parameters is not loaded, while
    parameter_counts reports the totals of the model without a frozen/unset split."""
    m = read_model(NEP4_FILE)
    assert m.restart_parameters is None
    assert m.n_frozen_parameters is None
    assert m.n_unset_parameters is None
    counts = m.parameter_counts
    assert set(counts) == {'network_weights', 'descriptor'}
    for category in counts.values():
        assert set(category) == {'total'}
        assert category['total'] > 0


def test_parameter_state_counts_zero_after_reading_restart():
    """A model read from a restart file has no frozen and no unset parameters."""
    m = _load_nep4()
    assert m.n_frozen_parameters == 0
    assert m.n_unset_parameters == 0


def test_n_frozen_parameters_counts_every_entry_when_all_frozen():
    """Freezing everything makes n_frozen_parameters equal the total number of
    restart entries."""
    m = _load_nep4().set_restart_sigma(strategy='constant', value=0.0, target='all')
    assert m.n_unset_parameters == 0
    assert m.n_frozen_parameters == _count_restart_entries(m)


def test_n_unset_parameters_counts_new_parameters():
    """add_species() leaves exactly the parameters of the new sub-network unset."""
    m = _load_nep4()
    added = m.add_species(['Bi'], seed=0)
    expected = _count_restart_entries(added) - _count_restart_entries(m)
    assert expected > 0
    assert added.n_unset_parameters == expected
    assert added.n_frozen_parameters == 0


def test_parameter_state_counts_track_freeze_then_fill_recipe():
    """The freeze-then-fill recipe is visible in the counts at every step."""
    grown = _load_nep4().augment(n_neuron=40)
    n_new = grown.n_unset_parameters
    assert n_new > 0
    assert grown.n_frozen_parameters == 0

    frozen = grown.set_restart_sigma(strategy='constant', value=0.0, target='set')
    # Freezing the already trained parameters leaves the new ones unset.
    assert frozen.n_unset_parameters == n_new
    n_frozen = frozen.n_frozen_parameters
    assert n_frozen == _count_restart_entries(frozen) - n_new

    filled = frozen.set_restart_sigma(target='unset')
    assert filled.n_unset_parameters == 0
    assert filled.n_frozen_parameters == n_frozen


def test_n_unset_parameters_agrees_with_write_restart(tmp_path):
    """write_restart() succeeds if and only if n_unset_parameters is zero."""
    grown = _load_nep4().augment(n_neuron=40)
    assert grown.n_unset_parameters > 0
    with pytest.raises(ValueError, match='NaN'):
        grown.write_restart(tmp_path / 'nep.restart')

    filled = grown.set_restart_sigma()
    assert filled.n_unset_parameters == 0
    filled.write_restart(tmp_path / 'nep.restart')


def test_parameter_counts_categories_add_up():
    """The per-category totals cover every restart entry exactly once, and the frozen
    and unset counts per category add up to the two overall counts."""
    # Freeze one category and grow another, so that both counts are non-trivial.
    original = _load_nep4()
    m = original.augment(n_neuron=original.n_neuron + 10).set_restart_sigma(
        strategy='constant', value=0.0, component='descriptor', target='all')
    counts = m.parameter_counts
    assert m.n_frozen_parameters > 0
    assert m.n_unset_parameters > 0
    assert set(counts) == {'network_weights', 'descriptor'}
    assert sum(c['total'] for c in counts.values()) == _count_restart_entries(m)
    assert sum(c['frozen'] for c in counts.values()) == m.n_frozen_parameters
    assert sum(c['unset'] for c in counts.values()) == m.n_unset_parameters


def test_parameter_counts_matches_component_restricted_sigma_update():
    """A component-restricted set_restart_sigma() reaches exactly the number of
    parameters that the corresponding category reports."""
    m = _load_nep4()
    counts = m.parameter_counts
    for component, expected in counts.items():
        frozen = m.set_restart_sigma(strategy='constant', value=0.0,
                                     component=component, target='all')
        assert frozen.n_frozen_parameters == expected['total']
        assert frozen.parameter_counts[component]['frozen'] == expected['total']


def test_parameter_counts_includes_charge_head_only_for_charge_models():
    """The charge_head category appears once the model has a charge head."""
    m = _load_nep4()
    assert 'charge_head' not in m.parameter_counts

    qnep = m.augment(charge_head=True, charge_mode=1)
    charge_head = qnep.parameter_counts['charge_head']
    # One w1_charge row of n_neuron weights per species, plus sqrt_epsilon_infinity.
    assert charge_head['total'] == len(m.types) * m.n_neuron + 1
    # The charge head is new, so all of it is unset and none of it is frozen.
    assert charge_head['unset'] == charge_head['total']
    assert charge_head['frozen'] == 0
    assert qnep.n_unset_parameters == charge_head['total']


@pytest.mark.parametrize('nep_file', [
    NEP4_FILE,
    'tests/nep_models/qnep_BTO.txt',
    'tests/nep_models/nep4_polarizability_water.txt',
    'tests/nep_models/nep4_dipole_water.txt',
    'tests/nep_models/nep4_vdw_PbTe.txt',
] + TEMPERATURE_AND_TWO_LAYER_FILES)
def test_parameter_counts_without_restart_cover_every_parameter(nep_file):
    """Without a restart the category totals account for every parameter of the model
    except the scalers, which are not fit parameters."""
    m = read_model(nep_file)
    counts = m.parameter_counts
    assert all(set(category) == {'total'} for category in counts.values())
    assert sum(c['total'] for c in counts.values()) + len(m.q_scaler) == m.n_parameters


def test_parameter_counts_without_restart_charge_head():
    """The charge_head category is reported for a charge model read from nep.txt alone."""
    m = read_model('tests/nep_models/qnep_BTO.txt')
    charge_head = m.parameter_counts['charge_head']
    # One w1_charge row of n_neuron weights per species, plus sqrt_epsilon_infinity.
    assert charge_head['total'] == len(m.types) * m.n_neuron + 1
    assert 'charge_head' not in read_model(NEP4_FILE).parameter_counts


def test_parameter_counts_without_restart_counts_both_polarizability_networks():
    """For a polarizability model the network_weights category covers the base and the
    _polar network, while n_ann_parameters counts one of the two."""
    m = read_model('tests/nep_models/nep4_polarizability_water.txt')
    assert m.parameter_counts['network_weights']['total'] == 2 * m.n_ann_parameters


@pytest.mark.parametrize('nep_file', [NEP4_FILE] + TEMPERATURE_AND_TWO_LAYER_FILES)
def test_parameter_counts_agree_with_and_without_restart(nep_file):
    """The category totals derived from the model parameters match those derived from the
    restart entries, so the two groupings cannot drift apart."""
    without_restart = read_model(nep_file).parameter_counts
    with_restart = read_model(nep_file, restart_file=_restart_file_of(nep_file)).parameter_counts
    assert set(without_restart) == set(with_restart)
    for category, expected in without_restart.items():
        assert with_restart[category]['total'] == expected['total']


def test_parameter_state_counts_appear_in_representations():
    """Both counts are part of __str__ and _repr_html_ once a restart is loaded."""
    m = read_model(NEP4_FILE)
    assert 'restart_parameters     : not available' in str(m)
    assert 'not available' in m._repr_html_()

    loaded = _load_nep4().set_restart_sigma(strategy='constant', value=0.0, target='all')
    summary = f'available ({loaded.n_frozen_parameters} frozen, 0 unset)'
    assert summary in str(loaded)
    assert summary in loaded._repr_html_()


# ---------------------------------------------------------------------------
# Higher-body descriptor flags in the l_max line
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('flag', ['has_q_112', 'has_q_123', 'has_q_233', 'has_q_134'])
def test_higher_body_flag_descriptor_dimension_matches_engine(flag, tmp_path):
    """The descriptor dimension derived by the engine must match the one the model reports.

    GPUMD writes the four-body flag as ``2`` rather than ``1``, so a reader that treats any
    value above 1 as an older format silently discards the ``has_q_*`` flags that follow it
    and then evaluates a shorter descriptor than the model file actually carries. Predictions
    are wrong rather than the read failing, so compare the two dimensions explicitly.
    """
    model = _load_nep4()
    augmented = model.augment(**{flag: True})
    fname = str(tmp_path / 'nep.txt')
    augmented.write(fname)

    atoms = bulk('PbTe', 'rocksalt', a=6.5).repeat(2)
    n_expected = augmented.n_descriptor_radial + augmented.n_descriptor_angular
    n_actual = get_descriptors(atoms, model_filename=fname).shape[1]
    assert n_actual == n_expected, (
        f'{flag}: engine derived {n_actual} descriptor components, model reports {n_expected}'
    )


# ---------------------------------------------------------------------------
# Structural invariants of augment()
#
# These guard design contracts that flake8 cannot see: that every parameter head is
# reachable through the restart helpers, that augment() never disturbs a trained
# parameter, and that an augmented model reproduces the model it grew from.
# ---------------------------------------------------------------------------

def _pbte_bulk():
    return bulk('PbTe', 'rocksalt', a=6.5).repeat(2)


# (nep_file, restart_file, structure factory) for every model that ships restart data.
# augment() needs restart_parameters, so models without a .restart cannot appear here.
RESTART_MODELS = [
    pytest.param(NEP4_FILE, NEP4_RESTART, _pbte_bulk, id='nep4_PbTe'),
]

# Growth axes that enlarge the model without changing its model_type. charge_head is
# excluded because it does change model_type; it has its own test below.
GROWTH_AXES = [
    pytest.param(lambda m: dict(n_neuron=m.n_neuron + 5), id='n_neuron'),
    pytest.param(lambda m: dict(l_max_5b=1), id='l_max_5b'),
    pytest.param(lambda m: dict(has_q_112=True), id='has_q_112'),
    pytest.param(lambda m: dict(has_q_134=True), id='has_q_134'),
]


def _restart_leaf_map(model):
    """Map a stable path to the ``(mu, sigma)`` pair of every restart leaf of *model*.

    ``_restart_leaves`` yields the live sigma container, which differs between two model
    objects, so it cannot be used to pair leaves across an augment(). Walking
    ``restart_parameters`` by key gives paths that are comparable between models.
    """
    leaves = {}
    restart = model.restart_parameters
    keys = model.types
    for species in keys:
        for name in restart['ann_mu'][species]:
            leaves[('ann', species, name)] = (
                restart['ann_mu'][species][name], restart['ann_sigma'][species][name]
            )
    for name, value in restart['ann_mu'].items():
        if not isinstance(value, dict):  # the global scalars b1 and sqrt_epsilon_infinity
            leaves[('ann', name)] = (value, restart['ann_sigma'][name])
    for kind in ('radial', 'angular'):
        for pair in restart[f'{kind}_descriptor_mu']:
            leaves[(kind, pair)] = (
                restart[f'{kind}_descriptor_mu'][pair], restart[f'{kind}_descriptor_sigma'][pair]
            )
    return leaves


@pytest.mark.parametrize('nep_file,restart_file', [(NEP4_FILE, NEP4_RESTART)] + [
    (nep_file, _restart_file_of(nep_file)) for nep_file in TEMPERATURE_AND_TWO_LAYER_FILES
])
def test_restart_leaves_reaches_every_ann_parameter(nep_file, restart_file):
    """Every entry of ann_mu must be reachable through _restart_leaves.

    _restart_leaves drives set_restart_sigma, the write_restart NaN guard, and the restart
    bootstrap, so a parameter head that it does not yield is silently exempt from all three.
    A newly added head that nobody registers would then be written out as literal ``nan``.
    """
    model = read_model(nep_file, restart_file=restart_file)
    yielded = {
        key for _, _, key in _restart_leaves(model, model.restart_parameters)
        if isinstance(key, str)
    }
    keys = model.types
    for species in keys:
        missing = set(model.restart_parameters['ann_mu'][species]) - yielded
        assert not missing, f'{species}: heads unreachable via _restart_leaves: {sorted(missing)}'
    scalars = {
        name for name, value in model.restart_parameters['ann_mu'].items()
        if not isinstance(value, dict)
    }
    assert not scalars - yielded, f'global scalars unreachable: {sorted(scalars - yielded)}'


@pytest.mark.parametrize('nep_file,restart_file,structure', RESTART_MODELS)
@pytest.mark.parametrize('make_kwargs', GROWTH_AXES)
def test_augment_preserves_trained_parameters_and_leaves_new_sigma_unset(
    nep_file, restart_file, structure, make_kwargs
):
    """augment() must not disturb a trained parameter, and every parameter it creates must
    have mu = 0 and an unset (NaN) sigma.

    This is the semantic form of the contract; unlike a dangling name it survives flake8, so
    a stale eager-sigma assignment would only be caught here.
    """
    model = read_model(nep_file, restart_file=restart_file)
    kwargs = make_kwargs(model)
    augmented = model.augment(**kwargs)

    before, after = _restart_leaf_map(model), _restart_leaf_map(augmented)
    dropped = set(before) - set(after)
    assert not dropped, f'augment() dropped leaves: {sorted(dropped)}'

    for path, (mu_old, sigma_old) in before.items():
        mu_new, sigma_new = after[path]
        mu_old, sigma_old = np.atleast_1d(mu_old), np.atleast_1d(sigma_old)
        mu_new, sigma_new = np.atleast_1d(mu_new), np.atleast_1d(sigma_new)

        if mu_new.shape == mu_old.shape:
            slices = Ellipsis
        else:
            slices = tuple(slice(0, n) for n in mu_old.shape)
        np.testing.assert_array_equal(mu_new[slices], mu_old, err_msg=f'{path}: mu changed')
        np.testing.assert_array_equal(
            sigma_new[slices], sigma_old, err_msg=f'{path}: sigma changed'
        )

        n_created = mu_new.size - mu_old.size
        assert np.count_nonzero(np.isnan(sigma_new)) == (
            np.count_nonzero(np.isnan(sigma_old)) + n_created
        ), f'{path}: {n_created} new parameters but their sigma is not all unset'
        assert np.count_nonzero(mu_new) == np.count_nonzero(mu_old), (
            f'{path}: new parameters were not initialized to zero'
        )


@pytest.mark.parametrize('nep_file,restart_file,structure', RESTART_MODELS)
@pytest.mark.parametrize('make_kwargs', GROWTH_AXES)
def test_augment_preserves_predictions(nep_file, restart_file, structure, make_kwargs, tmp_path):
    """An augmented model must reproduce the model it grew from.

    Every parameter augment() adds is zero, so the augmented model sits at the same point in
    parameter space and a restart continues from the state the original model reached. This
    also catches descriptor-layout errors, which array-level assertions cannot see.
    """
    model = read_model(nep_file, restart_file=restart_file)
    kwargs = make_kwargs(model)
    atoms = structure()
    atoms.calc = CPUNEP(nep_file)
    energy_before, forces_before = atoms.get_potential_energy(), atoms.get_forces()

    fname = str(tmp_path / 'nep.txt')
    model.augment(**kwargs).write(fname)

    grown = structure()
    grown.calc = CPUNEP(fname)
    np.testing.assert_allclose(grown.get_potential_energy(), energy_before, atol=1e-12)
    np.testing.assert_allclose(grown.get_forces(), forces_before, atol=1e-12)


def test_augment_charge_head_preserves_predictions(tmp_path):
    """Promoting a plain model to qNEP must also leave predictions untouched.

    The charge head starts at zero, so every atom carries zero charge and the added Coulomb
    term contributes nothing.
    """
    model = _load_nep4()
    atoms = _pbte_bulk()
    atoms.calc = CPUNEP(NEP4_FILE)
    energy_before, forces_before = atoms.get_potential_energy(), atoms.get_forces()

    fname = str(tmp_path / 'nep.txt')
    promoted = model.augment(charge_head=True)
    assert promoted.model_type == 'potential_with_charges'
    promoted.write(fname)

    grown = _pbte_bulk()
    grown.calc = CPUNEP(fname)
    np.testing.assert_allclose(grown.get_potential_energy(), energy_before, atol=1e-12)
    np.testing.assert_allclose(grown.get_forces(), forces_before, atol=1e-12)


@pytest.mark.parametrize('present_kwargs,added_kwargs', [
    (dict(has_q_134=True), dict(has_q_112=True)),
    (dict(has_q_233=True), dict(has_q_123=True)),
    (dict(has_q_112=True), dict(l_max_5b=1)),
])
def test_augment_inserts_descriptor_term_before_later_terms(
    present_kwargs, added_kwargs, tmp_path
):
    """A descriptor term added to a model that holds a later term goes into its own block,
    so the trained weights of the later term stay on their descriptor components."""
    present = _load_nep4().augment(**present_kwargs)
    untrained = np.all(np.isnan(present.restart_parameters['ann_sigma']['Pb']['w0']), axis=0)
    rng = np.random.default_rng(42)
    for s in present.types:
        w0 = present.ann_parameters[s]['w0']
        w0[:, untrained] = 0.05 * rng.standard_normal((len(w0), np.count_nonzero(untrained)))
        present.restart_parameters['ann_mu'][s]['w0'][:, untrained] = w0[:, untrained]
        present.restart_parameters['ann_sigma'][s]['w0'][:, untrained] = 0.1
    q_scaler = np.asarray(present.q_scaler)
    q_scaler[untrained] = rng.uniform(0.5, 2.0, np.count_nonzero(untrained))
    present.q_scaler = q_scaler.tolist()
    grown = present.augment(**added_kwargs)

    # The terms with l = 1 vanish on the ideal lattice, which has inversion symmetry.
    atoms = _pbte_bulk()
    atoms.rattle(0.1, seed=1)
    atoms.calc = CPUNEP(NEP4_FILE)
    energy_without_term = atoms.get_potential_energy()
    present.write(str(tmp_path / 'present.txt'))
    atoms.calc = CPUNEP(str(tmp_path / 'present.txt'))
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    # The later term contributes between 8e-6 eV (q_112) and 1e-3 eV (q_134).
    assert abs(energy - energy_without_term) > 1e-6
    grown.write(str(tmp_path / 'grown.txt'))
    atoms.calc = CPUNEP(str(tmp_path / 'grown.txt'))
    np.testing.assert_allclose(atoms.get_potential_energy(), energy, atol=1e-12)
    np.testing.assert_allclose(atoms.get_forces(), forces, atol=1e-12)

    # The restart and q_scaler place the new block where the model does.
    new_columns = np.all(np.isnan(grown.restart_parameters['ann_sigma']['Pb']['w0']), axis=0)
    assert np.count_nonzero(new_columns) == present.n_max_angular + 1
    np.testing.assert_array_equal(np.asarray(grown.q_scaler)[~new_columns], present.q_scaler)
    for s in present.types:
        assert not np.any(grown.ann_parameters[s]['w0'][:, new_columns])
        for params in ('ann_mu', 'ann_sigma'):
            np.testing.assert_array_equal(
                grown.restart_parameters[params][s]['w0'][:, ~new_columns],
                present.restart_parameters[params][s]['w0'])


# ---------------------------------------------------------------------------
# initialize_parameters
# ---------------------------------------------------------------------------

def _model_value_map(model):
    """Map a stable path to the parameter values of *model*, i.e. the counterpart of
    ``_restart_leaf_map`` for what goes into ``nep.txt``."""
    values = {}
    keys = model.types
    for species in keys:
        for name, value in model.ann_parameters[species].items():
            values[('ann', species, name)] = value
    for name, value in model.ann_parameters.items():
        if not isinstance(value, dict):  # the global scalars b1 and b1_polar
            values[('ann', name)] = value
    if model.sqrt_epsilon_infinity is not None:
        values[('ann', 'sqrt_epsilon_infinity')] = model.sqrt_epsilon_infinity
    for kind in ('radial', 'angular'):
        for pair, value in getattr(model, f'{kind}_descriptor_weights').items():
            values[(kind, pair)] = value
    return values


@pytest.mark.parametrize('nep_file,restart_file,structure', RESTART_MODELS)
@pytest.mark.parametrize('make_kwargs', GROWTH_AXES)
def test_initialize_parameters_fills_new_values_only(
    nep_file, restart_file, structure, make_kwargs
):
    """initialize_parameters() must draw a value for every parameter that augment() created
    and leave every trained parameter and every sigma exactly as it was."""
    model = read_model(nep_file, restart_file=restart_file)
    augmented = model.augment(**make_kwargs(model))
    initialized = augmented.initialize_parameters(
        strategy='uniform', low=-1.0, high=1.0, seed=42
    )

    before_values, after_values = _model_value_map(augmented), _model_value_map(initialized)
    before_restart, after_restart = _restart_leaf_map(augmented), _restart_leaf_map(initialized)
    assert set(before_values) == set(after_values)

    n_initialized = 0
    for path, sigma in ((p, s) for p, (_, s) in before_restart.items()):
        old_value = np.atleast_1d(before_values[path]).astype(float)
        new_value = np.atleast_1d(after_values[path]).astype(float)
        old_mu = np.atleast_1d(before_restart[path][0]).astype(float)
        new_mu, new_sigma = (np.atleast_1d(a) for a in after_restart[path])
        is_new = np.isnan(np.atleast_1d(sigma))

        # every position augment() created is drawn, the others are untouched
        assert np.all(np.abs(new_value[is_new]) <= 1.0), f'{path}: drawn outside [-1, 1]'
        np.testing.assert_array_equal(
            new_value[~is_new], old_value[~is_new], err_msg=f'{path}: trained value changed'
        )
        np.testing.assert_array_equal(
            new_mu[~is_new], old_mu[~is_new], err_msg=f'{path}: trained mu changed'
        )
        # the model and the restart mean agree on the initialized positions
        np.testing.assert_array_equal(
            new_value[is_new], new_mu[is_new], err_msg=f'{path}: value and mu disagree'
        )
        # sigma is untouched, NaN pattern included
        np.testing.assert_array_equal(
            new_sigma, np.atleast_1d(sigma), err_msg=f'{path}: sigma changed'
        )
        n_initialized += int(np.count_nonzero(is_new))

    assert n_initialized > 0, 'the growth axis created no new parameters'


def test_initialize_parameters_target_set_and_all():
    """target='set' initializes the trained parameters and leaves the new ones alone,
    target='all' initializes both."""
    augmented = _load_nep4().augment(n_neuron=35)
    n_neuron_before = _load_nep4().n_neuron

    only_set = augmented.initialize_parameters(strategy='constant', value=9.0, target='set')
    w0 = only_set.ann_parameters['Pb']['w0']
    assert np.all(w0[:n_neuron_before] == 9.0)
    assert not w0[n_neuron_before:].any()
    assert only_set.ann_parameters['b1'] == 9.0
    assert only_set.restart_parameters['ann_mu']['b1'] == 9.0

    everything = augmented.initialize_parameters(strategy='constant', value=9.0, target='all')
    assert np.all(everything.ann_parameters['Pb']['w0'] == 9.0)


def test_initialize_parameters_constant_zero_is_a_noop_after_augment():
    """The parameters augment() creates are already zero, so initializing them to zero
    cannot change anything."""
    augmented = _load_nep4().augment(n_neuron=35)
    unchanged = augmented.initialize_parameters(strategy='constant', value=0.0)
    for path, value in _model_value_map(augmented).items():
        np.testing.assert_array_equal(
            np.atleast_1d(_model_value_map(unchanged)[path]), np.atleast_1d(value),
            err_msg=f'{path} changed'
        )


def test_initialize_parameters_seed_is_reproducible():
    """The same seed gives the same values, a different seed does not."""
    augmented = _load_nep4().augment(n_neuron=35)
    kwargs = dict(strategy='normal', mean=0.0, std=0.5)
    first = augmented.initialize_parameters(**kwargs, seed=1).ann_parameters['Pb']['w0']
    same = augmented.initialize_parameters(**kwargs, seed=1).ann_parameters['Pb']['w0']
    other = augmented.initialize_parameters(**kwargs, seed=2).ann_parameters['Pb']['w0']
    np.testing.assert_array_equal(first, same)
    assert not np.array_equal(first[30:], other[30:])


@pytest.mark.parametrize('component,expected_kinds', [
    ('network_weights', ('ann',)),
    ('descriptor', ('radial', 'angular')),
])
def test_initialize_parameters_component_filter(component, expected_kinds):
    """A component-restricted call must reach every parameter of that component and leave
    the other components untouched."""
    model = _load_nep4()
    initialized = model.initialize_parameters(
        strategy='constant', value=7.0, component=component, target='all'
    )
    before, after = _model_value_map(model), _model_value_map(initialized)
    for path, value in after.items():
        if path[0] in expected_kinds:
            assert np.all(np.atleast_1d(value) == 7.0), f'{path} was not initialized'
        else:
            np.testing.assert_array_equal(
                np.atleast_1d(value), np.atleast_1d(before[path]),
                err_msg=f'{path} should not have been touched'
            )


def test_initialize_parameters_species_filter():
    """A species-restricted call must leave the other species untouched."""
    augmented = _load_nep4().augment(n_neuron=35)
    initialized = augmented.initialize_parameters(strategy='constant', value=7.0, species='Pb')
    assert np.all(initialized.ann_parameters['Pb']['w0'][30:] == 7.0)
    assert not initialized.ann_parameters['Te']['w0'][30:].any()
    # the global bias is not owned by a single species, so it stays out of the update
    assert initialized.ann_parameters['b1'] == augmented.ann_parameters['b1']


def test_initialize_parameters_charge_head():
    """component='charge_head' initializes w1_charge, in the model and in the restart mean
    alike, and leaves sqrt_epsilon_infinity at the value augment() gave it."""
    promoted = _load_nep4().augment(charge_head=True)
    assert promoted.sqrt_epsilon_infinity == 1.0
    assert not promoted.ann_parameters['Pb']['w1_charge'].any()

    initialized = promoted.initialize_parameters(strategy='constant', value=0.25)
    assert initialized.sqrt_epsilon_infinity == 1.0
    assert initialized.restart_parameters['ann_mu']['sqrt_epsilon_infinity'] == 1.0
    assert np.isnan(initialized.restart_parameters['ann_sigma']['sqrt_epsilon_infinity'])
    for species in initialized.types:
        assert np.all(initialized.ann_parameters[species]['w1_charge'] == 0.25)
        assert np.all(initialized.restart_parameters['ann_mu'][species]['w1_charge'] == 0.25)


def test_initialize_parameters_round_trip(tmp_path):
    """Initialized values survive a write and read of nep.txt and nep.restart."""
    initialized = (
        _load_nep4()
        .augment(n_neuron=35)
        .initialize_parameters(strategy='uniform', low=-1.0, high=1.0, seed=3)
        .set_restart_sigma()
    )
    nep_file = str(tmp_path / 'nep.txt')
    restart_file = str(tmp_path / 'nep.restart')
    initialized.write(nep_file, restart_file=restart_file)

    reloaded = read_model(nep_file, restart_file=restart_file)
    for path, value in _model_value_map(initialized).items():
        np.testing.assert_allclose(
            np.atleast_1d(_model_value_map(reloaded)[path]).astype(float),
            np.atleast_1d(value).astype(float), atol=1e-6, err_msg=f'{path} not preserved'
        )
    np.testing.assert_allclose(
        reloaded.restart_parameters['ann_mu']['Pb']['w0'],
        initialized.restart_parameters['ann_mu']['Pb']['w0'], atol=1e-6
    )


def test_initialize_parameters_changes_predictions(tmp_path):
    """An augmented model reproduces the original predictions, and initializing the new
    parameters is what makes it depart from them."""
    model = _load_nep4()
    atoms = _pbte_bulk()
    atoms.calc = CPUNEP(NEP4_FILE)
    energy_before = atoms.get_potential_energy()

    augmented = model.augment(n_neuron=35)
    augmented_file = str(tmp_path / 'augmented.txt')
    augmented.write(augmented_file)
    same = _pbte_bulk()
    same.calc = CPUNEP(augmented_file)
    np.testing.assert_allclose(same.get_potential_energy(), energy_before, atol=1e-12)

    initialized_file = str(tmp_path / 'initialized.txt')
    augmented.initialize_parameters(strategy='uniform', low=-1.0, high=1.0, seed=5).write(
        initialized_file
    )
    changed = _pbte_bulk()
    changed.calc = CPUNEP(initialized_file)
    assert not np.isclose(changed.get_potential_energy(), energy_before, atol=1e-6)


def test_initialize_parameters_raises_when_restart_not_loaded():
    """The sigma values define the selection, so a restart is required."""
    model = read_model(NEP4_FILE)
    assert model.restart_parameters is None
    with pytest.raises(ValueError, match='restart_parameters'):
        model.initialize_parameters(strategy='constant', value=1.0)


def test_initialize_parameters_invalid_arguments_raise():
    """Unknown strategy/target/component and missing strategy arguments are rejected."""
    model = _load_nep4()
    with pytest.raises(ValueError, match='strategy'):
        model.initialize_parameters(strategy='bogus')
    with pytest.raises(ValueError, match='target'):
        model.initialize_parameters(strategy='constant', value=1.0, target='bogus')
    with pytest.raises(ValueError, match='component'):
        model.initialize_parameters(strategy='constant', value=1.0, component='bogus')
    with pytest.raises(ValueError, match='constant'):
        model.initialize_parameters(strategy='constant')
    with pytest.raises(ValueError, match='uniform'):
        model.initialize_parameters(strategy='uniform')
    with pytest.raises(ValueError, match='normal'):
        model.initialize_parameters(strategy='normal')


# ---- polarizability restart support ----

POLARIZABILITY_FILES = [
    'tests/nep_models/nep4_polarizability_water.txt',
]

RESTART_ORDERING_FILES = POLARIZABILITY_FILES + [
    'tests/nep_models/nep4_dipole_water.txt',
    'tests/nep_models/nep4_PbTe.txt',
    'tests/nep_models/qnep_BTO.txt',
] + TEMPERATURE_AND_TWO_LAYER_FILES


def _with_bootstrapped_restart(filename):
    """A model carrying a bootstrapped restart tree with every sigma set."""
    return read_model(filename).set_restart_sigma(
        strategy='constant', value=0.1, target='unset')


@pytest.mark.parametrize('is_model_with_charges, expected', [
    (False, 1),
    (True, 2),
])
def test_number_of_output_biases(is_model_with_charges, expected):
    """The output-layer bias count follows from the model type alone."""
    assert _number_of_output_biases(is_model_with_charges) == expected


@pytest.mark.parametrize('model_type, expected', [
    ('potential', 1),
    ('potential_with_charges', 1),
    ('dipole', 1),
    ('polarizability', 2),
])
def test_number_of_network_passes(model_type, expected):
    """The number of network passes follows from the model type alone."""
    assert _number_of_network_passes(model_type) == expected


def test_polarizability_output_biases_are_counted_per_network_pass():
    """A polarizability model carries one output bias per network pass, not two in total.

    The two passes contribute a `b1` and a `b1_polar` at the top level of
    ``ann_parameters``, so counting those keys gives twice the number the layout of a
    single pass calls for.  Both readers therefore derive the count from the model type
    instead, which is what this pins.
    """
    model = read_model(POLARIZABILITY_FILES[0])
    top_level_biases = sorted(k for k in model.ann_parameters if k.startswith('b1'))
    assert top_level_biases == ['b1', 'b1_polar']
    assert _number_of_output_biases(False) == 1


@pytest.mark.parametrize('filename', POLARIZABILITY_FILES)
def test_polarizability_restart_round_trip(tmp_path, filename):
    """write_restart and read_restart agree on a polarizability model.

    Both network passes take part, so every head appears twice, once plain and once
    with the ``_polar`` suffix.
    """
    model = _with_bootstrapped_restart(filename)
    path = tmp_path / 'nep.restart'
    model.write_restart(str(path))

    rows = [line for line in path.read_text().splitlines() if line.strip()]
    # n_ann_parameters counts a single network pass, and a polarizability model has two, and
    # the rows of the parameters follow the three lines of the header
    assert len(rows) == 3 + 2 * model.n_ann_parameters + model.n_descriptor_parameters

    reloaded = read_model(filename)
    reloaded.read_restart(str(path))
    written = model.restart_parameters['ann_mu']
    read_back = reloaded.restart_parameters['ann_mu']
    keys = model.types
    for species in keys:
        assert sorted(read_back[species]) == sorted(written[species])
        for head, value in written[species].items():
            assert np.allclose(np.asarray(read_back[species][head], dtype=float),
                               np.asarray(value, dtype=float))
    for bias in ('b1', 'b1_polar'):
        assert read_back[bias] == pytest.approx(written[bias])


@pytest.mark.parametrize('filename', POLARIZABILITY_FILES)
def test_polarizability_restart_preserves_the_trained_biases(tmp_path, filename):
    """The global bias of each network pass survives the round trip as itself.

    The two biases differ from each other, so a value written to the slot belonging to
    the other pass would show here while still round-tripping a consistent tree.
    """
    model = read_model(filename)
    path = tmp_path / 'nep.restart'
    _with_bootstrapped_restart(filename).write_restart(str(path))
    reloaded = read_model(filename)
    reloaded.read_restart(str(path))

    ann_mu = reloaded.restart_parameters['ann_mu']
    for bias in ('b1', 'b1_polar'):
        assert ann_mu[bias] == pytest.approx(float(model.ann_parameters[bias]))


@pytest.mark.parametrize('filename', RESTART_ORDERING_FILES)
def test_restart_mu_reproduces_the_nep_txt_body(tmp_path, filename):
    """The mu column of a bootstrapped restart repeats the block parameters of nep.txt.

    A round trip on its own passes even when a value lands in the wrong slot, as long
    as both sides agree on the wrong slot, so the ordering is pinned against the copy of the
    model file that the converter of GPUMD wrote instead.  ``nep.restart`` holds the ANN and
    descriptor parameters in the same order as the block parameters of ``nep.txt``, which
    makes the two comparable value for value.
    """
    parameters = _format_1_parameters(_format_1_file(filename))
    model = _with_bootstrapped_restart(filename)
    path = tmp_path / 'nep.restart'
    model.write_restart(str(path))
    mu, _, _ = _get_restart_contents(str(path))

    expected = np.asarray(parameters)
    assert len(mu) == len(expected)
    assert np.array_equal(np.asarray(mu), expected)


def test_same_nepfile_value_mismatched_token_count():
    """Values that tokenize to a different number of tokens can never agree."""
    assert not _same_nepfile_value('1 2 3', '1 2')
    assert not _same_nepfile_value([1, 2], [1, 2, 3])


def test_set_restart_sigma_scale_sigma_requires_set_value():
    """set_restart_sigma rejects scale_sigma against a sigma that is still unset.

    Passing species bootstraps a restart for those species alone, which leaves the shared
    bias b1 unset, and the second call includes it.
    """
    model = read_model('tests/nep_models/qnep_BTO.txt')
    bootstrapped = model.set_restart_sigma(species=list(model.types))
    with pytest.raises(ValueError, match='scale_sigma'):
        bootstrapped.set_restart_sigma(strategy='scale_sigma', factor=2.0, target='all')


def test_restart_leaf_for_missing_counterpart_returns_none():
    """_restart_leaf_for returns None for a parameter head the restart tree does not carry.

    Every shipped model's restart tree carries every head its model has, so this is
    exercised directly by removing one head's restart entry rather than through a model
    whose restart happens to be missing one.
    """
    m = _load_nep4()
    species = m.types[0]
    restart = m.restart_parameters
    del restart['ann_mu'][species]['w0']
    del restart['ann_sigma'][species]['w0']
    assert _restart_leaf_for(restart, species, 'w0', 'w0') is None


def test_initialize_parameters_skips_leaf_without_restart_counterpart():
    """A leaf whose restart tree has no counterpart is left untouched rather than crashing.

    augment() always gives every new leaf a restart counterpart, so this situation only
    arises from a restart tree assembled or edited by other means; it is reproduced here by
    deleting one leaf's restart entry after augmenting.
    """
    augmented = _load_nep4().augment(n_neuron=35)
    species = augmented.types[0]
    del augmented.restart_parameters['ann_mu'][species]['w0']
    del augmented.restart_parameters['ann_sigma'][species]['w0']

    initialized = augmented.initialize_parameters(strategy='constant', value=1.0, target='all')
    np.testing.assert_array_equal(
        initialized.ann_parameters[species]['w0'], augmented.ann_parameters[species]['w0']
    )
    other_species = [s for s in augmented.types if s != species][0]
    assert np.all(initialized.ann_parameters[other_species]['w0'] == 1.0)


def test_initialize_parameters_shape_mismatch_raises():
    """A restart array whose shape no longer matches the live model parameter is rejected.

    Every shipped restart tree is kept shape-consistent with its model by augment()/
    set_restart_sigma(), so this is reproduced here by corrupting one restart entry's shape
    directly.
    """
    m = _load_nep4()
    species = m.types[0]
    m.restart_parameters['ann_mu'][species]['w0'] = (
        m.restart_parameters['ann_mu'][species]['w0'][:-1]
    )
    with pytest.raises(ValueError, match='Shape mismatch'):
        m.initialize_parameters(strategy='constant', value=0.0, target='all')


# ---- temperature models and models with two hidden layers ----

@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_read_temperature_model(nep_file):
    """The temperature is the last input of the network, with a scaler of 0.001."""
    model = read_model(nep_file)
    assert model.model_type == 'temperature'
    assert model.n_neuron_second_layer == 0
    n_input = model.n_descriptor_radial + model.n_descriptor_angular + 1
    assert len(model.q_scaler) == n_input
    assert model.q_scaler[-1] == pytest.approx(0.001)
    for species in model.types:
        assert model.ann_parameters[species]['w0'].shape == (model.n_neuron, n_input)
    assert (model.zbl is not None) == ('zbl' in nep_file)


@pytest.mark.parametrize('nep_file', TWO_LAYER_FILES)
def test_read_two_layer_model(nep_file):
    """Each network carries w0, b0, w1, b1 and w2, and the output bias is b2."""
    model = read_model(nep_file)
    n1, n2 = model.n_neuron, model.n_neuron_second_layer
    assert (n1, n2) == (4, 3)
    n_input = model.n_descriptor_radial + model.n_descriptor_angular
    shapes = {'w0': (n1, n_input), 'b0': (n1, 1), 'w1': (n2, n1), 'b1': (n2, 1), 'w2': (1, n2)}
    suffixes = ['', '_polar'] if model.model_type == 'polarizability' else ['']
    expected = {f'{head}{suffix}': shape for suffix in suffixes for head, shape in shapes.items()}
    for species in model.types:
        heads = model.ann_parameters[species]
        assert {name: value.shape for name, value in heads.items()} == expected
    assert set(model.ann_parameters) - set(model.types) == {f'b2{suffix}' for suffix in suffixes}


def test_two_layer_weights_follow_the_layout_of_nep():
    """The weights are sliced as `apply_ann_two_layers` in `nep_utilities.cuh` of GPUMD reads
    them: per species w0[n * dim + d], b0[n], w1[n * N1 + m], b1[n] and w2[n], followed by the
    output bias."""
    nep_file = TWO_LAYER_FILES[0]
    model = read_model(nep_file)
    _, parameters = _get_nep_contents(nep_file)
    n1, n2 = model.n_neuron, model.n_neuron_second_layer
    dim = model.n_descriptor_radial + model.n_descriptor_angular
    sizes = [('w0', n1 * dim), ('b0', n1), ('w1', n2 * n1), ('b1', n2), ('w2', n2)]
    offset = 0
    for species in model.types:
        for head, size in sizes:
            np.testing.assert_array_equal(model.ann_parameters[species][head].ravel(),
                                          parameters[offset:offset + size])
            offset += size
    assert model.ann_parameters['b2'] == parameters[offset]


@pytest.mark.parametrize('nep_file', TEMPERATURE_AND_TWO_LAYER_FILES)
def test_read_and_write_restart_of_temperature_and_two_layer_models(tmp_path, nep_file):
    """write_restart reproduces the values of the nep.restart file written by nep."""
    model = _load_with_restart(nep_file)
    written = tmp_path / 'nep.restart'
    model.write_restart(str(written))
    assert (_get_restart_contents(str(written))
            == _get_restart_contents(_format_1_file(_restart_file_of(nep_file))))


@pytest.mark.parametrize('nep_file', TEMPERATURE_AND_TWO_LAYER_FILES)
def test_parameter_counts_with_restart_cover_every_parameter(nep_file):
    """With a restart loaded, the category totals cover every row of nep.restart."""
    model = _load_with_restart(nep_file)
    total = sum(category['total'] for category in model.parameter_counts.values())
    assert total + len(model.q_scaler) == model.n_parameters
    mu, _, _ = _get_restart_contents(_restart_file_of(nep_file))
    assert total == len(mu)


@pytest.mark.parametrize('nep_file', TEMPERATURE_AND_TWO_LAYER_FILES)
def test_set_restart_sigma_reaches_every_parameter_of_temperature_and_two_layer_models(
        tmp_path, nep_file):
    """A restart bootstrapped from nep.txt carries a sigma for every parameter."""
    model = read_model(nep_file).set_restart_sigma(strategy='constant', value=0.25)
    assert model.n_unset_parameters == 0
    path = tmp_path / 'nep.restart'
    model.write_restart(str(path))
    _, sigma, _ = _get_restart_contents(str(path))
    assert len(sigma) == model.n_parameters - len(model.q_scaler)
    assert np.all(np.asarray(sigma) == 0.25)


@pytest.mark.parametrize('nep_file', TEMPERATURE_AND_TWO_LAYER_FILES)
def test_initialize_parameters_reaches_every_parameter_of_temperature_and_two_layer_models(
        tmp_path, nep_file):
    """initialize_parameters sets every parameter of the model and every restart mu."""
    model = _load_with_restart(nep_file).initialize_parameters(
        strategy='constant', value=0.5, target='all')
    model.write(str(tmp_path / 'nep.txt'), restart_file=str(tmp_path / 'nep.restart'))
    _, parameters = _get_nep_contents(str(tmp_path / 'nep.txt'))
    assert np.all(np.asarray(parameters[:-len(model.q_scaler)]) == 0.5)
    mu, _, _ = _get_restart_contents(str(tmp_path / 'nep.restart'))
    assert np.all(np.asarray(mu) == 0.5)


@pytest.mark.parametrize('nep_file', TWO_LAYER_FILES)
def test_initialize_parameters_network_weights_of_two_layer_models(tmp_path, nep_file):
    """component='network_weights' reaches every network parameter and nothing else."""
    original = _load_with_restart(nep_file)
    model = original.initialize_parameters(
        strategy='constant', value=0.5, component='network_weights', target='all')
    model.write(str(tmp_path / 'nep.txt'))
    _, parameters = _get_nep_contents(str(tmp_path / 'nep.txt'))
    _, original_parameters = _get_nep_contents(_format_1_file(nep_file))
    n_network = original.parameter_counts['network_weights']['total']
    assert np.all(np.asarray(parameters[:n_network]) == 0.5)
    assert parameters[n_network:] == original_parameters[n_network:]


def test_training_parameters_of_two_layer_model():
    """neuron carries the sizes of both hidden layers."""
    model = read_model(TWO_LAYER_FILES[0])
    assert model.training_parameters['neuron'] == [4, 3]
    assert read_model(TEMPERATURE_FILES[0]).training_parameters['neuron'] == 3


@pytest.mark.parametrize('nep_file', TEMPERATURE_AND_TWO_LAYER_FILES)
def test_write_nepfile_reproduces_neuron_and_model_type_of_the_training_input(tmp_path, nep_file):
    """write_nepfile writes the neuron and model_type of the nep.in used for training."""
    read_model(nep_file).write_nepfile(str(tmp_path / 'nep.in'))
    written = read_nepfile(str(tmp_path / 'nep.in'))
    training_input = read_nepfile(nep_file.replace('.txt', '.in'))
    assert written['neuron'] == training_input['neuron']
    # nep defaults to model_type 0
    assert written['model_type'] == training_input.get('model_type', 0)


_STRUCTURAL_METHODS = [
    pytest.param(lambda m: m.augment(n_neuron=m.n_neuron + 1), id='augment'),
    pytest.param(lambda m: m.add_species(['Ag']), id='add_species'),
    pytest.param(lambda m: m.remove_species(['Au']), id='remove_species'),
    pytest.param(lambda m: m.keep_species(['Au']), id='keep_species'),
    pytest.param(lambda m: m.reorder(['Cu', 'Au']), id='reorder'),
    pytest.param(lambda m: m.prune(n_neuron=m.n_neuron - 1), id='prune'),
]


@pytest.mark.parametrize('nep_file', TWO_LAYER_FILES)
@pytest.mark.parametrize('call', _STRUCTURAL_METHODS)
def test_structural_methods_refuse_two_layer_models(nep_file, call):
    """The structural methods do not support two hidden layers."""
    with pytest.raises(ValueError, match='two hidden layers'):
        call(_load_with_restart(nep_file))


def _free_energy(model, structure, tmp_path, temperature=700):
    """Returns the free energy of a structure as CPUNEP evaluates the written model."""
    filename = str(tmp_path / 'evaluated_nep.txt')
    model.write(filename)
    structure = structure.copy()
    structure.calc = CPUNEP(filename, temperature=temperature)
    return structure.get_potential_energy()


def _rattled_aucu(symbols='AuCuCuCu'):
    structure = bulk('Cu', 'fcc', a=3.7, cubic=True)
    structure.symbols = symbols
    structure.rattle(0.08, seed=3)
    return structure


# Each call returns the new model and the symbols of a structure it evaluates like the
# original model, which a structure of the species the call keeps does.
_ENERGY_PRESERVING_CALLS = [
    pytest.param(lambda m: (m.augment(n_neuron=m.n_neuron + 2), 'AuCuCuCu'),
                 id='augment n_neuron'),
    pytest.param(lambda m: (m.augment(l_max_4b=2, l_max_5b=1), 'AuCuCuCu'),
                 id='augment descriptor'),
    pytest.param(lambda m: (m.augment(l_max_4b=2).prune(l_max_4b=0), 'AuCuCuCu'),
                 id='augment and prune descriptor'),
    pytest.param(lambda m: (m.add_species(['Ag'], seed=1), 'AuCuCuCu'), id='add_species'),
    pytest.param(lambda m: (m.remove_species(['Cu']), 'AuAuAuAu'), id='remove_species'),
    pytest.param(lambda m: (m.keep_species(['Cu']), 'CuCuCuCu'), id='keep_species'),
    pytest.param(lambda m: (m.reorder(['Cu', 'Au']), 'AuCuCuCu'), id='reorder'),
]


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
@pytest.mark.parametrize('call', _ENERGY_PRESERVING_CALLS)
def test_structural_methods_preserve_free_energy_of_temperature_models(
        tmp_path, nep_file, call):
    """A structural method keeps the temperature as the last input of the network, so the
    free energy at a fixed temperature is unchanged where the method keeps the network."""
    original = _load_with_restart(nep_file)
    model, symbols = call(original)
    structure = _rattled_aucu(symbols)
    assert model.q_scaler[-1] == original.q_scaler[-1]
    for species in model.types:
        assert model.ann_parameters[species]['w0'].shape[1] == len(model.q_scaler)
    assert _free_energy(model, structure, tmp_path) == pytest.approx(
        _free_energy(original, structure, tmp_path), abs=1e-10)
    # the temperature takes part in the comparison
    assert _free_energy(model, structure, tmp_path, temperature=50) != pytest.approx(
        _free_energy(model, structure, tmp_path), abs=1e-6)


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_augment_and_prune_keep_temperature_column_of_temperature_models(nep_file):
    """The weights and the restart of the temperature input stay in the last column of w0."""
    original = _load_with_restart(nep_file)
    for model in (original.augment(l_max_4b=2, n_neuron=original.n_neuron + 1),
                  original.prune(n_neuron=original.n_neuron - 1)):
        n_kept = min(model.n_neuron, original.n_neuron)
        assert len(model.q_scaler) == _number_of_network_inputs(
            model.n_descriptor_radial + model.n_descriptor_angular, 'temperature')
        for species in model.types:
            for parameters, reference in (
                    (model.ann_parameters[species],
                     original.ann_parameters[species]),
                    (model.restart_parameters['ann_mu'][species],
                     original.restart_parameters['ann_mu'][species]),
                    (model.restart_parameters['ann_sigma'][species],
                     original.restart_parameters['ann_sigma'][species])):
                w0 = parameters['w0']
                reference_w0 = reference['w0']
                assert set(w0[:n_kept, -1]) <= set(reference_w0[:, -1])
                if model.n_neuron > original.n_neuron:
                    assert np.array_equal(w0[:n_kept, -1], reference_w0[:, -1])


def test_augment_limits_descriptor_of_temperature_model():
    """The temperature takes one of the 150 network inputs that the gpumd executable of GPUMD
    and CPUNEP hold."""
    model = _load_with_restart(TEMPERATURE_FILES[0])
    # the augmented descriptor has 150 components, 85 of them angular
    model.n_max_angular = 16
    model.n_descriptor_angular = 17 * model.l_max_3b
    model.n_max_radial = 150 - 17 * (model.l_max_3b + 1) - 1
    model.n_descriptor_radial = model.n_max_radial + 1
    with pytest.raises(ValueError, match='150 descriptor components.*at most 149'):
        model.augment(l_max_4b=2)


def test_augment_limits_neurons():
    """The augmented model holds at most the 300 neurons that format 1 of nep.txt and CPUNEP
    hold for one hidden layer."""
    model = _load_with_restart(NEP4_FILE)
    assert model.augment(n_neuron=300).n_neuron == 300
    with pytest.raises(ValueError, match='301 neurons.*at most 300'):
        model.augment(n_neuron=301)


@pytest.mark.parametrize('nep_file', TWO_LAYER_FILES)
def test_cpunep_refuses_two_layer_models(nep_file):
    """The CPU implementation does not support two hidden layers."""
    with pytest.raises(ValueError, match='two hidden layers'):
        CPUNEP(nep_file)


def _aucu_structure():
    structure = bulk('Cu', 'fcc', a=3.6, cubic=True)
    structure.symbols[0] = 'Au'
    return structure


@pytest.mark.parametrize('nep_file', TWO_LAYER_FILES)
def test_get_descriptors_refuses_two_layer_models(nep_file):
    """get_descriptors does not support two hidden layers."""
    with pytest.raises(ValueError, match='two hidden layers'):
        get_descriptors(_aucu_structure(), nep_file)


@pytest.mark.parametrize('nep_file', TWO_LAYER_FILES)
def test_evaluation_refuses_two_layer_models(nep_file):
    """The functions that evaluate a model on the CPU refuse two hidden layers."""
    evaluate = {
        'dipole': get_dipole,
        'polarizability': get_polarizability,
    }.get(read_model(nep_file).model_type, get_potential_forces_and_virials)
    with pytest.raises(ValueError, match='two hidden layers'):
        evaluate(_aucu_structure(), nep_file)


def test_read_model_refuses_charge_model_with_two_hidden_layers(tmp_path):
    """nep supports two hidden layers for models without charges only."""
    lines = Path('tests/nep_models/qnep_BTO.txt').read_text().splitlines(keepends=True)
    index = next(k for k, line in enumerate(lines) if line.startswith('ANN'))
    lines[index] = lines[index].replace(' 0\n', ' 3\n')
    path = tmp_path / 'nep.txt'
    path.write_text(''.join(lines))
    with pytest.raises(ValueError, match='two hidden layers'):
        read_model(str(path))


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_read_model_refuses_temperature_model_with_two_hidden_layers(tmp_path, nep_file):
    """nep evaluates a temperature model with the kernel for one hidden layer whatever the
    ANN line says, so a temperature model with two hidden layers is refused."""
    text = Path(nep_file).read_text().replace('ANN 3 0', 'ANN 3 2')
    path = tmp_path / 'nep.txt'
    path.write_text(text)
    with pytest.raises(ValueError, match='one hidden layer'):
        read_model(str(path))


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep4_vdw_PbTe.txt',
    'tests/nep_models/nep4_zbl_vdw_PbTe.txt',
])
def test_read_model_refuses_vdw_model_with_two_hidden_layers(tmp_path, nep_file):
    """nep supports two hidden layers only for models without a van der Waals term."""
    lines = Path(nep_file).read_text().splitlines(keepends=True)
    index = next(k for k, line in enumerate(lines) if line.startswith('ANN'))
    lines[index] = lines[index].replace(' 0\n', ' 2\n')
    path = tmp_path / 'nep.txt'
    path.write_text(''.join(lines))
    with pytest.raises(ValueError, match='without charges or a van der Waals term'):
        read_model(str(path))


def _set_second_layer(n_neuron_second_layer):
    def change(model):
        model.n_neuron_second_layer = n_neuron_second_layer
    return change


def _set_model_type(model_type):
    def change(model):
        model.model_type = model_type
    return change


def _drop_temperature_scaler(model):
    model.q_scaler = model.q_scaler[:-1]


def _drop_output_bias(model):
    del model.ann_parameters['b2']
    del model.restart_parameters['ann_mu']['b2']
    del model.restart_parameters['ann_sigma']['b2']


@pytest.mark.parametrize('nep_file, change', [
    pytest.param(TWO_LAYER_FILES[0], _set_second_layer(0), id='two layers read as one'),
    pytest.param(TWO_LAYER_FILES[0], _set_second_layer(5), id='second layer resized'),
    pytest.param(TWO_LAYER_FILES[-1], _set_second_layer(0), id='polarizability read as one'),
    pytest.param(TEMPERATURE_FILES[0], _set_second_layer(2), id='one layer read as two'),
    pytest.param(TEMPERATURE_FILES[0], _set_model_type('potential'), id='temperature input lost'),
    pytest.param(TEMPERATURE_FILES[0], _drop_temperature_scaler, id='temperature scaler lost'),
    pytest.param(TWO_LAYER_FILES[0], _drop_output_bias, id='output bias lost'),
])
def test_write_refuses_architecture_that_disagrees_with_the_weights(tmp_path, nep_file, change):
    """Model.write and Model.write_restart refuse a model whose architecture fields disagree
    with the stored weights, before they open the file."""
    model = _load_with_restart(nep_file)
    change(model)
    for write in (model.write, model.write_restart):
        path = tmp_path / 'written'
        with pytest.raises(ValueError, match='match the architecture of the model'):
            write(str(path))
        assert not path.exists()
