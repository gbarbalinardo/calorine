import tempfile

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read

from calorine.calculators import CPUNEP
from calorine.nep import get_dipole, get_polarizability, read_model


def test_read_potential_case1():
    """Reads a NEP3 nep.txt file"""
    potential = read_model('tests/nep_models/nep3_v3.8_CH_zbl.txt')
    assert potential.zbl == (1, 2)
    assert potential.radial_cutoff == 8
    assert potential.angular_cutoff == 4
    assert potential.n_max_radial == 8
    assert potential.n_max_angular == 6
    assert potential.l_max_3b == 4
    assert potential.l_max_4b == 2
    assert potential.l_max_5b == 0
    assert potential.n_basis_radial == 12
    assert potential.n_basis_angular == 12
    assert potential.n_neuron == 50


def test_read_potential_case2():
    """Reads a NEP3 nep.txt file"""
    potential = read_model('tests/nep_models/CsPbI3-SCAN.txt')
    assert potential.radial_cutoff == 8
    assert potential.angular_cutoff == 4
    assert potential.max_neighbors_radial == 74
    assert potential.max_neighbors_angular == 14
    assert potential.n_max_radial == 8
    assert potential.n_max_angular == 6
    assert potential.l_max_3b == 4
    assert potential.l_max_4b == 0
    assert potential.l_max_5b == 0
    assert potential.n_basis_radial == 8
    assert potential.n_basis_angular == 8
    assert potential.n_neuron == 50


def test_read_potential_case3():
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
    assert potential.n_basis_radial == 8
    assert potential.n_basis_angular == 8
    assert potential.n_neuron == 30


@pytest.mark.parametrize(
    'nep_file,expected', [('tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt', None),
                          ('tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt', [1.1, 0.9]),
                          ('tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
                           [1.1, 0.9, 0.2])]
                          )
def test_read_potential_typewise_cutoffs(nep_file, expected):
    """
    Reads NEP models with and without typewise cutoffs, both regular and zbl.
    """
    potential = read_model(nep_file)
    if expected is None:
        assert potential.radial_typewise_cutoff_factor is None
        assert potential.angular_typewise_cutoff_factor is None
        assert potential.zbl_typewise_cutoff_factor is None
    else:
        if len(expected) == 2:
            assert potential.radial_typewise_cutoff_factor == expected[0]
            assert potential.angular_typewise_cutoff_factor == expected[1]
        if len(expected) == 3:
            assert potential.radial_typewise_cutoff_factor == expected[0]
            assert potential.angular_typewise_cutoff_factor == expected[1]
            assert potential.zbl_typewise_cutoff_factor == expected[2]


@pytest.mark.parametrize(
    'nep_file', ['tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt',
                 'tests/nep_models/nep4_PbTe.txt',
                 'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
                 'tests/nep_models/nep5_PbTe.txt',
                 'tests/nep_models/nep3_v3.8_CH_zbl.txt']
)
def test_potential_read_and_write_case1(nep_file):
    """
    Reads and rewrites a NEP nep.txt file, and verifies that
    the energies are consistent.

    Test is performed both with NEP3, NEP4 and NEP5 potentials.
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
    potential = read_model(fname)
    potential.types = np.flip(types)
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
    assert np.allclose(new_data, ref_data)


@pytest.mark.parametrize(
    'nep_file', ['tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt',
                 'tests/nep_models/nep4_PbTe.txt',
                 'tests/nep_models/nep5_PbTe.txt'
                 ]
)
def test_potential_read_and_write_zero_parameters(nep_file):
    """
    Reads a NEP.txt file and sets all parameters to zero.
    Verifies that the prediction is exactly zero.

    Test is performed with a NEP3, a NEP4 and a NEP5 potential.
    """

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
        read_model(tmp.name)  # Read the model again to ensure it is still properly formatted.
    assert np.allclose(new_data, np.zeros(ref_data.shape))


@pytest.mark.parametrize(
    'nep_file,types,conf_file,nep_version',
    [
        (
            'tests/nep_models/nep3_polarizability_BaZrO3.txt',
            ['Zr', 'O', 'Ba'],
            'tests/example_files/polarizability/BaZrO3.xyz',
            3,
        ),
        (
            'tests/nep_models/nep3_GPUMD@a33bdf9_BaZrO3_zbl_polarizability.txt',
            ['Zr', 'O', 'Ba'],
            'tests/example_files/polarizability/BaZrO3.xyz',
            3,
        ),
        (
            'tests/nep_models/nep4_polarizability_water_tnep.txt',
            ['H', 'O'],
            'tests/example_files/polarizability/H2O.xyz',
            4,
        ),
    ],
)
def test_potential_read_and_write_polarizability_model(
    nep_file, types, conf_file, nep_version
):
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
    if nep_version == 3:
        par = potential.ann_parameters['all_species']
        assert np.all(par['w0'].shape == par['w0_polar'].shape)
        assert np.all(par['w1'].shape == par['w1_polar'].shape)
    elif nep_version == 4:
        for s in types:
            par = potential.ann_parameters[s]
            assert np.all(par['w0'].shape == par['w0_polar'].shape)
            assert np.all(par['w1'].shape == par['w1_polar'].shape)
    else:
        raise ValueError(f'Unknown nep version {nep_version}')
    assert isinstance(par['b0_polar'], np.ndarray)
    assert isinstance(potential.ann_parameters['b1_polar'], float)


@pytest.mark.parametrize('nep_file', ['tests/nep_models/nep4_dipole_Christian.txt'])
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
    potential.types = ['H', 'C', 'F', 'Si']
    assert potential.model_type == 'dipole'
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_dipole(conf, tmp.name)
    assert np.allclose(new_data, ref_data)


def test_potential_read_and_write_case2():
    """Reads a NEP3 nep.txt file"""

    def get_energies(confs, fname):
        energies = []
        for conf in confs:
            conf.calc = CPUNEP(fname)
            energies.append(conf.get_potential_energy())
        return np.array(energies)

    confs = []
    confs.append(bulk('Cs', crystalstructure='fcc', a=4))
    confs.append(bulk('Pb', crystalstructure='fcc', a=4))
    confs.append(bulk('I', crystalstructure='fcc', a=4))

    fname = 'tests/nep_models/CsPbI3-SCAN.txt'
    ref_data = get_energies(confs, fname)

    potential = read_model(fname)
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
    assert np.allclose(new_data, ref_data)

    potential = read_model(fname)
    potential.types = ['I', 'Cs', 'Pb']
    with tempfile.NamedTemporaryFile() as tmp:
        potential.write(tmp.name)
        new_data = get_energies(confs, tmp.name)
    assert np.allclose(new_data, ref_data)


def test_potential_str():
    fname = 'tests/nep_models/CsPbI3-SCAN.txt'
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
    'nep_file', ['tests/nep_models/CsPbI3-SCAN.txt',
                 'tests/nep_models/nep4_PbTe.txt',
                 'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt']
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
        'n_max_radial',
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


def test_read_invalid_nep_version(tmp_path):
    """Should fail, raising an ValueError."""
    p = tmp_path / 'nep.txt'
    rows = ['nep1337 2 C H',
            'cutoff 8 4 12 12',
            'n_max 8 6',
            'basis_size 12 12',
            'l_max 4 2 0',
            'ANN 50 0'
            '100']
    rows.append('1.0')
    text = '\n'.join(rows)
    p.write_text(text)
    with pytest.raises(AssertionError) as e:
        read_model(p)
    assert 'Invalid model file; only NEP versions 3, 4 and 5 are currently supported' in str(e)


def test_read_invalid_keyword(tmp_path):
    """Should fail, raising a ValueError."""
    p = tmp_path / 'nep.txt'
    p.write_text('unknown\n')
    with pytest.raises(ValueError) as e:
        read_model(p)
    assert 'Unknown field: unknown' in str(e)


def test_potential_read_and_write_old_polarizability_model():
    """
    Tries to read an old polarizability model (GPUMD <=v3.8),
    which doesn't have model type in header.
    """
    fname = './tests/nep_models/nep3_v3.8_BaZrO3_polarizability.txt'
    with pytest.raises(AssertionError) as e:
        read_model(fname)
    assert '`nep3_polarizability`' in str(e)
