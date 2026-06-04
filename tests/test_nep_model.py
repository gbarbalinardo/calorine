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
    assert potential.has_q_112 == 0
    assert potential.has_q_123 == 0
    assert potential.has_q_233 == 0
    assert potential.has_q_134 == 0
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
    assert potential.has_q_112 == 0
    assert potential.has_q_123 == 0
    assert potential.has_q_233 == 0
    assert potential.has_q_134 == 0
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
    assert potential.has_q_112 == 0
    assert potential.has_q_123 == 0
    assert potential.has_q_233 == 0
    assert potential.has_q_134 == 0
    assert potential.n_basis_radial == 8
    assert potential.n_basis_angular == 8
    assert potential.n_neuron == 30


@pytest.mark.parametrize('charge_mode', [0, 1, 2])
def test_read_model_charge(charge_mode):
    """Reads a qNEP nep.txt file"""
    potential = read_model(f'tests/nep_models/nep_cm{charge_mode}.txt')
    model_type = 'potential_with_charges' if charge_mode > 0 else 'potential'
    assert potential.model_type == model_type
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
    'nep_file,expected', [('tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt', None),
                          ('tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs.txt',
                           ([8, 6], [4, 3])),
                          ('tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
                           ([8, 6], [4, 3]))])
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
    'nep_file', ['tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt',
                 'tests/nep_models/nep4_PbTe.txt',
                 'tests/nep_models/nep5_PbTe.txt'
                 ]
)
def test_potential_read_and_write_zero_parameters(nep_file):
    """
    Reads a NEP.txt file and sets all parameters to zero.
    Verifies that the prediction is exactly zero.

    Test is performed with a NEP2, a NEP4 and a NEP5 potential.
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


@pytest.mark.parametrize(
    'nep_file,nep_restart,expected_keys', [
        ('tests/nep_models/nep4_PbTe.txt',
         'tests/nep_models/nep4_PbTe.restart',
         ['Pb', 'Te', 'b1']),
        ('tests/nep_models/nep3_benzene.txt',
         'tests/nep_models/nep3_benzene.restart',
         ['all_species', 'b1'])
        ]
)
def test_read_nep_restart(nep_file, nep_restart, expected_keys):
    """Reads a nep.restart file"""
    potential = read_model(nep_file, restart_file=nep_restart)
    restart = potential.restart_parameters
    assert set(restart.keys()) == set(
            ['ann_mu',
             'ann_sigma',
             'radial_descriptor_mu',
             'radial_descriptor_sigma',
             'angular_descriptor_mu',
             'angular_descriptor_sigma'])
    assert set(restart['ann_mu'].keys()) == set(expected_keys)
    assert set(potential.ann_parameters.keys()) == set(expected_keys)


@pytest.mark.parametrize(
    'nep_file,nep_restart', [
        ('tests/nep_models/nep4_PbTe.txt',
         'tests/nep_models/nep4_PbTe.restart')]
)
def test_write_nep_restart(tmp_path, nep_file, nep_restart):
    """Reads and writes a nep.restart file"""
    potential = read_model(nep_file, restart_file=nep_restart)

    new_nep = tmp_path / 'nep.txt'
    new_restart = tmp_path / 'nep.restart'
    potential.write(new_nep, restart_file=new_restart)
    with open(nep_restart, 'r') as f:
        with open(new_restart, 'r') as n:
            original_lines = f.readlines()
            new_lines = n.readlines()
            print(new_lines[0])
            for l1, l2 in zip(original_lines, new_lines):
                assert l1 == l2


@pytest.mark.parametrize(
    'nep_file,nep_restart', [
        ('tests/nep_models/nep4_PbTe.txt',
         'tests/nep_models/nep4_PbTe.restart')]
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
    n_radial = len(potential.types)**2 * (
            (potential.n_max_radial + 1) * (potential.n_basis_radial + 1))
    angular_start = descriptors_start + n_radial
    with open(nep_restart, 'r') as f:
        with open(new_restart, 'r') as n:
            original_lines = f.readlines()
            new_lines = n.readlines()
            for i, (l1, l2) in enumerate(zip(original_lines, new_lines)):
                if i >= descriptors_start and i < angular_start:
                    # If we are looking at the radial descriptors
                    split1 = l1.strip().split(' ')
                    split2 = l2.strip().split(' ')
                    mu1, sigma1 = split1[0], split1[-1]
                    mu2, sigma2 = split2[0], split2[-1]
                    assert mu1 == mu2
                    assert float(sigma2) == 0.0
                    assert float(sigma1) != 0.0
                else:
                    assert l1 == l2


@pytest.mark.parametrize(
    'nep_file,nep_restart,n_parameters,to_remove,remaining', [
        ('tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt',
         None, 1081, 'Te', ['Pb']),  # Should be unmodified
        ('tests/nep_models/nep4_PbTe.txt',
         None, 1081, 'Te', ['Pb']),
        ('tests/nep_models/nep3_polarizability_BaZrO3.txt',
         None, 669, 'Zr', ['O', 'Ba']),
        ('tests/nep_models/nep4_polarizability_water_tnep.txt',
         None, 1225, 'H', ['O']),
        ('tests/nep_models/nep5_PbTe.txt',
         None,
         1082, 'Te', ['Pb']),
        ('tests/nep_models/nep3_benzene.txt',
         'tests/nep_models/nep3_benzene.restart',
         2196, 'H', ['C']),
        ('tests/nep_models/nep4_PbTe.txt',
         'tests/nep_models/nep4_PbTe.restart',
         1081, 'Te', ['Pb']),
        ]
)
def test_modify_species(tmp_path,
                        nep_file,
                        nep_restart,
                        n_parameters,
                        to_remove,
                        remaining):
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
    model.remove_species(species_to_remove)

    # 3. Assertions to verify the changes
    # --- Check types tuple ---
    assert to_remove not in model.types
    assert len(model.types) == original_n_types - 1

    # --- Check parameter counts ---
    # The number of parameters should decrease after removing a species
    assert model.n_parameters < original_n_params
    assert model.n_descriptor_parameters < original_n_desc_params

    # For NEP4/5, ANN parameters should decrease. For NEP3, they remain the same.
    if model.version > 3:
        assert model.n_ann_parameters < original_n_ann_params
    else:
        assert model.n_ann_parameters == original_n_ann_params

    # Assert that the number of parameters matches the expected
    assert model.n_parameters == n_parameters

    # --- Check internal data structures ---
    # ANN parameters should not contain keys for the removed species in NEP4/5
    if model.version > 3:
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
            # Check ANN restart data (NEP4/5 only)
            if model.version > 3:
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
    'nep_file,to_remove', [
        ('tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt',
         'X'),  # Should be unmodified
        ('tests/nep_models/nep4_PbTe.txt',
         'Ha'),
        ('tests/nep_models/nep3_polarizability_BaZrO3.txt',
         'Te'),
        ('tests/nep_models/nep4_polarizability_water_tnep.txt',
         'P'),
        ('tests/nep_models/nep4_PbTe.txt',
         None),
        ]
)
def test_remove_species_invalid_species(nep_file, to_remove):
    """Should throw when trying to remove an invalid species"""
    model = read_model(nep_file)
    with pytest.raises(ValueError,
                       match=f'{to_remove} is not a species supported by the NEP model'):
        model.remove_species([to_remove])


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


def test_read_malformed_restart(tmp_path):
    """Should fail, raising an IOError."""
    nep_file = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    model = read_model(nep_file)

    p = tmp_path / 'nep.restart'
    rows = [str(i) for i in range(7)]
    text = '\n'.join(rows)
    p.write_text(text)

    with pytest.raises(IOError) as e:
        model.read_restart(p)
    assert 'Failed to parse line 0 from' in str(e)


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


def test_read_restart_invalid_nep_version(tmp_path):
    """Should fail, raising an ValueError."""
    nep_file = 'tests/nep_models/nep4_PbTe.txt'
    restart_file = 'tests/nep_models/nep4_PbTe.restart'
    model = read_model(nep_file)
    model.version = 1337
    with pytest.raises(ValueError) as e:
        model.read_restart(restart_file)
    assert 'Cannot load nep.restart for NEP model version 1337' in str(e)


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


@pytest.mark.parametrize('has_q_112,has_q_123,has_q_233,has_q_134,expected_line', [
    (0, 0, 0, 0, 'l_max 4 2 0'),
    (1, 0, 0, 0, 'l_max 4 2 0 1'),
    (0, 1, 0, 0, 'l_max 4 2 0 0 1'),
    (0, 0, 1, 0, 'l_max 4 2 0 0 0 1'),
    (1, 1, 1, 0, 'l_max 4 2 0 1 1 1'),
    (0, 0, 0, 1, 'l_max 4 2 0 0 0 0 1'),
    (1, 1, 1, 1, 'l_max 4 2 0 1 1 1 1'),
])
def test_extended_l_max_write_format(tmp_path, has_q_112, has_q_123, has_q_233, has_q_134,
                                     expected_line):
    """Verify that has_q_* flags are written in the correct conditional format."""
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
