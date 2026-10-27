import subprocess
import tempfile
from os.path import join as join_path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read
from ase.units import GPa

from calorine.calculators import CPUNEP
from calorine.env import calorine_getenv
from calorine.nep import (
    read_loss,
    read_model,
    read_nepfile,
    read_structures,
    setup_training,
    write_structures,
)


@pytest.fixture
def nep_parameters():
    return dict(version=4,
                type=[2, 'Au', 'Cu'],
                cutoff=[4, 4],
                n_max=[2, 1],
                l_max=[4, 0],
                lambda_1=0.1,
                lambda_2=0.2,
                lambda_e=1,
                lambda_f=5,
                lambda_v=0.2,
                neuron=2,
                generation=1000)


@pytest.fixture
def structures():
    structures = []

    structure = bulk('AuCu', crystalstructure='rocksalt', a=7.0)
    structure[0].z += 0.1
    structure.calc = EMT()
    structures.append(structure)

    structure = bulk('AuCu', crystalstructure='rocksalt', a=7.0)
    structure[0].z += 0.15
    structure.calc = EMT()
    structures.append(structure)

    return structures


@pytest.fixture
def setup_parameters(request):
    if request.param == 'kfold':
        return dict(mode='kfold',
                    n_splits=2,
                    seed=42,
                    overwrite=True)
    elif request.param == 'bagging':
        return dict(mode='bagging',
                    train_fraction=0.5,
                    seed=42,
                    n_splits=None,
                    overwrite=True)


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
@pytest.mark.gpumd
def test_nep_execution(nep_parameters, structures, setup_parameters):
    """This function tests running the nep executable with input generated
    by calorine. Since running the nep binary takes a couple of
    seconds to produce parsable output. The function contains
    multiple tests (rather than splitting them up in several different
    functions.)

    Note that this test requires the test runner to have a compatible GPU.
    """
    with tempfile.TemporaryDirectory() as tmpdirname:
        setup_parameters['rootdir'] = tmpdirname
        setup_training(nep_parameters, structures, **setup_parameters)

        path = join_path(setup_parameters['rootdir'], 'nepmodel_full')
        result = subprocess.run(
            [calorine_getenv('NEP_COMMAND')], capture_output=True, cwd=path)
        assert 'Finished running nep.' in str(result.stdout)

        # check that read_loss runs
        _ = read_loss(join_path(path, 'loss.out'))

        # check that read_nepfile runs
        _ = read_nepfile(join_path(path, 'nep.in'))

        # test read_structures
        train_structures, test_structures = read_structures(path)
        train_structures_ref = read(join_path(path, 'train.xyz'), ':')

        assert len(train_structures) == len(train_structures_ref), \
            'number of training structures inconsistent'
        assert len(test_structures) == 0, \
            'nepmodel_full should contain no test structures'

        for sref, s in zip(structures, train_structures):
            assert len(sref) == len(s)
            assert np.allclose(sref.positions, s.positions, atol=1e-6)
            assert np.allclose(sref.get_forces(), s.get_forces(), atol=1e-6)
            assert np.allclose(sref.cell, s.cell, atol=1e-6)
            assert np.all(sref.symbols == s.symbols)

            for key in ['energy_predicted', 'energy_target',
                        'virial_predicted', 'virial_target',
                        'stress_predicted', 'stress_target']:
                assert key in s.info
            for key in ['force_predicted', 'force_target']:
                assert key in s.arrays

            assert np.allclose(sref.get_forces(), s.arrays['force_target'], atol=1e-6)
            assert np.isclose(sref.get_potential_energy() / len(sref),
                              s.info['energy_target'], atol=1e-6)
            stress = -sref.get_stress() / GPa
            assert np.allclose(stress, s.info['stress_target'], atol=1e-6)


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
    'tests/nep_models/nep4_two_layers_AuCu.txt',
    'tests/nep_models/nep4_zbl_two_layers_AuCu.txt',
    'tests/nep_models/nep4_dipole_two_layers_AuCu.txt',
    'tests/nep_models/nep4_polarizability_two_layers_AuCu.txt',
])
@pytest.mark.gpumd
def test_nep_accepts_written_temperature_and_two_layer_models(tmp_path, nep_file):
    """nep runs in prediction mode on the nep.txt and nep.in written for a temperature model
    or a model with two hidden layers, which requires the two files to agree."""
    model = read_model(nep_file)
    model.write(str(tmp_path / 'nep.txt'))
    model.write_nepfile(str(tmp_path / 'nep.in'), {'prediction': 1})
    structure = bulk('Cu', 'fcc', a=3.6, cubic=True)
    structure.symbols[0] = 'Au'
    structure.calc = EMT()
    structure.info['temperature'] = 300.0
    write_structures(str(tmp_path / 'train.xyz'), [structure])

    result = subprocess.run(
        [calorine_getenv('NEP_COMMAND')], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Finished running nep.' in result.stdout


def _network_energy(model, species, q):
    """Evaluates the network of one species as nep does, subtracting every bias."""
    heads = model.ann_parameters[species]
    x1 = np.tanh(heads['w0'] @ q - heads['b0'][:, 0])
    if model.n_neuron_second_layer > 0:
        x2 = np.tanh(heads['w1'] @ x1 - heads['b1'][:, 0])
        return heads['w2'][0] @ x2 - model.ann_parameters['b2']
    return heads['w1'][0] @ x1 - model.ann_parameters['b1']


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_two_layers_AuCu.txt',
])
@pytest.mark.gpumd
def test_parsed_temperature_and_two_layer_networks_reproduce_nep(tmp_path, nep_file):
    """The networks read by read_model, evaluated on the descriptors written by nep, reproduce
    the energies nep predicts, which pins the order and the shapes of the weights."""
    model = read_model(nep_file)
    model.write(str(tmp_path / 'nep.txt'))
    model.write_nepfile(str(tmp_path / 'nep.in'), {'prediction': 1, 'output_descriptor': 2})
    structures = []
    for k in range(3):
        structure = bulk('Cu', 'fcc', a=3.6 + 0.05 * k, cubic=True)
        structure.symbols[k] = 'Au'
        structure.rattle(0.05, seed=k)
        structure.calc = EMT()
        structure.info['temperature'] = 200.0 * (k + 1)
        structures.append(structure)
    write_structures(str(tmp_path / 'train.xyz'), structures)
    result = subprocess.run(
        [calorine_getenv('NEP_COMMAND')], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    # one row of scaled descriptor components per atom
    descriptors = iter(np.loadtxt(tmp_path / 'descriptor.out'))
    predicted = np.loadtxt(tmp_path / 'energy_train.out')[:, 0]
    for structure, energy in zip(structures, predicted):
        energies = []
        for species in structure.get_chemical_symbols():
            q = next(descriptors)
            if model.model_type == 'temperature':
                # nep writes the descriptor components and sets the temperature input itself
                q[-1] = structure.info['temperature'] * model.q_scaler[-1]
            energies.append(_network_energy(model, species, q))
        assert np.mean(energies) == pytest.approx(energy, abs=1e-5)


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
])
@pytest.mark.gpumd
def test_cpunep_temperature_model_agrees_with_nep(tmp_path, nep_file):
    """CPUNEP reproduces the energies, forces and virials that nep predicts for a temperature
    model at three temperatures."""
    model = read_model(nep_file)
    model.write(str(tmp_path / 'nep.txt'))
    model.write_nepfile(str(tmp_path / 'nep.in'), {'prediction': 1})
    structures = []
    for k, temperature in enumerate([50.0, 300.0, 1200.0]):
        structure = bulk('Cu', 'fcc', a=3.6 + 0.04 * k, cubic=True).repeat((2, 1, 1))
        structure.symbols[[k, k + 3]] = 'Au'
        structure.rattle(0.08, seed=k)
        structure.calc = EMT()
        structure.info['temperature'] = temperature
        structures.append(structure)
    write_structures(str(tmp_path / 'train.xyz'), structures)
    result = subprocess.run(
        [calorine_getenv('NEP_COMMAND')], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    energies = np.loadtxt(tmp_path / 'energy_train.out')[:, 0]
    forces = np.loadtxt(tmp_path / 'force_train.out')[:, :3]
    # xx, yy, zz, xy, yz, zx per atom
    virials = np.loadtxt(tmp_path / 'virial_train.out')[:, :6]
    offset = 0
    for structure, energy, virial in zip(structures, energies, virials):
        n_atoms = len(structure)
        structure.calc = CPUNEP(nep_file)
        # nep evaluates in single precision. The largest residuals with GPUMD 2c93346f are
        # 2.1e-7 eV/atom, 1.7e-5 eV/Å and 2.7e-6 eV/atom.
        assert structure.get_potential_energy() / n_atoms == pytest.approx(energy, abs=1e-6)
        assert np.allclose(structure.get_forces(), forces[offset:offset + n_atoms],
                           atol=1e-4, rtol=0)
        virial_cpu = -structure.get_stress(voigt=False) * structure.get_volume() / n_atoms
        assert np.allclose(virial_cpu.flatten()[[0, 4, 8, 1, 5, 2]], virial, atol=1e-5, rtol=0)
        offset += n_atoms
