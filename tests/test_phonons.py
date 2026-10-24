import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from calorine.calculators import CPUNEP
from calorine.tools import get_force_constants
from calorine.tools.phonons import ase_to_phonopy, phonopy_to_ase


@pytest.fixture
def material(request):
    if request.param == 'aluminum':
        structure = bulk('Al', a=4.05, crystalstructure='fcc')
        repeat = [2, 2, 2]
        calculator = EMT()
        bandpath = [[(0, 0, 0), (0.5, 0.5, 0), (0.5, 0.5, 0.5), (0.1, 0.2, 0)]]
        expected = (
            [0.000000, 0.246914, 0.460747, 0.645520],
            [
                [0, 0, 0],
                [5.28734914e00, 5.28734914e00, 7.99139029e00],
                [3.30089658e00, 3.30089658e00, 7.91878187e00],
                [2.14406375e00, 2.35341854e00, 4.19884865e00],
            ],
        )
    elif request.param == 'lead_telluride':
        structure = bulk('PbTe', a=5.2, crystalstructure='rocksalt')
        repeat = [2, 2, 2]
        calculator = CPUNEP('tests/nep_models/nep4_v3.9.5_PbTe.txt')
        bandpath = [[(0, 0, 0), (0.5, 0.5, 0), (0.5, 0.5, 0.5), (0.1, 0.2, 0)]]
        expected = (
            [0.000000, 0.192308, 0.358851, 0.502761],
            [
                [
                    -4.81250535e-04,
                    -4.81250535e-04,
                    -4.81250535e-04,
                    1.97445354e00,
                    1.97445354e00,
                    1.97445354e00,
                ],
                [
                    1.34935635e00,
                    1.34935635e00,
                    1.90884258e00,
                    2.29417374e00,
                    2.29417374e00,
                    3.01795088e00,
                ],
                [
                    1.04926514e00,
                    1.47273098e00,
                    1.47273098e00,
                    1.61951625e00,
                    1.61951625e00,
                    2.88912418e00,
                ],
                [
                    6.01067966e-01,
                    6.20777958e-01,
                    1.03767168e00,
                    1.94555365e00,
                    1.97970263e00,
                    2.17655847e00,
                ],
            ],
        )
    return structure, calculator, repeat, bandpath, expected


@pytest.mark.parametrize(
    'material',
    [
        ('aluminum'),
        ('lead_telluride'),
    ],
    indirect=['material'],
)
def test_get_force_constants_via_dispersion(material):
    structure, calculator, repeat, bandpath, (qpt_lin, frequencies) = material
    phonon = get_force_constants(structure, calculator, repeat)
    phonon.run_band_structure(bandpath)
    band = phonon.band_structure
    assert np.allclose(band.distances, qpt_lin, atol=1e-6)
    assert np.allclose(band.frequencies[0], frequencies, atol=1e-4)


def test_get_force_constants_with_phonopy_kwargs():
    structure = bulk('Al', a=4.05, crystalstructure='fcc')
    repeat = [2, 2, 2]
    calculator = EMT()
    phonon = get_force_constants(
        structure, calculator, repeat, kwargs_phonopy=dict(symprec=1e-3))
    assert phonon.symmetry.tolerance == 1e-3
    assert phonon.force_constants.shape == (8, 8, 3, 3)


@pytest.mark.parametrize(
    'material',
    [
        ('aluminum'),
        ('lead_telluride'),
    ],
    indirect=['material'],
)
def test_get_force_constants_with_custom_masses(material):
    """
    Ensure that we do not get the same results when changing the masses
    Q-points shouldn't change, but the frequencies should shift by 1/sqrt(2)
    when mass is doubled.
    """
    structure, calculator, repeat, bandpath, (qpt_lin, frequencies) = material
    # Modify mass
    mass = structure.get_masses()
    structure.set_masses(mass*2)

    phonon = get_force_constants(structure, calculator, repeat)
    phonon.run_band_structure(bandpath)
    band = phonon.band_structure
    assert np.allclose(band.distances, qpt_lin, atol=1e-6)
    # Masses are doubled so frequencies are multipled by 1/sqrt(2)
    assert np.allclose(band.frequencies[0], frequencies * 1 / np.sqrt(2) , atol=1e-4)


def test_phonopy_to_ase_tools():

    ase_atoms = bulk('Al', 'fcc').repeat((3, 2, 1))
    phonopy_atoms = ase_to_phonopy(ase_atoms)
    ase_atoms2 = phonopy_to_ase(phonopy_atoms)

    assert np.allclose(ase_atoms.positions, phonopy_atoms.positions)
    assert np.allclose(ase_atoms.cell, phonopy_atoms.cell)
    assert np.allclose(ase_atoms.numbers, phonopy_atoms.numbers)
    assert np.allclose(ase_atoms.positions, ase_atoms2.positions)
    assert np.allclose(ase_atoms.cell, ase_atoms2.cell)
    assert np.allclose(ase_atoms.numbers, ase_atoms2.numbers)
