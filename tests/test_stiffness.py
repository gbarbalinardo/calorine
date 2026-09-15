import numpy as np
import os
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from calorine.calculators import CPUNEP
from calorine.tools import get_elastic_stiffness_tensor


@pytest.fixture
def fcc_aluminum():
    structure = bulk('Al', 'fcc', a=4.05, cubic=True)
    structure.calc = EMT()
    return structure


@pytest.fixture
def diamond_aluminum():
    structure = bulk('Al', 'diamond', a=7.2, cubic=True)
    structure.calc = EMT()
    return structure


@pytest.fixture
def rocksalt():
    structure = bulk('PbTe', 'rocksalt', a=4.18, cubic=True)
    model_path = os.path.join('tests', 'nep_models', 'nep4_v3.9.5_PbTe.txt')
    structure.calc = CPUNEP(model_path)
    return structure


@pytest.fixture
def zincblende():
    structure = bulk('PbTe', 'zincblende', a=9.9, cubic=True)
    model_path = os.path.join('tests', 'nep_models', 'nep4_v3.9.5_PbTe.txt')
    structure.calc = CPUNEP(model_path)
    return structure


def get_reference_data(structure_name, clamped, epsilon):
    if structure_name == 'fcc_aluminum' and clamped is False and epsilon == 0.01:
        return np.array([[47.638, 30.753, 30.753, -0.000, 0.000, 0.000],
                         [30.753, 47.638, 30.753, -0.000, -0.000, -0.000],
                         [30.753, 30.753, 47.638, 0.000, 0.000, -0.000],
                         [-0.000, -0.000, 0.000, 31.773, -0.000, 0.000],
                         [0.000, -0.000, 0.000, -0.000, 31.773, -0.000],
                         [0.000, -0.000, -0.000, 0.000, -0.000, 31.773]])

    elif structure_name == 'diamond_aluminum' and clamped is False and epsilon == 0.01:
        return np.array([[-687.249, 3.323, 3.323, -0.000, 0.000, -0.000],
                         [3.323, -687.249, 3.323, 0.000, -0.000, 0.000],
                         [3.323, 3.323, -687.249, 0.000, -0.000, 0.000],
                         [-0.000, 0.000, 0.000, -1318.260, 0.000, -0.000],
                         [0.000, -0.000, -0.000, 0.000, -1318.260, 0.000],
                         [0.000, 0.000, 0.000, -0.000, 0.000, -1318.260]])

    elif structure_name == 'diamond_aluminum' and clamped is True and epsilon == 0.01:
        return np.array([[5.811, 3.323, 3.323, 0.000, -0.000, -0.000],
                         [3.323, 5.811, 3.323, 0.000, -0.000, -0.000],
                         [3.323, 3.323, 5.811, -0.000, -0.000, 0.000],
                         [0.000, 0.000, -0.000, -3.016, 0.000, -0.000],
                         [-0.000, -0.000, -0.000, 0.000, -3.016, 0.000],
                         [-0.000, -0.000, 0.000, -0.000, 0.000, -3.016]])

    elif structure_name == 'rocksalt' and clamped is False and epsilon == 0.01:
        return np.array([[37.794, 28.191, 28.191, 0.000, 0.000, -0.000],
                         [28.191, 37.794, 28.191, -0.000, -0.000, -0.000],
                         [28.191, 28.191, 37.794, -0.000, 0.000, -0.000],
                         [0.000, -0.000, -0.000, 21.663, -0.000, 0.000],
                         [0.000, -0.000, 0.000, -0.000, 21.663, 0.000],
                         [-0.000, -0.000, 0.000, 0.000, 0.000, 21.663]])

    elif structure_name == 'rocksalt' and clamped is False and epsilon == 0.02:
        return np.array([[42.556, 21.674, 21.674, 0.000, -0.000, -0.000],
                         [21.674, 42.556, 21.674, -0.000, 0.000, -0.000],
                         [21.674, 21.674, 42.556, 0.000, 0.000, 0.000],
                         [0.000, -0.000, 0.000, 21.754, -0.000, 0.000],
                         [-0.000, 0.000, 0.000, -0.000, 21.754, 0.000],
                         [-0.000, -0.000, 0.000, 0.000, 0.000, 21.754]])

    elif structure_name == 'zincblende' and clamped is False and epsilon == 0.01:
        return np.array([[22.719, 17.470, 17.470, -0.000, 0.000, -0.000],
                         [17.470, 22.719, 17.470, -0.000, 0.000, -0.000],
                         [17.470, 17.470, 22.719, -0.000, 0.000, -0.000],
                         [-0.000, -0.000, -0.000, 2.548, -0.000, -0.000],
                         [0.000, -0.000, -0.000, -0.000, 2.548, -0.000],
                         [-0.000, -0.000, 0.000, -0.000, -0.000, 2.548]])

    elif structure_name == 'zincblende' and clamped is False and epsilon == 0.02:
        return np.array([[22.778, 17.379, 17.379, 0.000, -0.000, 0.000],
                         [17.379, 22.778, 17.379, -0.000, 0.000, 0.000],
                         [17.379, 17.379, 22.778, -0.000, -0.000, 0.000],
                         [-0.000, -0.000, -0.000, 2.262, 0.000, 0.000],
                         [0.000, 0.000, -0.000, 0.000, 2.262, 0.000],
                         [0.000, 0.000, 0.000, 0.000, 0.000, 2.262]])

    elif structure_name == 'zincblende' and clamped is True and epsilon == 0.01:
        return np.array([[22.693, 17.470, 17.470, 0.000, -0.000, 0.000],
                         [17.470, 22.693, 17.470, -0.000, 0.000, -0.000],
                         [17.470, 17.470, 22.693, 0.000, -0.000, 0.000],
                         [0.000, -0.000, 0.000, 4.072, 0.000, 0.000],
                         [-0.000, 0.000, -0.000, 0.000, 4.072, -0.000],
                         [0.000, 0.000, 0.000, 0.000, 0.000, 4.072]])

    elif structure_name == 'zincblende' and clamped is True and epsilon == 0.02:
        return np.array([[22.612, 17.379, 17.379, 0.000, 0.000, -0.000],
                         [17.379, 22.612, 17.379, -0.000, -0.000, -0.000],
                         [17.379, 17.379, 22.612, 0.000, -0.000, -0.000],
                         [-0.000, -0.000, 0.000, 4.067, 0.000, -0.000],
                         [0.000, -0.000, -0.000, 0.000, 4.067, -0.000],
                         [-0.000, -0.000, 0.000, -0.000, -0.000, 4.067]])


@pytest.mark.parametrize('structure_name,clamped,epsilon',
                         [
                             ('fcc_aluminum', False, 0.01),
                             ('diamond_aluminum', False, 0.01),
                             ('diamond_aluminum', True, 0.01),
                             ('rocksalt', False, 0.01),
                             ('rocksalt', False, 0.02),
                             ('zincblende', False, 0.01),
                             ('zincblende', False, 0.02),
                             ('zincblende', True, 0.01),
                             ('zincblende', True, 0.02),
                         ])
def test_get_elastic_stiffness_tensor(structure_name, clamped, epsilon, request):
    structure = request.getfixturevalue(structure_name)
    C_ref = get_reference_data(structure_name, clamped, epsilon)

    # Compute the elastic stiffness tensor
    C = get_elastic_stiffness_tensor(structure, clamped=clamped, epsilon=epsilon)

    # Compare to reference values
    assert np.isclose(C, C_ref, atol=0.1).all()

    # Check that the shape of the tensor is correct
    assert C.shape
