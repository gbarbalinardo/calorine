import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from calorine.nep.model import read_model
from calorine.nep.nep import (
    get_descriptors,
    get_dipole,
    get_dipole_gradient,
    get_polarizability,
    get_polarizability_gradient,
    get_latent_space,
    get_potential_forces_and_virials,
)

from warning_utils import get_warning_messages


@pytest.fixture
def PbTe():
    return Atoms(
        'TePb',
        positions=[(0, 0, 0), (0, 0.0, 1.1)],
        cell=([100, 0, 0], [0, 100, 0], [0, 0, 100]),
    )


@pytest.fixture
def PbTe_no_cell():
    return Atoms(
        'TePb',
        positions=[(0, 0, 0), (0, 0.0, 1.1)]
    )


@pytest.fixture
def C():
    return Atoms('C', positions=[(0, 0, 0)])


@pytest.fixture
def CC():
    return Atoms('CC', positions=[(0, 0, 0), (0, 0.0, 1.1)])


@pytest.fixture
def CO():
    return Atoms('CO', positions=[(0, 0, 0), (0, 0.0, 1.1)])


@pytest.fixture
def CON():
    return Atoms('CON', positions=[(0, 0, 0), (0, 0.0, 1.1), (0, 0.0, 2.2)])


@pytest.fixture
def H2O():
    return read('tests/example_files/polarizability/H2O.xyz')


@pytest.fixture
def nep4_dipole():
    return 'tests/nep_models/nep4_dipole_water.txt'


@pytest.fixture
def nep4_pol():
    return 'tests/nep_models/nep4_polarizability_water.txt'


@pytest.fixture
def nep4_PbTe():
    return 'tests/nep_models/nep4_v3.9.5_PbTe.txt'


def get_expected(path):
    """Load forces or virials from file"""
    return np.loadtxt(path)


def _load_nep_from_file(file: str) -> str:
    """Load a NEP model from file into a stringified version

    Parameters
    ----------
    file
        Path to nep.txt.

    Returns
    -------
    str
        Stringified NEP model.
    """
    with open(file, 'r') as f:
        model = f.read()
    return model


# --- get_descriptors ---
def test_get_descriptors_no_cell(PbTe_no_cell, nep4_PbTe):
    """Should get descriptors for atoms without a specified cell, and raise a warning."""
    with pytest.warns(UserWarning) as record:
        descriptors = get_descriptors(PbTe_no_cell, model_filename=nep4_PbTe)
    assert get_warning_messages(record) == [
        'Using default unit cell (cubic with side 100 Å).'
    ]
    assert descriptors.shape == (2, 30)


def test_get_descriptors(PbTe):
    """Case: NEP4 model supplied. Compares results to output from `nep_cpu`"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    descriptors_PbTe = get_descriptors(PbTe, model_filename=nep4)
    expected_PbTe = np.loadtxt(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_descriptor.out'
    )
    assert np.allclose(descriptors_PbTe, expected_PbTe, atol=1e-12, rtol=0)


def test_get_descriptors_debug(PbTe, nep4_PbTe, capsys):
    """Check that the output from GPUMD is printed to stdout when in debug mode"""
    get_descriptors(PbTe, model_filename=nep4_PbTe, debug=True)
    captured = capsys.readouterr()
    assert 'Use the NEP4 potential with 2 atom types' in captured.out
    assert captured.err == ''


@pytest.mark.parametrize('version_token', ['nep3', 'nep5'])
def test_get_descriptors_rejects_unsupported_version(tmp_path, PbTe, version_token):
    """get_descriptors reaches _setup_nepy without first going through
    _get_nep_contents, so it must pin the version guard there directly."""
    p = tmp_path / 'nep.txt'
    rows = [
        f'{version_token} 2 Te Pb',
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0',
    ]
    p.write_text('\n'.join(rows))
    with pytest.raises(ValueError, match='Unsupported NEP version'):
        get_descriptors(PbTe, model_filename=str(p))


def test_get_descriptors_invalid_model_file(tmp_path, PbTe):
    """A model file whose first line is not a NEP header is only ever reached
    through _setup_nepy, since _get_nep_header reads the file before anything
    else runs."""
    p = tmp_path / 'nep.txt'
    p.write_text('not a nep header\n')
    with pytest.raises(ValueError, match='Invalid model file'):
        get_descriptors(PbTe, model_filename=str(p))


# --- get_potential_forces_and_virials ---
def test_get_potential_forces_and_virials(PbTe):
    """Case: NEP4 model supplied. Compares results to output from `nep_cpu`"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    energies, forces, virials = get_potential_forces_and_virials(
        PbTe, model_filename=nep4
    )

    expected_forces = get_expected(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_force.out'
    )
    expected_virials = get_expected(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_virial.out'
    )

    assert energies.shape == (2,)
    assert forces.shape == (2, 3)
    assert virials.shape == (2, 9)
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(virials, expected_virials, atol=1e-12, rtol=0)


def test_get_potential_forces_and_virials_debug(PbTe):
    """Compares result with debug flag enabled."""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    energies, forces, virials = get_potential_forces_and_virials(
        PbTe, model_filename=nep4, debug=True
    )

    expected_forces = get_expected(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_force.out'
    )
    expected_virials = get_expected(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_virial.out'
    )

    assert energies.shape == (2,)
    assert forces.shape == (2, 3)
    assert virials.shape == (2, 9)
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(virials, expected_virials, atol=1e-12, rtol=0)


@pytest.mark.parametrize('value', [np.nan, np.inf])
@pytest.mark.parametrize('quantity', ['positions', 'cell'])
def test_get_potential_forces_and_virials_non_finite_structure(PbTe, quantity, value):
    """A position or a cell vector that is not finite is refused."""
    if quantity == 'positions':
        PbTe.positions[0, 0] = value
    else:
        cell = PbTe.cell.array.copy()
        cell[0, 0] = value
        PbTe.set_cell(cell)
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    message = {
        'positions': 'The positions must be finite',
        'cell': 'The cell must have a finite, positive volume',
    }[quantity]
    with pytest.raises(ValueError, match=message):
        get_potential_forces_and_virials(PbTe, model_filename=nep4)


def test_get_potential_forces_and_virials_no_potential(PbTe):
    """Tries to get potentials, forces and virials without specifying potential"""
    with pytest.raises(ValueError) as e:
        get_potential_forces_and_virials(PbTe)
    assert 'Model is undefined' in str(e)


def test_get_potential_forces_and_virials_invalid_potential(PbTe):
    """Tries to get potential with a dipole potential"""
    with pytest.raises(ValueError) as e:
        get_potential_forces_and_virials(
            PbTe, model_filename='tests/nep_models/nep4_dipole_Christian.txt'
        )
    assert (
        'A NEP model trained for predicting energies and forces must be used.' in str(e)
    )


def test_get_potential_forces_and_virials_malformed_potential(tmp_path, PbTe):
    """Tries to get potential energy with a malformed potential"""
    p = tmp_path / 'nep.txt'
    p.write_text((
        'npe3_lmao\n'
        'cutoff 8 4\n'
        'n_max 4 4\n'
        'l_max 4 2\n'
        'ANN 30 0\n'
        ' 1.0'
    ))
    with pytest.raises(ValueError) as e:
        get_potential_forces_and_virials(PbTe, model_filename=str(p))
    assert 'Unknown field: npe3_lmao' in str(
        e
    )


# --- get_dipole ---
def test_get_dipole_NEP4(nep4_dipole):
    """Case: NEP4 model supplied. Compares results to output from DFT."""
    structure = read('tests/example_files/dipole/test.xyz')
    dft_dipole = structure.get_dipole_moment()
    dipole = get_dipole(structure, model_filename=nep4_dipole)
    delta = dipole - dft_dipole
    assert dipole.shape == (3,)
    assert np.allclose(
        [0.06062515,  0.01333972, -0.00899515], delta, atol=1e-12, rtol=1e-5
    )


def test_get_dipole_no_potential(PbTe):
    """Tries to get dipole without specifying potential"""
    with pytest.raises(ValueError) as e:
        get_dipole(PbTe)
    assert 'Model is undefined' in str(e)


def test_get_dipole_invalid_potential(PbTe):
    """Tries to get dipole with a non-dipole potential"""
    with pytest.raises(ValueError) as e:
        get_dipole(PbTe, model_filename='tests/nep_models/nep4_PbTe.txt')
    assert 'A NEP model trained for predicting dipoles must be used.' in str(e)


# --- get_dipole_gradient ---
@pytest.mark.gpumd
def test_get_dipole_gradient(nep4_dipole):
    """Dipole gradients are computed using finite differences"""
    structure = read('tests/example_files/dipole/test.xyz')
    N = len(structure)
    # Test python implementation
    gradient_forward_python = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='python',
        method='forward difference',
        charge=1.0,
    )

    gradient_central_python = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='python',
        method='central difference',
        charge=1.0,
    )

    assert gradient_forward_python.shape == (N, 3, 3)
    assert gradient_central_python.shape == (N, 3, 3)
    assert not np.allclose(
        gradient_central_python, gradient_forward_python, atol=1e-12, rtol=1e-6
    )
    assert not np.allclose(gradient_forward_python, 0, atol=1e-12, rtol=1e-6)

    # Test nep implementation
    gradient_forward_nep = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,  # Results seems to become unstable below 1e-2; rounding errors?
        backend='nep',
        method='forward difference',
        charge=1.0,
    )

    gradient_central_nep = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='nep',
        method='central difference',
        charge=1.0,
    )

    assert gradient_forward_nep.shape == (N, 3, 3)
    assert gradient_central_nep.shape == (N, 3, 3)
    # nep evaluates in single precision, and the finite difference divides its rounding error
    # by the displacement. The deviation is at most 8e-3 for gradients of up to 2.2.
    assert np.allclose(
        gradient_forward_nep, gradient_forward_python, atol=2e-2, rtol=1e-6
    )
    assert np.allclose(
        gradient_central_nep, gradient_central_python, atol=2e-2, rtol=1e-6
    )

    # Test CPU implementation
    gradient_forward_cpp = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='c++',
        method='forward difference',
        charge=1.0,
    )

    gradient_central_cpp = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='c++',
        method='central difference',
        charge=1.0,
    )

    assert gradient_forward_cpp.shape == (N, 3, 3)
    assert gradient_central_cpp.shape == (N, 3, 3)
    assert np.allclose(
        gradient_forward_cpp, gradient_forward_python, atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        gradient_central_cpp, gradient_central_python, atol=1e-12, rtol=1e-6
    )


def test_get_dipole_gradient_second_order(nep4_dipole):
    """Compare second order central difference to first order"""
    structure = read('tests/example_files/dipole/test.xyz')
    N = len(structure)

    gradient_first_python = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='python',
        method='central difference',
        charge=1.0,
    )
    gradient_second_python = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='python',
        method='second order central difference',
        charge=1.0,
    )
    assert gradient_first_python.shape == (N, 3, 3)
    assert gradient_second_python.shape == (N, 3, 3)
    # Second order should give somewhat the same results as first order
    # I.e. on the same order.
    assert np.allclose(
        gradient_first_python, gradient_second_python, atol=1e-1, rtol=1e-1
    )

    gradient_first_cpp = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='c++',
        method='central difference',
        charge=1.0,
    )

    gradient_second_cpp = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=1e-2,
        backend='c++',
        method='second order central difference',
        charge=1.0,
    )

    assert gradient_first_cpp.shape == (N, 3, 3)
    assert gradient_second_cpp.shape == (N, 3, 3)
    # Second order should give somewhat the same results as first order
    # I.e. on the same order.
    assert np.allclose(gradient_first_cpp, gradient_second_cpp, atol=1e-1, rtol=1e-1)

    # Should be numerically exact with Python
    assert np.allclose(
        gradient_second_cpp, gradient_second_python, atol=1e-12, rtol=1e-6
    )


@pytest.mark.gpumd
def test_get_dipole_gradient_numeric(nep4_dipole):
    """Compare gradient to manually computed, for a two atom system"""
    structure = read('tests/example_files/dipole/test.xyz')[:2]

    # Calculate expected dipole gradient
    # Correct dipoles by the permanent dipole
    # charge = 2.0
    # copy = structure.copy()
    # dipole = (
    #     get_dipole(copy, model_filename=nep4_dipole) + charge * copy.get_center_of_mass()
    # )

    # displacement = 0.01
    # positions = copy.get_positions()
    # positions[0, 0] += displacement  # move in x direction
    # copy.set_positions(positions)
    # dipole_forward = (
    #     get_dipole(copy, model_filename=nep4_dipole) + charge * copy.get_center_of_mass()
    # )

    # expected = (dipole_forward - dipole) / displacement
    # print(expected)
    expected = [1.31183167, -0.04502248, -0.03081582]
    gradient_python = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=0.01,
        backend='python',
        method='forward difference',
        charge=2.0,
    )
    gradient = gradient_python[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)

    gradient_nep = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=0.01,
        backend='nep',
        method='forward difference',
        charge=2.0,
    )
    gradient = gradient_nep[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-6, rtol=1e-3)

    gradient_cpp = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=0.01,
        backend='c++',
        method='forward difference',
        charge=2.0,
    )
    gradient = gradient_cpp[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)


@pytest.mark.gpumd
def test_get_dipole_gradient_numeric_without_correction(nep4_dipole):
    """Compare gradient to manually computed, for a two atom system"""
    structure = read('tests/example_files/dipole/test.xyz')[:2]

    # Calculate expected dipole gradient
    # copy = structure.copy()
    # dipole = get_dipole(copy, model_filename=nep4_dipole)
    # displacement = 0.01
    # positions = copy.get_positions()
    # positions[0, 0] += displacement  # move in x direction
    # copy.set_positions(positions)
    # dipole_forward = get_dipole(copy, model_filename=nep4_dipole)
    # expected = (dipole_forward - dipole) / displacement
    # print(expected)
    expected = [-0.5696289, -0.04502248, -0.03081582]
    gradient_python = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=0.01,
        backend='python',
        method='forward difference',
        charge=0.0,
    )
    gradient = gradient_python[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)

    gradient_nep = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=0.01,
        backend='nep',
        method='forward difference',
        charge=0.0,
    )
    gradient = gradient_nep[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-6, rtol=1e-3)

    gradient_cpp = get_dipole_gradient(
        structure,
        model_filename=nep4_dipole,
        displacement=0.01,
        backend='c++',
        method='forward difference',
        charge=0.0,
    )
    gradient = gradient_cpp[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)


@pytest.mark.gpumd
def test_get_dipole_gradient_nep_too_small_displacement(nep4_dipole):
    """
    NEP implementation seems susceptible to small displacements,
    probably because of rounding errors.
    """
    structure = read('tests/example_files/dipole/test.xyz')
    N = len(structure)

    with pytest.warns(UserWarning) as record:
        gradient_nep = get_dipole_gradient(
            structure,
            model_filename=nep4_dipole,
            displacement=1e-6,
            backend='nep',
            method='forward difference',
        )
    assert (
        get_warning_messages(record)[0]
        == 'Dipole gradients with nep are unstable for displacements < 0.01 Å.'
    )
    assert gradient_nep.shape == (N, 3, 3)


def test_get_dipole_gradient_invalid_potential(PbTe):
    """Tries to get dipole gradient with a non-dipole potential"""
    with pytest.raises(ValueError) as e:
        get_dipole_gradient(
            PbTe,
            model_filename='tests/nep_models/nep4_PbTe.txt',
            displacement=0.01,
            method='lmao',
            backend='c#',
        )
    assert 'A NEP model trained for predicting dipoles must be used.' in str(e)


def test_get_dipole_gradient_no_potential(PbTe):
    """Tries to get dipole gradient without a potential"""
    with pytest.raises(ValueError) as e:
        get_dipole_gradient(
            PbTe,
            model_filename=None,
            displacement=0.01,
            method='lmao',
            backend='c#',
        )
    assert 'Model is undefined' in str(e)


def test_get_dipole_gradient_invalid_backend(PbTe):
    """Tries to get dipole gradient whilst specifying an invalid backend"""
    with pytest.raises(ValueError) as e:
        get_dipole_gradient(
            PbTe,
            model_filename='tests/nep_models/nep4_dipole_Christian.txt',
            displacement=0.01,
            method='lmao',
            backend='c#',
        )
    assert 'Invalid backend c#' in str(e)


@pytest.mark.parametrize('backend', ['nep', 'python', 'c++'])
def test_get_dipole_gradient_invalid_method(PbTe, backend):
    """Tries to get dipole gradient whilst specifying an invalid method"""
    print(backend)
    with pytest.raises(ValueError) as e:
        get_dipole_gradient(
            PbTe,
            model_filename='tests/nep_models/nep4_dipole_Christian.txt',
            displacement=0.01,
            method='lmao',
            backend=backend,
        )
    assert 'Invalid method lmao for calculating gradient' in str(e)


@pytest.mark.parametrize('displacement', [0, -0.01, np.nan])
@pytest.mark.parametrize('backend', ['nep', 'python', 'c++'])
def test_get_dipole_gradient_invalid_displacement(backend, displacement, PbTe):
    """Tries to get dipole gradient with an invalid displacement"""
    with pytest.raises(ValueError) as e:
        get_dipole_gradient(
            PbTe,
            model_filename='tests/nep_models/nep4_dipole_Christian.txt',
            displacement=displacement,
            backend=backend,
        )
    assert 'Displacement must be > 0 Å' in str(e)


# --- get_polarizability ---
def test_get_polarizability(nep4_pol, H2O):
    """Case: NEP4 model supplied. Ensures output has proper shape."""
    pol = get_polarizability(H2O, model_filename=nep4_pol)
    assert pol.shape == (3, 3)
    assert not np.any(np.isnan(pol))


def test_get_polarizability_no_potential(PbTe):
    """Tries to get polarizability without specifying potential"""
    with pytest.raises(ValueError) as e:
        get_polarizability(PbTe)
    assert 'Model is undefined' in str(e)


def test_get_polarizability_invalid_potential(PbTe):
    """Tries to get polarizability with a non-dipole potential"""
    with pytest.raises(ValueError) as e:
        get_polarizability(PbTe, model_filename='tests/nep_models/nep4_PbTe.txt')
    assert 'A NEP model trained for predicting polarizability must be used.' in str(e)


# --- get_polarizability_gradient ---
@pytest.mark.parametrize(
        'component,tensor_size', [
            ('x', 1),
            ('y', 1),
            ('z', 1),
            (['x', 'y'], 2),
            (['x', 'y', 'z'], 3),
            ('full', 3)
        ])
@pytest.mark.parametrize('model_fixture,structure_fixture', [
    ('nep4_pol', 'H2O')
])
def test_get_polarizability_gradient(request,
                                     model_fixture,
                                     structure_fixture,
                                     component,
                                     tensor_size):
    """
    Polarizability gradients are computed using finite differences.
    For computational efficiency we allow for only computing certain
    components, which we test here.
    """
    # Ugly hacky workaround, but it's the only way
    # to use fixtures in mark.parametrize:
    # https://engineeringfordatascience.com/posts/pytest_fixtures_with_parameterize/
    model = request.getfixturevalue(model_fixture)
    structure = request.getfixturevalue(structure_fixture)

    N = len(structure)
    # Test python implementation
    gradient = get_polarizability_gradient(
        structure,
        model_filename=model,
        displacement=1e-2,
        component=component
    )

    assert gradient.shape == (N, tensor_size, 3, 3)
    assert not np.allclose(gradient, 0, atol=1e-12, rtol=1e-6)
    # Check symmetry
    for atom_grad in gradient:
        assert atom_grad.shape == (tensor_size, 3, 3)
        for cartesian in atom_grad:
            assert cartesian.shape == (3, 3)
            assert np.allclose(cartesian, cartesian.T, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize('component,message',
                         [('ax', 'Invalid component ax'),
                          ('hej', 'Invalid component hej'),
                          ('u wot', 'Invalid component u wot'),
                          (['lmao', 'invalid'], 'Invalid component lmao'),
                          (['full'], 'Write ``component="full"`` to get all components')]
                         )
def test_get_polarizability_gradient_invalid_components(nep4_pol, H2O, component, message):
    with pytest.raises(ValueError) as e:
        get_polarizability_gradient(
            H2O,
            model_filename=nep4_pol,
            displacement=1e-2,
            component=component
        )
    assert message in str(e)


def _get_shifted_polarizability(model, structure, d, atom=0, cartesian=0):
    """
    Utility function for computing shifted polarizabilities.
    By default shift the first atom in the x direction by d.
    """
    copy = structure.copy()
    positions = copy.get_positions()
    positions[atom, cartesian] += d  # move in x direction
    copy.set_positions(positions)
    shifted_pol = (
        get_polarizability(copy, model_filename=model)
    )
    return shifted_pol


@pytest.mark.parametrize(
        'component,index', [
            ('x', [0]),
            ('y', [1]),
            ('z', [2]),
            (['x', 'y'], [0, 1]),
            (['x', 'y', 'z'], [0, 1, 2]),
            (['x', 'x', 'x'], [0, 0, 0]),
            ('full', [0, 1, 2])
        ])
def test_get_polarizability_gradient_numeric(nep4_pol, component, index):
    """Compare gradient to manually computed, for a two atom system"""
    structure = Atoms('OH', [[0, 0, 0], [0, 0, 1.5]], cell=[100, 100, 100])
    # Calculate expected polarizability gradient
    displacement = 0.01
    expected_full = []
    for i in range(len(structure)):
        for j in range(3):
            pol_forward = _get_shifted_polarizability(
                    nep4_pol,
                    structure,
                    displacement,
                    atom=i,
                    cartesian=j
            )
            pol_backward = _get_shifted_polarizability(
                    nep4_pol,
                    structure,
                    -displacement,
                    atom=i,
                    cartesian=j
            )
            expected_atom_i_cart_j = (pol_forward - pol_backward) / (2*displacement)
            expected_full.append(expected_atom_i_cart_j)
    expected_full = np.array(expected_full).reshape(2, 3, 3, 3)
    expected = expected_full[:, index, :]
    gradient = get_polarizability_gradient(
        structure,
        model_filename=nep4_pol,
        displacement=displacement,
        component=component
    )
    # Really small values are possible off relatively (so a bit high rtol),
    # but the absolute errors should be really small.
    # C++ uses second order central differences whilst this Python script
    # only uses first order, leading to a slight systematic discrepancy.
    assert np.allclose(expected, gradient, atol=1e-12, rtol=5e-3)


def test_get_polarizability_gradient_numeric_hardcoded(nep4_pol):
    """Compare gradient to manually computed, for a two atom system"""
    structure = Atoms('OH', [[0, 0, 0], [0, 0, 1.5]], cell=[100, 100, 100])

    # Coompute numerical value
    # pol = (
    #     get_polarizability(structure, model_filename=nep4_pol)
    # )

    # displacement = 0.01
    # pol_forward = _get_shifted_polarizability(displacement)
    # pol_backward = _get_shifted_polarizability(-displacement)
    # expected_full = (pol_forward - pol_backward) / (2*displacement)

    expected = [
        [-3.33066907e-14,  0.0000000000e0, 5.75558865e-1],
        [0.0000000000e0, -2.22044605e-14, 0.000000000e0],
        [5.75558865e-01,  0.0000000000e0, 0.000000000e0]
    ]
    gradient_cpp = get_polarizability_gradient(
        structure,
        model_filename=nep4_pol,
        displacement=0.01,
        component='full'
    )
    gradient = gradient_cpp[0, 0, :, :]
    # Really small values are possible off relatively (so a bit high rtol),
    # but the absolute errors should be really small.
    # C++ uses second order central differences whilst this Python script
    # only uses first order, leading to a slight systematic discrepancy.
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-4)


def test_get_polarizability_gradient_invalid_potential(PbTe):
    """Tries to get polarizability gradient with a non-dipole potential"""
    with pytest.raises(ValueError) as e:
        get_polarizability_gradient(
            PbTe,
            model_filename='tests/nep_models/nep4_PbTe.txt',
            displacement=0.01,
        )
    assert 'A NEP model trained for predicting polarizability must be used.' in str(e)


def test_get_polarizability_gradient_no_potential(PbTe):
    """Tries to get polarizability gradient without a potential"""
    with pytest.raises(ValueError) as e:
        get_polarizability_gradient(
            PbTe,
            model_filename=None,
            displacement=0.01
        )
    assert 'Model is undefined' in str(e)


@pytest.mark.parametrize('displacement', [0, -0.01, np.nan])
def test_get_polarizability_gradient_invalid_displacement(PbTe, nep4_pol, displacement):
    """Tries to get dipole gradient with an invalid displacement"""
    with pytest.raises(ValueError) as e:
        get_polarizability_gradient(
            PbTe,
            model_filename=nep4_pol,
            displacement=displacement,
        )
    assert 'Displacement must be > 0 Å' in str(e)


# --- get_latent_space ---
def test_get_latent_space(PbTe):
    """Case: NEP4 model supplied. Returns a latent space with expected shape."""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    latent = get_latent_space(PbTe, model_filename=nep4)
    reference_latent = latent_space_reference(PbTe, nep4)
    assert latent.shape == (2, 30)
    assert np.allclose(latent, reference_latent)


def test_get_latent_space_no_potential(PbTe):
    """Tries to get latent space without specifying potential"""
    with pytest.raises(ValueError) as e:
        get_latent_space(PbTe)
    assert 'Model is undefined' in str(e)


def latent_space_reference(structure: Atoms, model_filename: str) -> np.ndarray:
    """Reference function for computing the latent space representation of a structure.

    NEP4 has one network per species, so each atom's descriptor is run through the
    network of its own species rather than a single shared one.
    """
    potential = read_model(model_filename)
    d = get_descriptors(structure, model_filename=model_filename)
    symbols = structure.get_chemical_symbols()
    z1 = np.zeros((len(structure), potential.n_neuron))
    for i, s in enumerate(symbols):
        w0 = potential.ann_parameters[s]['w0']
        b0 = potential.ann_parameters[s]['b0']
        w1 = potential.ann_parameters[s]['w1']
        z0 = w0 @ d[i]
        a0 = np.tanh(z0 - b0[:, 0])
        z1[i] = a0 * w1[0]

    return z1


# --- error handling in nepy ---
def test_setup_nepy_invalid_model_filename(PbTe):
    """Should raise an error on dummy filename"""
    with pytest.raises(ValueError) as e:
        get_latent_space(PbTe, 'lol.txt')
    assert 'lol.txt does not exist' in str(e)


TEMPERATURE_FILES = [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
]


def _aucu_structure():
    structure = Atoms('Au2Cu2', scaled_positions=[(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5),
                                                  (0, 0.5, 0.5)], cell=[3.7] * 3, pbc=True)
    structure.rattle(0.05, seed=2)
    return structure


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_get_potential_forces_and_virials_of_temperature_model(nep_file):
    """The temperature argument takes precedence over info['temperature'], and the result
    agrees with CPUNEP."""
    from calorine.calculators import CPUNEP
    structure = _aucu_structure()
    structure.info['temperature'] = 600
    energies, forces, virials = get_potential_forces_and_virials(structure, nep_file)
    energies_argument, _, _ = get_potential_forces_and_virials(
        structure, nep_file, temperature=600)
    assert np.array_equal(energies, energies_argument)
    energies_other, _, _ = get_potential_forces_and_virials(
        structure, nep_file, temperature=100)
    assert not np.allclose(energies, energies_other)

    structure.calc = CPUNEP(nep_file)
    assert np.allclose(structure.get_potential_energies(), energies, atol=1e-12, rtol=0)
    assert np.allclose(structure.get_forces(), forces, atol=1e-12, rtol=0)


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_get_latent_space_of_temperature_model(nep_file):
    """The latent space of a temperature model depends on the temperature."""
    structure = _aucu_structure()
    latent_low = get_latent_space(structure, nep_file, temperature=100)
    latent_high = get_latent_space(structure, nep_file, temperature=1500)
    assert latent_low.shape == (len(structure), read_model(nep_file).n_neuron)
    assert not np.allclose(latent_low, latent_high)
    with pytest.raises(ValueError, match='needs a temperature'):
        get_latent_space(structure, nep_file)


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_get_descriptors_of_temperature_model(nep_file):
    """The descriptor of a temperature model leaves out the temperature input and needs no
    temperature."""
    structure = _aucu_structure()
    descriptors = get_descriptors(structure, nep_file)
    model = read_model(nep_file)
    assert descriptors.shape == (len(structure), len(model.q_scaler) - 1)
    assert np.all(np.isfinite(descriptors))


def test_temperature_refused_for_other_models(PbTe):
    with pytest.raises(ValueError, match='Only a temperature model takes a temperature'):
        get_potential_forces_and_virials(
            PbTe, 'tests/nep_models/nep4_PbTe.txt', temperature=300)
