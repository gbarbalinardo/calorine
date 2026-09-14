import contextlib
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.db import connect
from ase.io import read
from ase.stress import full_3x3_to_voigt_6_stress
from ase.calculators.calculator import PropertyNotImplementedError

import _nepy
from calorine.calculators import CPUNEP, GPUNEP
from calorine.nep import (
    get_dipole_gradient,
    get_polarizability_gradient,
    get_descriptors,
    read_model,
)

# Use same volume as in PbTe_2atom.in, C_2atom.in etc.
vacuum_cell = ([100, 0, 0], [0, 100, 0], [0, 0, 100])


@pytest.fixture
def PbTe():
    return Atoms('TePb', positions=[(0, 0, 0), (0, 0.0, 1.1)], cell=vacuum_cell)


@pytest.fixture
def C():
    return Atoms('C', positions=[(0, 0, 0)], cell=vacuum_cell)


@pytest.fixture
def CC():
    return Atoms('CC', positions=[(0, 0, 0), (0, 0.0, 1.1)], cell=vacuum_cell)


@pytest.fixture
def CO():
    return Atoms('CO', positions=[(0, 0, 0), (0, 0.0, 1.1)], cell=vacuum_cell)


@pytest.fixture
def CON():
    return Atoms(
        'CON', positions=[(0, 0, 0), (0, 0.0, 1.1), (0, 0.0, 2.2)], cell=vacuum_cell
    )


@pytest.fixture
def BTO():
    positions = [
        [0, 0, 0],
        [0.5, 0.5, 0.5],
        [0, 0.5, 0.5],
        [0.5, 0, 0.5],
        [0.5, 0.5, 0],
    ]
    return Atoms('BaTiO3', positions=positions, pbc=True, cell=3 * [3.9])


@pytest.fixture
def BaZrO3():
    return read('tests/example_files/polarizability/BaZrO3.xyz')


@pytest.fixture
def H2O():
    return read('tests/example_files/polarizability/H2O.xyz')


@pytest.fixture
def PbTeBulk():
    PbTeBulk = bulk('PbTe', crystalstructure='rocksalt', a=4)
    PbTeBulk[0].position += np.array([0.03, 0.02, 0])
    return PbTeBulk


@pytest.fixture
def NEP3File():
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    return nep3


@pytest.fixture
def NEP3CPUNEP(NEP3File):
    calc = CPUNEP(NEP3File)
    return calc


@pytest.fixture
def DipoleFile():
    return 'tests/nep_models/nep4_dipole_water.txt'


@pytest.fixture
def DipoleCPUNEP(DipoleFile):
    calc = CPUNEP(DipoleFile, debug=True)
    return calc


@pytest.fixture
def ChargeCPUNEP():
    calc = CPUNEP('tests/nep_models/qnep_BTO.txt', debug=True)
    return calc


@pytest.fixture
def PolarizabilityFileNEP3():
    return 'tests/nep_models/nep3_polarizability_BaZrO3.txt'


@pytest.fixture
def PolarizabilityFileNEP4():
    return 'tests/nep_models/nep4_polarizability_water_tnep.txt'


@pytest.fixture
def PolarizabilityNEP3CPUNEP(PolarizabilityFileNEP3):
    calc = CPUNEP(PolarizabilityFileNEP3, debug=True)
    return calc


@pytest.fixture
def PolarizabilityNEP4CPUNEP(PolarizabilityFileNEP4):
    calc = CPUNEP(PolarizabilityFileNEP4, debug=True)
    return calc


def get_expected_forces(path):
    return np.loadtxt(path)


def get_expected_stress(path, voigt=True):
    volume = vacuum_cell[0][0] * vacuum_cell[1][1] * vacuum_cell[2][2]
    stress = (np.sum(-np.loadtxt(path), axis=0) / volume).reshape((3, 3))
    if voigt:
        return full_3x3_to_voigt_6_stress(stress)
    return stress


# --- get_potential_forces_and_virials ---
def test_get_potential_forces_and_stress_NEP3(PbTe):
    """NEP3 model supplied. Compares results to output from `nep_cpu`"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)
    PbTe.calc = calc
    energy = PbTe.get_potential_energy()
    forces = PbTe.get_forces()
    stress = PbTe.get_stress()

    expected_forces = get_expected_forces(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_force.out'
    )
    expected_stress = get_expected_stress(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_virial.out'
    )

    assert energy.shape == ()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert np.allclose(forces[0, :], -forces[1, :], atol=1e-12, rtol=0)  # Newton III
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_potential_forces_and_stress_set_atoms_constructor(PbTe):
    """Set atoms directly when creating the calculator"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    CPUNEP(nep3, atoms=PbTe)
    energy = PbTe.get_potential_energy()
    forces = PbTe.get_forces()
    stress = PbTe.get_stress()

    expected_forces = get_expected_forces(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_force.out'
    )
    expected_stress = get_expected_stress(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_virial.out'
    )

    assert energy.shape == ()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert np.allclose(forces[0, :], -forces[1, :], atol=1e-12, rtol=0)  # Newton III
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_potential_forces_and_stress_set_atoms_calculate(PbTe):
    """Set atoms directly when calling calculate on the calculator"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)
    calc.calculate(atoms=PbTe)
    results = calc.results
    energy = results['energy']
    forces, stress = results['forces'], results['stress']

    expected_forces = get_expected_forces(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_force.out'
    )
    expected_stress = get_expected_stress(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_virial.out', voigt=True
    )

    assert energy.shape == ()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert np.allclose(forces[0, :], -forces[1, :], atol=1e-12, rtol=0)  # Newton III
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_potential_forces_and_stress_debug(tmpdir, PbTe):
    """Compares result with debug flag enabled."""
    nep3 = 'tests/nep_models/nep4_PbTe.txt'
    calc = CPUNEP(nep3, debug=True)
    p = tmpdir.join('nep_out.tmp')
    with open(p, 'w') as f:
        with contextlib.redirect_stdout(f):
            with contextlib.redirect_stderr(f):
                PbTe.calc = calc
                PbTe.get_potential_energy()
                PbTe.get_forces()
                PbTe.get_stress()

    with open(p, 'r') as f:
        lines = p.readlines()
        for line in lines:
            print(line)
        assert lines[0] == 'Use the NEP4 potential with 2 atom types.\n'
        all_lines = ' '.join(lines)
        assert 'type 1 (Pb with Z = 82) has cutoffs (8 A, 4 A).' in all_lines
        assert 'n_max_radial' in all_lines
        assert 'n_max_angular' in all_lines
        assert 'ANN = 30-30-1.' in all_lines
        assert 'total number of parameters = 2281.' in all_lines


def test_get_potential_energies(PbTe):
    """The per-atom energies must be available and sum to the total energy.

    The backend returns the energy per atom and the total is built from it, so the two
    cannot disagree. `energies` is listed among the implemented properties, so asking for
    it has to give an answer rather than raise.
    """
    calc = CPUNEP('tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt')
    PbTe.calc = calc
    energies = PbTe.get_potential_energies()
    assert energies.shape == (len(PbTe),)
    assert np.isclose(energies.sum(), PbTe.get_potential_energy(), atol=1e-12, rtol=0)


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep4_PbTe.txt',
    'tests/nep_models/nep5_PbTe.txt',
    'tests/nep_models/nep_cm1.txt',
])
def test_get_potential_energies_for_every_potential_model(nep_file):
    """Every model that predicts an energy has to report it per atom as well."""
    if 'cm1' in nep_file:
        positions = [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
        atoms = Atoms('BaTiO3', positions=positions, pbc=True, cell=3 * [3.9])
    else:
        atoms = bulk('PbTe', crystalstructure='rocksalt', a=6.0) * (2, 2, 2)
    atoms.calc = CPUNEP(nep_file)
    energies = atoms.get_potential_energies()
    assert energies.shape == (len(atoms),)
    assert np.isclose(energies.sum(), atoms.get_potential_energy(), atol=1e-12, rtol=0)


def test_get_tress_non_voigt_NEP3(PbTe):
    """NEP3 model supplied. Compares results to output from `nep_cpu`"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)
    PbTe.calc = calc
    stress = PbTe.get_stress(voigt=False)
    expected_stress = get_expected_stress(
        'tests/example_output/nep3_v3.3.1_PbTe_Fan22_PbTe_2atom_virial.out', voigt=False
    )

    assert stress.shape == (3, 3)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_stress_voigt_ordering_via_isolated_shear_strains():
    """Regression test for CPUNEP.get_stress()'s Voigt component ordering,
    using isolated pure-shear strains: since sigma = C @ epsilon (Hooke's
    law), a strain with only one off-diagonal component nonzero should
    produce a stress response concentrated at the matching ASE-Voigt index
    (ASE order: xx, yy, zz, yz, xz, xy) and not at either of the other two
    off-diagonal indices. This directly encodes the empirical verification
    performed when auditing tensor-ordering conventions across the codebase
    (see calorine/nep/tensor_conventions.py and calorine/calculators/cpunep.py)."""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.5) * (2, 2, 2)
    structure.rattle(0.05, seed=0)  # break symmetry so shear modes aren't degenerate
    structure.calc = CPUNEP(nep4)
    stress_reference = structure.get_stress()

    epsilon = 2e-3
    # (label, (row, col), expected dominant ASE-Voigt index)
    cases = [('xy', (0, 1), 5), ('xz', (0, 2), 4), ('yz', (1, 2), 3)]
    for label, (i, j), expected_index in cases:
        strain = np.zeros((3, 3))
        strain[i, j] = epsilon
        strain[j, i] = epsilon
        deformed = structure.copy()
        deformed.calc = structure.calc
        cell = structure.get_cell()
        deformed.set_cell(cell + cell @ strain.T, scale_atoms=True)
        delta = deformed.get_stress() - stress_reference

        dominant_index = int(np.argmax(np.abs(delta)))
        assert dominant_index == expected_index, (
            f'A pure {label} shear strain should produce a stress response '
            f'dominated by ASE-Voigt index {expected_index}, got {dominant_index}'
        )
        other_off_diagonal = [k for k in (3, 4, 5) if k != expected_index]
        assert abs(delta[expected_index]) > 5 * max(abs(delta[k]) for k in other_off_diagonal)


def test_get_potential_forces_and_stress_update_positions(PbTe):
    """Update the positions and make sure that the energies, forces and stress are also updated"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)

    copy = PbTe.copy()
    copy.calc = calc
    energy_initial = copy.get_potential_energy()
    forces_initial = copy.get_forces()
    stress_initial = copy.get_stress()

    # Move atoms slightly
    copy.set_positions([[0, 0, 0], [0, 0, 2.2]])
    energy_after = copy.get_potential_energy()
    forces_after = copy.get_forces()
    stress_after = copy.get_stress()

    diff_energy = np.abs(energy_after - energy_initial)
    diff_force = forces_initial - forces_after
    diff_stress = stress_initial - stress_after

    assert np.isclose(diff_energy, 1.80751674, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        diff_force, [[0, 0, 4.65672972], [0, 0, -4.65672972]], atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        diff_stress, [0, 0, 7.13057884e-06, 0, 0, 0], atol=1e-12, rtol=1e-6
    )


def test_get_potential_forces_and_stress_update_cell(PbTe):
    """Update the cell and make sure that the energies, forces and stress are still the same"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)

    copy = PbTe.copy()
    copy.calc = calc
    energy_initial = copy.get_potential_energy()
    forces_initial = copy.get_forces()
    stress_initial = copy.get_stress()

    # Change box
    new_cell = ([20, 0, 0], [0, 20, 0], [0, 0, 20])
    copy.set_cell(new_cell, scale_atoms=False)
    volume_factor = vacuum_cell[0][0] ** 3 / (new_cell[0][0] ** 3)
    copy.center()

    energy_after = copy.get_potential_energy()
    forces_after = copy.get_forces()
    stress_after = copy.get_stress()

    assert np.isclose(energy_initial, energy_after, atol=1e-12, rtol=1e-6)
    assert np.allclose(forces_initial, forces_after, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        stress_initial, stress_after / volume_factor, atol=1e-12, rtol=1e-6
    )


def test_get_potential_forces_and_stress_update_numbers(PbTe):
    """Update the atom numbers (species) and make sure that the
    energies, forces and stress are also updated.
    """
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)

    copy = PbTe.copy()
    copy.calc = calc
    energy_initial = copy.get_potential_energy()
    forces_initial = copy.get_forces()
    stress_initial = copy.get_stress()

    # Change atomic numbers
    copy.set_atomic_numbers([82, 82])  # Pb_2

    energy_after = copy.get_potential_energy()
    forces_after = copy.get_forces()
    stress_after = copy.get_stress()

    diff_energy = np.abs(energy_after - energy_initial)
    diff_force = forces_initial - forces_after
    diff_stress = stress_initial - stress_after
    assert np.isclose(diff_energy, 1.86577361, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        diff_force, [[0, 0, 1.07038059], [0, 0, -1.07038059]], atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        diff_stress, [0, 0, 1.17741865e-06, 0, 0, 0], atol=1e-12, rtol=1e-6
    )


def test_reset_calculator_on_atoms_change(PbTe):
    """Reset the calculator when changing the system."""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)

    copy = PbTe.copy()
    copy.calc = calc
    energy_initial = copy.get_potential_energy()
    forces_initial = copy.get_forces()
    stress_initial = copy.get_stress()

    # Copy system
    atoms_copy = copy.copy()
    original_cell = copy.cell.copy()
    atoms_copy.calc = calc

    assert calc.results == {}
    assert calc.nepy is None
    assert calc._nepy_atoms is None

    # Scale cell
    atoms_copy.set_cell(1.1 * original_cell, scale_atoms=True)
    energy_after = atoms_copy.get_potential_energy()
    forces_after = atoms_copy.get_forces()
    stress_after = atoms_copy.get_stress()

    diff_energy = np.abs(energy_after - energy_initial)
    diff_force = forces_initial - forces_after
    diff_stress = stress_initial - stress_after
    assert np.isclose(diff_energy, 0.28572432, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        diff_force, [[0, 0, 0.27278336], [0, 0, -0.27278336]], atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        diff_stress, [0, 0, 7.88470474e-07, 0, 0, 0], atol=1e-12, rtol=1e-6
    )


def test_get_potential_posix_path(PbTe):
    """Should properly cast posix path to str"""
    nep3 = Path('tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt')
    calc = CPUNEP(nep3)
    PbTe.calc = calc
    energy = PbTe.get_potential_energy()
    assert np.isclose(energy, -4.909041589570421, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize('kept_lines, block', [
    (12, 'network parameters'),
    (-5, 'descriptor scaler'),
])
def test_truncated_model_file_raises(tmp_path, kept_lines, block):
    """A model file holding fewer values than its header describes must raise.

    The parameter block of nep.txt carries one value per line, and a line past the end of the
    file yields no tokens, so reading it without a check goes past the end of the file. The
    two cases truncate inside the network parameters and inside the descriptor scaler, which
    are read by separate loops.
    """
    lines = Path('tests/nep_models/nep4_PbTe.txt').read_text().rstrip('\n').split('\n')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines[:kept_lines]) + '\n')
    with pytest.raises(RuntimeError, match=block):
        CPUNEP(str(p), atoms=bulk('PbTe', crystalstructure='rocksalt', a=6.0))


def test_truncated_model_file_raises_in_the_nep_module(tmp_path):
    """The nep module builds the backend through its own path, which must raise as well."""
    from calorine.nep import get_descriptors

    lines = Path('tests/nep_models/nep4_PbTe.txt').read_text().rstrip('\n').split('\n')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines[:12]) + '\n')
    with pytest.raises(RuntimeError, match='fewer values than its header describes'):
        get_descriptors(bulk('PbTe', crystalstructure='rocksalt', a=6.0),
                        model_filename=str(p))


def test_get_potential_and_forces_no_cell():
    """Should raise error if no cell is supplied"""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    calc = CPUNEP(nep3)
    atoms = Atoms('Pb', positions=[(0, 0, 0)])
    atoms.calc = calc
    with pytest.raises(ValueError) as e:
        atoms.get_potential_energy()
    assert 'Atoms must have a defined cell.' in str(e)


def test_get_potential_and_forces_no_potential():
    """Tries to get potentials and forces without specifying potential"""
    with pytest.raises(FileNotFoundError) as e:
        CPUNEP('nep.txt')
    assert 'nep.txt does not exist.' in str(e)


def test_get_potential_and_forces_no_atoms():
    """Tries to get potential and forces without specifying atoms"""
    nep3 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep3)
    with pytest.raises(ValueError) as e:
        calc.calculate()
    assert 'Atoms must be defined when calculating properties.' in str(e)


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt',
        'tests/nep_models/nep4_v3.9.5_PbTe.txt',
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
        'tests/nep_models/nep5_PbTe.txt',
    ],
)
def test_forces_agree_with_finite_differences(nep_file):
    """Analytic forces from CPUNEP must match central-difference numerical forces."""
    atoms = bulk('PbTe', crystalstructure='rocksalt', a=4)
    atoms.positions[0] += [0.03, 0.02, 0.01]
    atoms.calc = CPUNEP(nep_file)
    forces_analytic = atoms.get_forces()

    delta = 1e-3
    forces_numerical = np.zeros_like(forces_analytic)
    original_positions = atoms.positions.copy()
    for i in range(len(atoms)):
        for j in range(3):
            atoms.set_positions(original_positions.copy())
            atoms.positions[i, j] += delta
            E_fwd = atoms.get_potential_energy()

            atoms.set_positions(original_positions.copy())
            atoms.positions[i, j] -= delta
            E_bwd = atoms.get_potential_energy()

            forces_numerical[i, j] = -(E_fwd - E_bwd) / (2 * delta)

    atoms.set_positions(original_positions)
    np.testing.assert_allclose(forces_analytic, forces_numerical, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep_cm1.txt',
        'tests/nep_models/nep_cm2.txt',
    ],
)
def test_qnep_forces_agree_with_finite_differences(BTO, nep_file):
    """Analytic forces from CPUNEP must match central-difference numerical forces for
    qNEP (charge_mode 1/2) models, including the charge-response contribution to the
    force. An atom is displaced first, following the pattern used in
    `test_forces_agree_with_finite_differences` above. `delta` is kept small since the
    BTO fixture's small cell size relative to these toy models' cutoffs gives forces
    with much larger magnitude (tens of eV/Angstrom) than in that PbTe test, which would
    otherwise make the finite-difference truncation error exceed `atol`."""
    atoms = BTO
    atoms.positions[0] += [0.03, 0.02, 0.01]
    atoms.calc = CPUNEP(nep_file)
    forces_analytic = atoms.get_forces()

    delta = 5e-5
    forces_numerical = np.zeros_like(forces_analytic)
    original_positions = atoms.positions.copy()
    for i in range(len(atoms)):
        for j in range(3):
            atoms.set_positions(original_positions.copy())
            atoms.positions[i, j] += delta
            E_fwd = atoms.get_potential_energy()

            atoms.set_positions(original_positions.copy())
            atoms.positions[i, j] -= delta
            E_bwd = atoms.get_potential_energy()

            forces_numerical[i, j] = -(E_fwd - E_bwd) / (2 * delta)

    atoms.set_positions(original_positions)
    np.testing.assert_allclose(forces_analytic, forces_numerical, atol=1e-4, rtol=0)


def test_CPU_GPU_equivalent(PbTe):
    """Assert that the CPU and GPU implementation are equivalent"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    # CPU
    PbTe.calc = CPUNEP(nep4)
    cpu_energy = PbTe.get_potential_energy()
    cpu_forces = PbTe.get_forces()
    cpu_stress = PbTe.get_stress()
    # GPU
    PbTe.calc = GPUNEP(nep4)
    gpu_energy = PbTe.get_potential_energy()
    gpu_forces = PbTe.get_forces()
    gpu_stress = PbTe.get_stress()
    assert np.isclose(cpu_energy, gpu_energy, atol=1e-12, rtol=1e-5)
    # GPUMD forces are in single precision, meaning errors can add up to 1e-6
    assert np.allclose(cpu_forces, gpu_forces, atol=1e-12, rtol=1e-4)
    assert np.allclose(cpu_stress, gpu_stress, atol=1e-12, rtol=1e-4)


def test_CPU_GPU_equivalent_bulk(PbTeBulk):
    """Assert that the CPU and GPU implementation are equivalent for a bulk PbTE system"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    print(PbTeBulk.get_volume())
    # CPU
    PbTeBulk.calc = CPUNEP(nep4)
    cpu_energy = PbTeBulk.get_potential_energy()
    cpu_forces = PbTeBulk.get_forces()
    cpu_stress = PbTeBulk.get_stress(voigt=False)
    # GPU
    PbTeBulk.calc = GPUNEP(nep4)
    gpu_energy = PbTeBulk.get_potential_energy()
    gpu_forces = PbTeBulk.get_forces()
    gpu_stress = PbTeBulk.get_stress(voigt=False)
    assert np.isclose(cpu_energy, gpu_energy, atol=1e-5, rtol=1e-5)
    # GPUMD forces are in single precision, meaning errors can add up to 1e-6
    assert np.allclose(cpu_forces, gpu_forces, atol=1e-5, rtol=1e-5)
    assert np.allclose(cpu_stress, gpu_stress, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    'atom_index,displacement',
    [
        pytest.param(0, [0, 0, 0.1]),
        pytest.param(1, [-0.05, 0, 0]),
        pytest.param(2, [0, 0.1, -0.2]),
        pytest.param(3, [-0.05, 0.05, 0]),
    ],
)
def test_CPUNEP_GPUNEP_equivalent_qnep(atom_index, displacement, BTO):
    """CPUNEP and GPUNEP agree on the energy and the forces of a qNEP model.

    What limits the agreement is that GPUMD evaluates the Ewald sum in single
    precision.  The largest disagreement measured over these configurations is
    2.7e-5 eV/A, and it is bitwise reproducible across runs, so the bound below
    carries headroom for other hardware rather than for run-to-run scatter.
    """
    conf = BTO
    conf[atom_index].position += displacement
    conf.calc = CPUNEP('tests/nep_models/qnep_BTO.txt')
    energy_cpu = conf.get_potential_energy()
    forces_cpu = conf.get_forces()
    conf.calc = GPUNEP('tests/nep_models/qnep_BTO.txt')
    energy_gpu = conf.get_potential_energy()
    forces_gpu = conf.get_forces()
    assert np.isclose(energy_gpu, energy_cpu)
    assert np.allclose(forces_gpu, forces_cpu, atol=1e-4, rtol=1e-5), (
        f'Force mismatch: max diff = {np.max(np.abs(forces_cpu - forces_gpu)):.2e} eV/A'
    )


def test_CPUNEP_GPUNEP_equivalent_qnep_larger_cell():
    """CPUNEP and GPUNEP agree on a 20-atom cell, where the qNEP charges reach 0.86e.

    The five-atom cell above carries charges of at most 0.40e, so this case checks
    that the agreement holds once the charges, and with them the Ewald contribution,
    are twice as large.  Measured here: 7.9e-5 eV for the energy and 2.6e-5 eV/A for
    the forces.
    """
    structure = read('tests/example_files/qnep/test.xyz')
    structure.calc = CPUNEP('tests/nep_models/qnep_BTO.txt')
    energy_cpu = structure.get_potential_energy()
    forces_cpu = structure.get_forces()
    structure.calc = GPUNEP('tests/nep_models/qnep_BTO.txt')
    energy_gpu = structure.get_potential_energy()
    forces_gpu = structure.get_forces()
    assert np.isclose(energy_gpu, energy_cpu, atol=1e-3, rtol=1e-5)
    assert np.allclose(forces_gpu, forces_cpu, atol=1e-4, rtol=1e-5), (
        f'Force mismatch: max diff = {np.max(np.abs(forces_cpu - forces_gpu)):.2e} eV/A'
    )


@pytest.mark.parametrize('charge_mode', [1, 2])
def test_qnep_write_read_roundtrip_predictions_agree(charge_mode, BTO, tmp_path):
    """CPUNEP and GPUNEP predictions on a Model round-tripped through
    read_model()/write() must match the original nep.txt file, for both
    charge_mode 1 and 2 -- guards against write() losing the charge1/charge2
    header distinction and GPUMD silently selecting the wrong Ewald-summation
    algorithm."""
    orig_fname = f'tests/nep_models/nep_cm{charge_mode}.txt'
    potential = read_model(orig_fname)
    assert potential.charge_mode == charge_mode

    new_fname = str(tmp_path / 'nep.txt')
    potential.write(new_fname)

    atoms = BTO
    atoms.calc = CPUNEP(orig_fname)
    e_cpu_orig = atoms.get_potential_energy()
    f_cpu_orig = atoms.get_forces()

    atoms.calc = CPUNEP(new_fname)
    e_cpu_new = atoms.get_potential_energy()
    f_cpu_new = atoms.get_forces()

    assert np.isclose(e_cpu_orig, e_cpu_new)
    np.testing.assert_allclose(f_cpu_orig, f_cpu_new)

    atoms.calc = GPUNEP(orig_fname)
    e_gpu_orig = atoms.get_potential_energy()

    atoms.calc = GPUNEP(new_fname)
    e_gpu_new = atoms.get_potential_energy()

    assert np.isclose(e_gpu_orig, e_gpu_new)
    assert np.isclose(e_cpu_orig, e_gpu_orig)


def test_cpunep_readwrite_dict(NEP3CPUNEP):
    dict = NEP3CPUNEP.todict()
    assert dict['model_filename'] == 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    restored_calc = CPUNEP(**dict)
    all_keys = dict.keys()
    assert all(
        [getattr(restored_calc, key) == getattr(NEP3CPUNEP, key) for key in all_keys]
    )


def test_cpunep_tostr(NEP3CPUNEP):
    s = str(NEP3CPUNEP)
    assert 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt' in s


def test_cpunep_readwrite_db(tmpdir, NEP3CPUNEP, PbTeBulk):
    PbTeBulk.calc = NEP3CPUNEP
    with connect(f'{tmpdir}/db.db') as db:
        db.write(PbTeBulk)
    atoms = None
    with connect(f'{tmpdir}/db.db') as db:
        for row in db.select():
            atoms = row.toatoms()
            atoms.calc = CPUNEP(**row.calculator_parameters)
    assert atoms == PbTeBulk
    assert atoms.calc is not None
    all_keys = ['model_filename']
    assert all(
        [getattr(atoms.calc, key) == getattr(NEP3CPUNEP, key) for key in all_keys]
    )


# ---- get_dipole() ----
def test_get_dipole(DipoleCPUNEP):
    """Compares results to output from DFT."""
    structure = read('tests/example_files/dipole/test.xyz')
    dft_dipole = structure.get_dipole_moment()
    structure.calc = DipoleCPUNEP
    dipole = structure.get_dipole_moment()
    delta = dipole - dft_dipole

    assert dipole.shape == (3,)
    assert np.allclose(
        [0.06062515, 0.01333972, -0.00899516], delta, atol=1e-12, rtol=1e-5
    )


# ---- get_dipole_gradient ----
def test_get_dipole_gradient(DipoleCPUNEP, DipoleFile):
    """
    Dipole gradients are computed using finite differences.
    Compare calculator to Python implementation.
    """
    structure = read('tests/example_files/dipole/test.xyz')
    N = len(structure)

    # Get reference values with Python implementation
    gradient_forward_python = get_dipole_gradient(
        structure,
        model_filename=DipoleFile,
        displacement=0.001,
        backend='python',
        method='forward difference',
        charge=2.0,
    )

    gradient_central_python = get_dipole_gradient(
        structure,
        model_filename=DipoleFile,
        displacement=0.001,
        backend='python',
        method='central difference',
        charge=2.0,
    )

    assert gradient_forward_python.shape == (N, 3, 3)
    assert gradient_central_python.shape == (N, 3, 3)
    assert not np.allclose(
        gradient_central_python, gradient_forward_python, atol=1e-12, rtol=1e-6
    )
    assert not np.allclose(gradient_forward_python, 0, atol=1e-12, rtol=1e-6)

    # Test CPUNEP implementation
    DipoleCPUNEP.atoms = structure
    gradient_forward_cpp = DipoleCPUNEP.get_dipole_gradient(
        displacement=0.001, method='forward difference', charge=2.0
    )

    gradient_central_cpp = DipoleCPUNEP.get_dipole_gradient(
        displacement=0.001, method='central difference', charge=2.0
    )

    assert gradient_forward_cpp.shape == (N, 3, 3)
    assert gradient_central_cpp.shape == (N, 3, 3)
    assert np.allclose(
        gradient_forward_cpp, gradient_forward_python, atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        gradient_central_cpp, gradient_central_python, atol=1e-12, rtol=1e-6
    )


def test_get_dipole_gradient_second_order(DipoleCPUNEP, DipoleFile):
    """Compare second order central difference to first order"""
    structure = read('tests/example_files/dipole/test.xyz')
    N = len(structure)

    gradient_second_python = get_dipole_gradient(
        structure,
        model_filename=DipoleFile,
        displacement=1e-2,
        backend='python',
        method='second order central difference',
        charge=2.0,
    )

    DipoleCPUNEP.atoms = structure
    gradient_first_cpp = DipoleCPUNEP.get_dipole_gradient(
        displacement=1e-2, method='central difference', charge=2.0
    )

    gradient_second_cpp = DipoleCPUNEP.get_dipole_gradient(
        displacement=1e-2, method='second order central difference', charge=2.0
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


def test_get_dipole_gradient_defaults(DipoleCPUNEP, DipoleFile):
    """Make sure that the results with default kwargs match expected results."""
    structure = read('tests/example_files/dipole/test.xyz')

    DipoleCPUNEP.atoms = structure
    gradient_default = DipoleCPUNEP.get_dipole_gradient()

    DipoleCPUNEP.atoms = structure
    gradient_central = DipoleCPUNEP.get_dipole_gradient(
        displacement=0.01, method='central difference'
    )

    assert np.allclose(gradient_default, gradient_central, atol=1e-12, rtol=1e-6)
    assert np.allclose(gradient_default, gradient_central, atol=1e-12, rtol=1e-6)


def test_get_dipole_gradient_numeric(DipoleCPUNEP, DipoleFile):
    """Compare gradient to manually computed, for a two atom system.
    See test_nep_nep.py > test_get_dipole_gradient_numeric
    for the manual calculation of the target values.
    """
    structure = read('tests/example_files/dipole/test.xyz')[:2]

    expected = [1.31183167, -0.04502248, -0.03081582]
    gradient_python = get_dipole_gradient(
        structure,
        model_filename=DipoleFile,
        displacement=0.01,
        backend='python',
        method='forward difference',
        charge=2.0,
    )
    gradient = gradient_python[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)

    DipoleCPUNEP.atoms = structure
    gradient_cpp = DipoleCPUNEP.get_dipole_gradient(
        displacement=0.01, method='forward difference', charge=2.0
    )
    gradient = gradient_cpp[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)


def test_get_dipole_gradient_numeric_without_correction(DipoleCPUNEP, DipoleFile):
    """Compare gradient to manually computed, for a two atom system
    See test_nep_nep.py > test_get_dipole_gradient_numeric_wihtout_correction.
    for the manual calculation of the target values
    """
    structure = read('tests/example_files/dipole/test.xyz')[:2]

    expected = [-0.5696289, -0.04502248, -0.03081582]
    gradient_python = get_dipole_gradient(
        structure,
        model_filename=DipoleFile,
        displacement=0.01,
        backend='python',
        method='forward difference',
        charge=0.0,
    )
    gradient = gradient_python[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)

    DipoleCPUNEP.atoms = structure
    gradient_cpp = DipoleCPUNEP.get_dipole_gradient(
        displacement=0.01, method='forward difference', charge=0.0
    )
    gradient = gradient_cpp[0, 0, :]
    assert np.allclose(expected, gradient, atol=1e-12, rtol=1e-6)


def test_get_dipole_gradient_invalid_method(DipoleCPUNEP, PbTe):
    """Tries to get dipole gradient whilst specifying an invalid method"""
    with pytest.raises(ValueError) as e:
        DipoleCPUNEP.atoms = PbTe
        DipoleCPUNEP.get_dipole_gradient(displacement=0.01, method='lmao')
    assert 'Invalid method lmao for calculating gradient' in str(e)


def test_get_dipole_gradient_invalid_displacement(DipoleCPUNEP, PbTe):
    """Tries to get dipole gradient with an invalid displacement"""
    with pytest.raises(ValueError) as e:
        DipoleCPUNEP.atoms = PbTe
        DipoleCPUNEP.get_dipole_gradient(displacement=-0.01, method='lmao')
    assert 'displacement must be > 0 Å' in str(e)


def test_get_dipole_gradient_invalid_potential(NEP3CPUNEP, PbTe):
    """Tries to get dipole gradient with a non-dipole model"""
    with pytest.raises(ValueError) as e:
        NEP3CPUNEP.atoms = PbTe
        NEP3CPUNEP.get_dipole_gradient()
    assert 'Dipole gradients are only defined for dipole NEP models.' in str(e)


# --- get_polarizability ---
def test_get_polarizability_NEP3(PolarizabilityNEP3CPUNEP, BaZrO3):
    """
    Case: NEP3 model supplied. Compares results to output from DFT.
    """
    PolarizabilityNEP3CPUNEP.atoms = BaZrO3
    pol = PolarizabilityNEP3CPUNEP.get_polarizability()
    dft_pol = BaZrO3.info['pol'].reshape(3, 3)
    delta = pol - dft_pol

    assert pol.shape == (3, 3)
    assert np.allclose(delta.mean(), 0.0323862, atol=1e-12, rtol=1e-5)


def test_get_polarizability_NEP4(PolarizabilityNEP4CPUNEP, H2O):
    """
    Case: NEP4 model supplied. Compares to hardcoded value.
    """
    PolarizabilityNEP4CPUNEP.atoms = H2O
    pol = PolarizabilityNEP4CPUNEP.get_polarizability()
    target = [
        [2.04535449e0, 0.00000000e0, 0.0000000e0],
        [0.00000000e0, 1.59665294e0, -1.25247035e-15],
        [0.00000000e0, -1.25247035e-15, 1.67547474e0],
    ]

    assert pol.shape == (3, 3)
    assert np.allclose(pol, target, atol=1e-12, rtol=1e-5)


def test_get_polarizability_nepy_is_not_none(PolarizabilityNEP4CPUNEP, H2O):
    """
    Test functionality when nepy object has already been configured.
    """
    PolarizabilityNEP4CPUNEP.atoms = H2O
    PolarizabilityNEP4CPUNEP._setup_nepy()

    pol = PolarizabilityNEP4CPUNEP.get_polarizability()
    assert pol.shape == (3, 3)


def test_get_polarizability_invalid_potential(NEP3CPUNEP, PbTe):
    """Tries to get dipole gradient with a non-polarizability model"""
    with pytest.raises(ValueError) as e:
        NEP3CPUNEP.atoms = PbTe
        NEP3CPUNEP.get_polarizability()
    assert 'Polarizability is only defined for polarizability NEP models.' in str(e)


def test_get_polarizability_invalid_properties(PolarizabilityNEP4CPUNEP, H2O):
    """Tries to get dipole gradient with a non-polarizability model"""
    with pytest.raises(ValueError) as e:
        PolarizabilityNEP4CPUNEP.atoms = H2O
        PolarizabilityNEP4CPUNEP.get_polarizability(properties=['dipole'])
    assert 'Polarizability is only defined for polarizability NEP models.' in str(e)


# --- get_polarizability_gradient ---
@pytest.mark.parametrize(
    'component,tensor_size',
    [('x', 1), ('y', 1), ('z', 1), (['x', 'y'], 2), (['x', 'y', 'z'], 3), ('full', 3)],
)
@pytest.mark.parametrize(
    'model_fixture,file_fixture,structure_fixture',
    [
        ('PolarizabilityNEP3CPUNEP', 'PolarizabilityFileNEP3', 'BaZrO3'),
        ('PolarizabilityNEP4CPUNEP', 'PolarizabilityFileNEP4', 'H2O'),
    ],
)
def test_get_polarizability_gradient(
    request, model_fixture, file_fixture, structure_fixture, component, tensor_size
):
    """
    Polarizability gradients are computed using finite differences.
    For computational efficiency we allow for only computing certain
    components, which we test here.
    """
    # Ugly hacky workaround, but it's the only way
    # to use fixtures in mark.parametrize:
    # https://engineeringfordatascience.com/posts/pytest_fixtures_with_parameterize/
    model = request.getfixturevalue(model_fixture)
    file = request.getfixturevalue(file_fixture)
    structure = request.getfixturevalue(structure_fixture)

    N = len(structure)
    displacement = 1e-2
    # Test python implementation
    gradient_python = get_polarizability_gradient(
        structure, model_filename=file, displacement=displacement, component=component
    )
    # Get CPUNEP implementation
    model.atoms = structure
    gradient = model.get_polarizability_gradient(
        displacement=displacement, component=component
    )
    assert gradient.shape == (N, tensor_size, 3, 3)
    assert not np.allclose(gradient, 0, atol=1e-12, rtol=1e-6)
    assert np.allclose(gradient, gradient_python, atol=1e-12, rtol=1e-6)


def test_get_polarizability_gradient_nepy_is_not_none(PolarizabilityNEP4CPUNEP, H2O):
    """
    Test functionality when nepy object has already been set.
    """
    PolarizabilityNEP4CPUNEP.atoms = H2O
    PolarizabilityNEP4CPUNEP._setup_nepy()

    pol = PolarizabilityNEP4CPUNEP.get_polarizability_gradient()
    assert pol.shape == (3, 3, 3, 3)


def test_get_polarizability_gradient_invalid_potential(NEP3CPUNEP, PbTe):
    """Tries to get polarizability gradient with a non-polarizability model"""
    with pytest.raises(ValueError) as e:
        NEP3CPUNEP.atoms = PbTe
        NEP3CPUNEP.get_polarizability_gradient()
    assert (
        'Polarizability gradients are only defined for polarizability NEP models.'
        in str(e)
    )


def test_get_polarizability_gradient_invalid_displacement(
    PolarizabilityNEP3CPUNEP, PbTe
):
    """Tries to get polarizability gradient with an invalid displacement"""
    with pytest.raises(ValueError) as e:
        PolarizabilityNEP3CPUNEP.atoms = PbTe
        PolarizabilityNEP3CPUNEP.get_polarizability_gradient(displacement=-0.01)
    assert 'displacement must be > 0 Å' in str(e)


# --- get_descriptors ---
@pytest.mark.parametrize(
    'file_fixture,structure_fixture',
    [
        ('PolarizabilityFileNEP3', 'BaZrO3'),
        ('PolarizabilityFileNEP4', 'H2O'),
        ('NEP3File', 'PbTe'),
    ],
)
def test_get_descriptors_consistent(request, file_fixture, structure_fixture):
    """Ensure that predictions from CPUNEP are consistent with get_descriptors()."""
    # Ugly hacky workaround, but it's the only way
    # to use fixtures in mark.parametrize:
    # https://engineeringfordatascience.com/posts/pytest_fixtures_with_parameterize/
    file = request.getfixturevalue(file_fixture)
    structure = request.getfixturevalue(structure_fixture)
    calc = CPUNEP(file)
    structure.calc = calc

    cpunep_descriptors = calc.get_descriptors()
    ref_descriptors = get_descriptors(structure, file)
    assert len(cpunep_descriptors) == len(structure)
    assert np.allclose(cpunep_descriptors, ref_descriptors)


def test_get_descriptors_move_atoms(PbTe, NEP3File):
    calc = CPUNEP(NEP3File)
    PbTe.calc = calc

    # move one of the atoms
    before = calc.get_descriptors()
    r = PbTe.positions
    r[0] += 0.2
    PbTe.positions = r
    after = calc.get_descriptors()
    assert not np.allclose(before, after)


def test_get_descriptors_no_atoms(PbTe, NEP3File):
    calc = CPUNEP(NEP3File)
    with pytest.raises(ValueError) as e:
        calc.get_descriptors()
    assert 'Atoms must be defined when calculating properties.' in str(e)


# --- meta data ---
@pytest.mark.parametrize(
    'nep_file,version,species',
    [
        ('./tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt', 3, ['Pb', 'Te']),
        ('./tests/nep_models/nep4_dipole_Christian.txt', 4, ['F', 'Si', 'C', 'H']),
    ],
)
def test_model_type_version_and_species(nep_file, version, species):
    """Check that CPUNEP has correct attributes set."""
    calc = CPUNEP(nep_file)
    assert calc.nep_version == version
    assert set(calc.supported_species) == set(species)


@pytest.mark.parametrize(
    'nep_file,atoms,raises',
    [
        ('./tests/nep_models/nep3_v3.8_CH_zbl.txt', 'PbTe', True),
        ('./tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt', 'C', True),
    ],
)
def test_CPUNEP_invalid_species(request, nep_file, atoms, raises):
    """Check that CPUNEP throws an error if atoms contains unsupported species."""
    atoms = request.getfixturevalue(atoms)
    calc = CPUNEP(nep_file)
    if raises:
        with pytest.raises(ValueError) as e:
            atoms.calc = calc
        assert (
            'Structure contains species that are not supported by the NEP model.'
            in str(e)
        )
    else:
        atoms.calc = calc
        species_in_atoms_object = set(np.unique(atoms.get_chemical_symbols()))
        assert species_in_atoms_object.issubset(calc.supported_species)


# ---- get_charges ----
def test_get_charges(ChargeCPUNEP):
    """Compares results to predicted values from the NEP module."""
    structure = read('tests/example_files/qnep/test.xyz')
    nep_charges = np.loadtxt('tests/example_files/qnep/charge_test.out')
    ChargeCPUNEP.atoms = structure
    charges = ChargeCPUNEP.get_charges()
    assert charges.shape == (len(structure),)
    assert np.allclose(charges, nep_charges, atol=1e-2, rtol=1e-2)


def test_get_charges_invalid_potential(NEP3CPUNEP, PbTeBulk):
    """Raises a ValueError if the model is not a charge model."""
    NEP3CPUNEP.atoms = PbTeBulk
    with pytest.raises(PropertyNotImplementedError) as e:
        NEP3CPUNEP.get_charges()
    assert 'charges property not implemented' in str(e)


# ---- get_born_effective_charges ----
def test_get_born_effective_charges(ChargeCPUNEP):
    """Compares results to output from DFT and predicted values from the NEP module."""
    structure = read('tests/example_files/qnep/test.xyz')
    becs_from_file = np.loadtxt('tests/example_files/qnep/bec_test.out')
    nep_bec = becs_from_file[:, :9]  # BECs predicted during training
    dft_bec = becs_from_file[:, 9:]  # BECs from DFT
    ChargeCPUNEP.atoms = structure
    bec = ChargeCPUNEP.get_born_effective_charges()
    max_delta = np.abs(bec - dft_bec).max()

    assert bec.shape == (len(structure), 9)
    assert np.allclose(bec, nep_bec, atol=1e-6, rtol=1e-4)
    # This check serves as another regression test
    assert np.allclose(0.3432989861146245, max_delta, atol=1e-12, rtol=1e-5)


def test_get_born_effective_charges_invalid_potential(NEP3CPUNEP, PbTeBulk):
    """Raises a ValueError if the model is not a charge model."""
    NEP3CPUNEP.atoms = PbTeBulk
    with pytest.raises(ValueError) as e:
        NEP3CPUNEP.get_born_effective_charges()
    assert (
        'This model does not support the calculation of Born effective charges.'
        in str(e)
    )


# --- reuse of a calculator across structures ---
@pytest.fixture
def PbTeSmall():
    return bulk('PbTe', crystalstructure='rocksalt', a=6.0)


@pytest.fixture
def PbTeLarge(PbTeSmall):
    return PbTeSmall * (2, 2, 2)


@pytest.mark.parametrize('order', ['growing', 'shrinking'])
def test_reuse_calculator_across_sizes_descriptors(
    NEP3File, PbTeSmall, PbTeLarge, order
):
    """Descriptors must describe the structure that is passed in, whatever
    structure the calculator saw first."""
    structures = [PbTeSmall, PbTeLarge]
    if order == 'shrinking':
        structures = structures[::-1]

    calc = CPUNEP(NEP3File)
    for structure in structures:
        descriptors = calc.get_descriptors(structure)
        expected = get_descriptors(structure, NEP3File)
        assert descriptors.shape == (len(structure), expected.shape[1])
        assert np.allclose(descriptors, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('order', ['growing', 'shrinking'])
def test_reuse_calculator_across_sizes_energy_forces_stress(
    NEP3File, PbTeSmall, PbTeLarge, order
):
    """Energy, forces and stress must match a freshly created calculator."""
    structures = [PbTeSmall, PbTeLarge]
    if order == 'shrinking':
        structures = structures[::-1]

    calc = CPUNEP(NEP3File)
    for structure in structures:
        reference = CPUNEP(NEP3File)
        energy = calc.get_potential_energy(structure)
        forces = calc.get_forces(structure)
        stress = calc.get_stress(structure)

        assert forces.shape == (len(structure), 3)
        assert stress.shape == (6,)
        assert np.isclose(
            energy, reference.get_potential_energy(structure), atol=1e-12, rtol=0
        )
        assert np.allclose(
            forces, reference.get_forces(structure), atol=1e-12, rtol=0
        )
        assert np.allclose(
            stress, reference.get_stress(structure), atol=1e-12, rtol=0
        )


def test_reuse_calculator_same_size_different_species(NEP3File):
    """Species and masses must be updated when the number of atoms is unchanged."""
    TePb = Atoms('TePb', positions=[(0, 0, 0), (0, 0, 1.1)], cell=vacuum_cell)
    Pb2 = Atoms('Pb2', positions=[(0, 0, 0), (0, 0, 1.1)], cell=vacuum_cell)

    calc = CPUNEP(NEP3File)
    for structure in (TePb, Pb2):
        reference = CPUNEP(NEP3File)
        assert np.isclose(
            calc.get_potential_energy(structure),
            reference.get_potential_energy(structure),
            atol=1e-12,
            rtol=0,
        )


def test_results_not_reused_across_structures(NEP3File, PbTeSmall):
    """Cached results must not survive a change of structure."""
    displaced = PbTeSmall.copy()
    displaced.positions[0] += 0.3

    calc = CPUNEP(NEP3File)
    energy_first = calc.get_potential_energy(PbTeSmall)
    calc.get_descriptors(displaced)
    energy_second = calc.get_potential_energy(displaced)

    expected = CPUNEP(NEP3File).get_potential_energy(displaced)
    assert np.isclose(energy_second, expected, atol=1e-12, rtol=0)
    assert not np.isclose(energy_second, energy_first)


def test_nepy_reused_when_structure_unchanged(NEP3File, PbTeSmall):
    """The backend must not be rebuilt when nothing has changed."""
    calc = CPUNEP(NEP3File)
    calc.get_descriptors(PbTeSmall)
    nepy = calc.nepy
    calc.get_descriptors(PbTeSmall)
    assert calc.nepy is nepy


def test_nepy_rebuilt_when_number_of_atoms_changes(NEP3File, PbTeSmall, PbTeLarge):
    """The backend must be rebuilt when the number of atoms changes."""
    calc = CPUNEP(NEP3File)
    calc.get_descriptors(PbTeSmall)
    nepy = calc.nepy
    assert calc.natoms == len(PbTeSmall)
    assert len(calc._nepy_atoms) == len(PbTeSmall)

    calc.get_descriptors(PbTeLarge)
    assert calc.nepy is not nepy
    assert calc.natoms == len(PbTeLarge)
    assert len(calc._nepy_atoms) == len(PbTeLarge)


@pytest.mark.parametrize(
    'entry_point', ['get_descriptors', 'get_potential_energy', 'calculate']
)
def test_invalid_species_through_atoms_argument(NEP3File, PbTeBulk, C, entry_point):
    """Passing an unsupported structure must raise rather than end the process."""
    calc = CPUNEP(NEP3File)
    calc.get_potential_energy(PbTeBulk)
    with pytest.raises(ValueError) as e:
        getattr(calc, entry_point)(C)
    assert (
        'Structure contains species that are not supported by the NEP model.'
        in str(e)
    )


# --- gradients follow the current structure ---
def test_get_dipole_gradient_after_in_place_displacement(DipoleCPUNEP, DipoleFile):
    """The dipole gradient must follow a structure that is modified in place."""
    structure = read('tests/example_files/dipole/test.xyz')
    DipoleCPUNEP.set_atoms(structure)
    gradient_initial = DipoleCPUNEP.get_dipole_gradient(displacement=0.01)

    structure.positions[0] += 0.1
    gradient_after = DipoleCPUNEP.get_dipole_gradient(displacement=0.01)

    expected = get_dipole_gradient(structure, DipoleFile, displacement=0.01)
    assert not np.allclose(gradient_initial, gradient_after)
    assert np.allclose(gradient_after, expected, atol=1e-12, rtol=0)


def test_get_dipole_gradient_with_atoms_argument(DipoleCPUNEP, DipoleFile):
    """An explicit structure must be picked up after the calculator was detached."""
    structure = read('tests/example_files/dipole/test.xyz')
    DipoleCPUNEP.set_atoms(structure)
    DipoleCPUNEP.get_dipole_moment(structure)  # replaces `atoms` with a copy

    structure.positions[0] += 0.1
    gradient = DipoleCPUNEP.get_dipole_gradient(displacement=0.01, atoms=structure)

    expected = get_dipole_gradient(structure, DipoleFile, displacement=0.01)
    assert np.allclose(gradient, expected, atol=1e-12, rtol=0)


def test_get_polarizability_gradient_after_in_place_displacement(
    PolarizabilityNEP4CPUNEP, PolarizabilityFileNEP4, H2O
):
    """The polarizability gradient must follow a structure modified in place."""
    PolarizabilityNEP4CPUNEP.set_atoms(H2O)
    gradient_initial = PolarizabilityNEP4CPUNEP.get_polarizability_gradient(
        displacement=0.01
    )

    H2O.positions[0] += 0.1
    gradient_after = PolarizabilityNEP4CPUNEP.get_polarizability_gradient(
        displacement=0.01
    )

    expected = get_polarizability_gradient(
        H2O, PolarizabilityFileNEP4, displacement=0.01
    )
    assert not np.allclose(gradient_initial, gradient_after)
    assert np.allclose(gradient_after, expected, atol=1e-12, rtol=0)


def test_get_polarizability_gradient_with_atoms_argument(
    PolarizabilityNEP4CPUNEP, PolarizabilityFileNEP4, H2O
):
    """An explicit structure must be picked up after the calculator was detached."""
    PolarizabilityNEP4CPUNEP.set_atoms(H2O)
    PolarizabilityNEP4CPUNEP.get_polarizability(H2O)  # replaces `atoms` with a copy

    H2O.positions[0] += 0.1
    gradient = PolarizabilityNEP4CPUNEP.get_polarizability_gradient(
        displacement=0.01, atoms=H2O
    )

    expected = get_polarizability_gradient(
        H2O, PolarizabilityFileNEP4, displacement=0.01
    )
    assert np.allclose(gradient, expected, atol=1e-12, rtol=0)


# --- _nepy guards ---
def make_nepy(NEP3File):
    """Creates a NEPY object for a two-atom PbTe structure."""
    cell = [6.0, 0, 0, 0, 6.0, 0, 0, 0, 6.0]
    positions = [0.0, 1.5, 0.0, 0.0, 0.0, 0.0]  # [x1, x2, y1, y2, z1, z2]
    return _nepy.NEPY(
        NEP3File, 2, cell, ['Pb', 'Te'], positions, [207.2, 127.6]
    )


@pytest.mark.parametrize(
    'setter,argument',
    [
        ('set_positions', [0.0, 0.0, 0.0]),
        ('set_positions', [0.0] * 9),
        ('set_masses', [1.0]),
        ('set_masses', [1.0, 1.0, 1.0]),
        ('set_symbols', ['Pb']),
        ('set_symbols', ['Pb', 'Te', 'Pb']),
        ('set_cell', [0.0] * 8),
    ],
)
def test_nepy_setters_reject_wrong_size(NEP3File, setter, argument):
    """The setters must raise rather than write outside their buffers."""
    nepy = make_nepy(NEP3File)
    with pytest.raises(RuntimeError) as e:
        getattr(nepy, setter)(argument)
    assert 'Expected' in str(e)
    # The object must be untouched and still usable.
    model = read_model(NEP3File)
    dimension = model.n_descriptor_radial + model.n_descriptor_angular
    assert len(nepy.get_descriptors()) == 2 * dimension


@pytest.mark.parametrize('symbols', [['Pb', 'C'], ['C', 'C']])
def test_nepy_rejects_unsupported_species(NEP3File, symbols):
    """An unsupported species must raise rather than end the process."""
    nepy = make_nepy(NEP3File)
    with pytest.raises(ValueError) as e:
        nepy.set_symbols(symbols)
    assert 'not used in the given NEP model' in str(e)


@pytest.mark.parametrize(
    'natoms,cell,symbols,positions,masses,error',
    [
        (2, [0.0] * 8, ['Pb', 'Te'], [0.0] * 6, [1.0, 1.0], RuntimeError),
        (2, [0.0] * 9, ['Pb'], [0.0] * 6, [1.0, 1.0], RuntimeError),
        (2, [0.0] * 9, ['Pb', 'Te'], [0.0] * 3, [1.0, 1.0], RuntimeError),
        (2, [0.0] * 9, ['Pb', 'Te'], [0.0] * 6, [1.0], RuntimeError),
        (0, [0.0] * 9, [], [], [], ValueError),
    ],
)
def test_nepy_constructor_rejects_inconsistent_sizes(
    NEP3File, natoms, cell, symbols, positions, masses, error
):
    """The constructor must reject arguments that disagree on the atom count."""
    with pytest.raises(error):
        _nepy.NEPY(NEP3File, natoms, cell, symbols, positions, masses)
