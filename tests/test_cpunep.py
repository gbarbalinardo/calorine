import contextlib
import locale
import re
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from ase.data import chemical_symbols
from ase.db import connect
from ase.io import read
from ase.stress import full_3x3_to_voigt_6_stress
from ase.calculators.calculator import Parameters, PropertyNotImplementedError

import _nepy
from conftest import latent_space_reference
from calorine.calculators import CPUNEP, GPUNEP
from calorine.nep import (
    get_dipole_gradient,
    get_polarizability_gradient,
    get_descriptors,
    get_latent_space,
    get_potential_forces_and_virials,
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
def H2O():
    return read('tests/example_files/polarizability/H2O.xyz')


@pytest.fixture
def PbTeBulk():
    PbTeBulk = bulk('PbTe', crystalstructure='rocksalt', a=4)
    PbTeBulk[0].position += np.array([0.03, 0.02, 0])
    return PbTeBulk


@pytest.fixture
def NEP4File():
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    return nep4


@pytest.fixture
def NEP4CPUNEP(NEP4File):
    calc = CPUNEP(NEP4File)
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
def PolarizabilityFileNEP4():
    return 'tests/nep_models/nep4_polarizability_water.txt'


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
def test_get_potential_forces_and_stress(PbTe):
    """NEP4 model supplied. Compares results to output from `nep_cpu`"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)
    PbTe.calc = calc
    energy = PbTe.get_potential_energy()
    forces = PbTe.get_forces()
    stress = PbTe.get_stress()

    expected_forces = get_expected_forces(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_force.out'
    )
    expected_stress = get_expected_stress(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_virial.out'
    )

    assert energy.shape == ()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert np.allclose(forces[0, :], -forces[1, :], atol=1e-12, rtol=0)  # Newton III
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_potential_forces_and_stress_set_atoms_constructor(PbTe):
    """Set atoms directly when creating the calculator"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    CPUNEP(nep4, atoms=PbTe)
    energy = PbTe.get_potential_energy()
    forces = PbTe.get_forces()
    stress = PbTe.get_stress()

    expected_forces = get_expected_forces(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_force.out'
    )
    expected_stress = get_expected_stress(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_virial.out'
    )

    assert energy.shape == ()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert np.allclose(forces[0, :], -forces[1, :], atol=1e-12, rtol=0)  # Newton III
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_potential_forces_and_stress_set_atoms_calculate(PbTe):
    """Set atoms directly when calling calculate on the calculator"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)
    calc.calculate(atoms=PbTe)
    results = calc.results
    energy = results['energy']
    forces, stress = results['forces'], results['stress']

    expected_forces = get_expected_forces(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_force.out'
    )
    expected_stress = get_expected_stress(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_virial.out', voigt=True
    )

    assert energy.shape == ()
    assert forces.shape == (2, 3)
    assert stress.shape == (6,)
    assert np.allclose(forces[0, :], -forces[1, :], atol=1e-12, rtol=0)  # Newton III
    assert np.allclose(forces, expected_forces, atol=1e-12, rtol=0)
    assert np.allclose(stress, expected_stress, atol=1e-12, rtol=0)


def test_get_potential_forces_and_stress_debug(tmpdir, PbTe):
    """Compares result with debug flag enabled."""
    nep4 = 'tests/nep_models/nep4_PbTe.txt'
    calc = CPUNEP(nep4, debug=True)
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
    nep4 = 'tests/nep_models/nep4_PbTe.txt'
    calc = CPUNEP(nep4)
    PbTe.calc = calc
    energies = PbTe.get_potential_energies()
    assert energies.shape == (len(PbTe),)
    assert np.isclose(energies.sum(), PbTe.get_potential_energy(), atol=1e-12, rtol=0)


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep4_PbTe.txt',
    'tests/nep_models/nep_cm1.txt',
    'tests/nep_models/nep4_vdw_PbTe.txt',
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


def test_get_stress_non_voigt(PbTe):
    """NEP4 model supplied. Compares results to output from `nep_cpu`"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)
    PbTe.calc = calc
    stress = PbTe.get_stress(voigt=False)
    expected_stress = get_expected_stress(
        'tests/example_output/nep4_v3.9.5_PbTe_PbTe_2atom_virial.out', voigt=False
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
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)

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

    assert np.isclose(diff_energy, 6.044696219598985, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        diff_force, [[0, 0, -18.270292260614134], [0, 0, 18.270292260614134]],
        atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        diff_stress, [0, 0, -4.051408037009785e-06, 0, 0, 0], atol=1e-12, rtol=1e-6
    )


def test_get_potential_forces_and_stress_update_cell(PbTe):
    """Update the cell and make sure that the energies, forces and stress are still the same"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)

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
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)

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
    assert np.isclose(diff_energy, 5.259322940681737, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        diff_force, [[0, 0, -22.790508231414854], [0, 0, 22.790508231414854]],
        atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        diff_stress, [0, 0, -2.506955905455631e-05, 0, 0, 0], atol=1e-12, rtol=1e-6
    )


def test_reset_calculator_on_atoms_change(PbTe):
    """Reset the calculator when changing the system."""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)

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
    assert np.isclose(diff_energy, 5.227096440004237, atol=1e-12, rtol=1e-6)
    assert np.allclose(
        diff_force, [[0, 0, -26.476635262116805], [0, 0, 26.476635262116805]],
        atol=1e-12, rtol=1e-6
    )
    assert np.allclose(
        diff_stress, [0, 0, -3.0342461260297622e-05, 0, 0, 0], atol=1e-12, rtol=1e-6
    )


def test_get_potential_posix_path(PbTe):
    """Should properly cast posix path to str"""
    nep4 = Path('tests/nep_models/nep4_v3.9.5_PbTe.txt')
    calc = CPUNEP(nep4)
    PbTe.calc = calc
    energy = PbTe.get_potential_energy()
    assert np.isclose(energy, 8.020131855342717, atol=1e-12, rtol=1e-6)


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


def _write_model_with_header_line(tmp_path, index, line, model='nep4_PbTe.txt'):
    """Writes a model from tests/nep_models to tmp_path with one header line replaced."""
    lines = Path(f'tests/nep_models/{model}').read_text().split('\n')
    lines[index] = line
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines))
    return p


# Each case holds the index of the header line, its replacement, and two parts of the message.
_MALFORMED_HEADER_LINES = [
    (1, 'cutoff 8 4 74', 'cutoff should have 4 or num_types * 2 + 2 parameters', 'cutoff 8 4 74'),
    (4, 'l_max 4 2', 'This line should be l_max', 'l_max 4 2'),
    (5, 'ANN 30', 'This line should be ANN', 'ANN 30'),
]


@pytest.mark.parametrize('index, line, rule, quoted', _MALFORMED_HEADER_LINES + [
    (2, 'n_max four 4', "Cannot read 'four' as an integer", 'n_max four 4'),
    (0, 'nep4 0', 'should have at least 3 items', 'nep4 0'),
])
def test_malformed_header_line_raises_in_the_nep_module(tmp_path, index, line, rule, quoted):
    """The backend must report a malformed header line instead of ending the interpreter."""
    p = _write_model_with_header_line(tmp_path, index, line)
    with pytest.raises(RuntimeError) as e:
        get_descriptors(bulk('PbTe', crystalstructure='rocksalt', a=6.0),
                        model_filename=str(p))
    assert rule in str(e.value)
    assert quoted in str(e.value)


@pytest.mark.parametrize('index, line, rule, quoted', _MALFORMED_HEADER_LINES)
def test_malformed_header_line_raises(tmp_path, index, line, rule, quoted):
    """CPUNEP must pass on the error of the backend for a malformed header line."""
    p = _write_model_with_header_line(tmp_path, index, line)
    with pytest.raises(RuntimeError) as e:
        CPUNEP(str(p), atoms=bulk('PbTe', crystalstructure='rocksalt', a=6.0))
    assert rule in str(e.value)
    assert quoted in str(e.value)


# The upper limits are the sizes of the fixed arrays in src/nepy, which a larger value overruns.
@pytest.mark.parametrize('index, line, rule, quoted', [
    (0, 'nep4 0 Te Pb', 'The number of types should be between 1 and 94, got 0', 'nep4 0'),
    (0, 'nep4 95 Te Pb', 'The number of types should be between 1 and 94, got 95', 'nep4 95'),
    (0, 'nep4 2.9 Te Pb', "Cannot read '2.9' as an integer", 'nep4 2.9 Te Pb'),
    (1, 'cutoff -8 4 74 10', '0 < rc_angular <= rc_radial <= 100', 'cutoff -8 4'),
    (1, 'cutoff 101 4 74 10', '0 < rc_angular <= rc_radial <= 100', 'cutoff 101 4'),
    (1, 'cutoff 4 8 74 10', '0 < rc_angular <= rc_radial <= 100', 'cutoff 4 8'),
    (1, 'cutoff 8 nan 74 10', "Cannot read 'nan' as a number", 'cutoff 8 nan 74 10'),
    (1, 'cutoff 8 inf 74 10', "Cannot read 'inf' as a number", 'cutoff 8 inf 74 10'),
    (1, 'cutoff 8abc 4 74 10', "Cannot read '8abc' as a number", 'cutoff 8abc 4 74 10'),
    (1, 'cutoff 8 4 abc 10', "Cannot read 'abc' as a number", 'cutoff 8 4 abc 10'),
    (2, 'n_max -5 4', 'n_max_radial should be between 0 and 149, got -5', 'n_max -5 4'),
    (2, 'n_max 4 17', 'n_max_angular should be between 0 and 16, got 17', 'n_max 4 17'),
    (2, 'n_max 65 16', 'give 151 descriptor components', 'l_max 4 2 0'),
    (2, 'basis_size 4 4', 'This line should start with n_max', 'basis_size 4 4'),
    (3, 'basis_size 17 8', 'basis_size_radial should be between 0 and 16', 'basis_size 17 8'),
    (3, 'basis_size 8 17', 'basis_size_angular should be between 0 and 16', 'basis_size 8 17'),
    (4, 'l_max 9 2 0', 'l_max_3body should be between 0 and 8, got 9', 'l_max 9 2 0'),
    (4, 'l_max 4 2 0 0 0 0 0 1', 'This line should be l_max', 'l_max 4 2 0 0 0 0 0 1'),
    (5, 'ANN 301 0', 'The number of neurons should be between 1 and 300, got 301', 'ANN 301 0'),
    (5, 'ANN 0 0', 'The number of neurons should be between 1 and 300, got 0', 'ANN 0 0'),
    (5, 'ANN 30 abc', "Cannot read 'abc' as an integer", 'ANN 30 abc'),
    (10, ' -1.0e-02 2.0e-02', 'Each line of the network parameters', '-1.0e-02 2.0e-02'),
    (10, ' -1.0e-02x', 'Each line of the network parameters', '-1.0e-02x'),
])
def test_invalid_header_value_raises(tmp_path, index, line, rule, quoted):
    """The backend must reject a value that is malformed or that its fixed arrays cannot hold."""
    p = _write_model_with_header_line(tmp_path, index, line)
    with pytest.raises(RuntimeError) as e:
        get_descriptors(bulk('PbTe', crystalstructure='rocksalt', a=6.0),
                        model_filename=str(p))
    assert rule in str(e.value)
    assert quoted in str(e.value)


@pytest.mark.parametrize('line, rule', [
    ('zbl 1.5 0.75', '0 <= rc_inner < rc_outer'),
    ('zbl -0.75 1.5', '0 <= rc_inner < rc_outer'),
    ('zbl 0.75 1.5 0', 'The ZBL factor should be positive'),
    ('zbl 0.75 1.5 -0.7', 'The ZBL factor should be positive'),
    ('zbl 0.75 1.5 nan', "Cannot read 'nan' as a number"),
])
def test_invalid_zbl_line_raises(tmp_path, line, rule):
    """The ZBL cutoffs must satisfy 0 <= rc_inner < rc_outer, and the factor must be positive."""
    p = _write_model_with_header_line(
        tmp_path, 1, line, model='nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt')
    with pytest.raises(RuntimeError) as e:
        get_descriptors(bulk('PbTe', crystalstructure='rocksalt', a=6.0),
                        model_filename=str(p))
    assert rule in str(e.value)


@pytest.mark.parametrize('header_lines', [
    ['nep4_charge3 3 Ba Ti O'],
    ['nep4_zbl_charge3 3 Ba Ti O', 'zbl 1 2'],
])
def test_charge_mode_3_raises(tmp_path, header_lines):
    """GPUMD does not support charge mode 3, which both the backend and the Python reader of
    the header refuse."""
    lines = Path('tests/nep_models/nep_cm1.txt').read_text().split('\n')
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(header_lines + lines[1:]))
    positions = [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
    structure = Atoms('BaTiO3', scaled_positions=positions, pbc=True, cell=3 * [3.9])
    token = header_lines[0].split()[0]
    with pytest.raises(RuntimeError, match=f'{token} is an unsupported NEP model'):
        _nepy.NEPY(str(p), len(structure), structure.cell.flatten().tolist(),
                   structure.get_chemical_symbols(), structure.positions.T.flatten().tolist(),
                   structure.get_masses().tolist())
    with pytest.raises(ValueError, match=f'{token} is an unsupported NEP model'):
        get_descriptors(structure, model_filename=str(p))
    with pytest.raises(ValueError, match=f'{token} is an unsupported NEP model'):
        CPUNEP(str(p), atoms=structure)


@pytest.mark.parametrize('model, index, line', [
    ('nep4_PbTe.txt', 1, 'cutoff 8 4 74.0 10.0'),
    ('nep4_PbTe.txt', 1, 'cutoff 8 8 74 10'),
    ('nep4_PbTe.txt', 1, 'cutoff 100 4 74 10'),
    ('nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt', 1, 'zbl 0 1.5'),
    ('nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt', 1, 'zbl 0.75 1.5 0.7'),
])
def test_valid_header_variant_is_accepted(tmp_path, model, index, line):
    """Header values at the limits of the checks, and neighbor counts written as floats, load.

    The pair sits in a cell large enough to keep the neighbor count of a 100 Å cutoff small.
    """
    p = _write_model_with_header_line(tmp_path, index, line, model=model)
    pair = Atoms('TePb', positions=[(0, 0, 0), (0, 0, 3)], cell=[300, 300, 300], pbc=True)
    descriptors = get_descriptors(pair, model_filename=str(p))
    assert np.all(np.isfinite(descriptors))


def _write_generated_model(path, types, n_max, basis_size, l_max, neurons, flexible_zbl=False):
    """Writes a model whose parameter block holds exactly the values its header describes."""
    num_L = l_max[0] + sum(1 for flag in l_max[1:] if flag)
    dim = (n_max[0] + 1) + (n_max[1] + 1) * num_L
    count = (dim + 2) * neurons * len(types) + 1
    count += len(types) ** 2 * (
        (n_max[0] + 1) * (basis_size[0] + 1) + (n_max[1] + 1) * (basis_size[1] + 1))
    header = [f'nep4{"_zbl" if flexible_zbl else ""} {len(types)} {" ".join(types)}']
    if flexible_zbl:
        header.append('zbl 0 0')
    header += [
        'cutoff 5 4 100 50',
        f'n_max {n_max[0]} {n_max[1]}',
        f'basis_size {basis_size[0]} {basis_size[1]}',
        'l_max ' + ' '.join(str(value) for value in l_max),
        f'ANN {neurons} 0',
    ]
    values = np.random.default_rng(42).uniform(-0.1, 0.1, count)
    rows = [f'{value:.7e}' for value in values] + ['1.0'] * dim
    if flexible_zbl:
        rows += ['1.0'] * (10 * len(types) * (len(types) + 1) // 2)
    path.write_text('\n'.join(header + rows) + '\n')
    return str(path)


_MANY_TYPES = ['Te', 'Pb'] + [s for s in chemical_symbols[1:95] if s not in ('Te', 'Pb')]


@pytest.mark.parametrize('types, n_max, basis_size, l_max, neurons, flexible_zbl', [
    # 150 descriptor components, 135 of them angular
    (['Te', 'Pb'], (14, 14), (16, 16), (8, 2, 0), 120, False),
    # every higher-body term at the largest l_max, 126 angular components for n_max_angular 8
    (['Te', 'Pb'], (12, 8), (16, 16), (8, 2, 1, 1, 1, 1, 1), 120, False),
    (['Te', 'Pb'], (4, 16), (8, 8), (4, 1, 0), 10, False),
    (['Te', 'Pb'], (4, 4), (8, 8), (8, 0, 0), 10, False),
    (['Te', 'Pb'], (4, 4), (8, 8), (4, 2, 0), 300, False),
    (_MANY_TYPES[:94], (2, 2), (2, 2), (4, 0, 0), 1, False),
    (_MANY_TYPES[:10], (2, 2), (2, 2), (4, 0, 0), 2, True),
])
def test_model_at_the_limits_is_accepted(
        tmp_path, types, n_max, basis_size, l_max, neurons, flexible_zbl):
    """A model at the size limits of the fixed arrays loads and evaluates."""
    p = _write_generated_model(
        tmp_path / 'nep.txt', types, n_max, basis_size, l_max, neurons, flexible_zbl)
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    descriptors = get_descriptors(structure, model_filename=p)
    assert np.all(np.isfinite(descriptors))
    latent_space = get_latent_space(structure, model_filename=p)
    assert latent_space.shape == (len(structure), neurons)
    np.testing.assert_allclose(latent_space, latent_space_reference(structure, p),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize('types, n_max, l_max, flexible_zbl, rule', [
    (['Te', 'Pb'], (15, 14), (8, 2, 0), False, 'give 151 descriptor components'),
    (['Te', 'Pb'], (0, 16), (8, 0, 0), False,
     '137 descriptor components, 136 of them angular'),
    (_MANY_TYPES[:11], (2, 2), (4, 0, 0), True,
     'The number of types with flexible ZBL should be between 1 and 10, got 11'),
])
def test_model_beyond_the_limits_raises(tmp_path, types, n_max, l_max, flexible_zbl, rule):
    """One step past a size limit overruns a fixed array and must raise."""
    p = _write_generated_model(tmp_path / 'nep.txt', types, n_max, (2, 2), l_max, 2, flexible_zbl)
    with pytest.raises(RuntimeError, match=re.escape(rule)):
        get_descriptors(bulk('PbTe', crystalstructure='rocksalt', a=6.0), model_filename=p)


def test_zbl_energy_does_not_depend_on_the_number_of_descriptor_components(tmp_path):
    """The scalers of 150 descriptor components fit into their array, which would otherwise
    overrun into the atomic numbers that ZBL reads."""
    pair = Atoms('TePb', positions=[(0, 0, 0), (0, 0, 1.2)], cell=[30, 30, 30], pbc=True)

    def get_zbl_energy(name, n_max, l_max):
        energies = []
        for zbl in (False, True):
            path = tmp_path / f'{name}_{zbl}.txt'
            _write_generated_model(path, ['Te', 'Pb'], n_max, (2, 2), l_max, 2)
            if zbl:
                path.write_text(path.read_text().replace('nep4 2 Te Pb',
                                                         'nep4_zbl 2 Te Pb\nzbl 1 2'))
            pair.calc = CPUNEP(str(path))
            energies.append(pair.get_potential_energy())
        return energies[1] - energies[0]

    energy = get_zbl_energy('small', (4, 4), (4, 2, 0))
    assert energy > 100
    # 150 descriptor components, 135 of them angular
    assert np.isclose(get_zbl_energy('large', (14, 14), (8, 2, 0)), energy, rtol=1e-10)


def test_header_describing_fewer_values_than_the_file_raises(tmp_path):
    """A header that undercounts the parameters must raise.

    With ANN 29 instead of ANN 30, the values would be read out of place and the last ones left
    unread.
    """
    p = _write_model_with_header_line(tmp_path, 5, 'ANN 29 0')
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    with pytest.raises(RuntimeError, match='holds more values than its header describes'):
        CPUNEP(str(p), atoms=structure)
    with pytest.raises(RuntimeError, match='holds more values than its header describes'):
        get_descriptors(structure, model_filename=str(p))


@pytest.mark.parametrize('filename, header, extra_lines, atoms', [
    ('nep4_PbTe.txt', None, ['1.0'], bulk('PbTe', crystalstructure='rocksalt', a=6.0)),
    ('nep4_polarizability_water.txt', 'nep4_dipole 2 O H', [], molecule('H2O', vacuum=5)),
])
def test_model_file_with_extra_values_raises(tmp_path, filename, header, extra_lines, atoms):
    """A model file holding more values than its header describes must raise.

    The second case is a polarizability model labeled as a dipole model, whose second network
    pass is then left over.
    """
    lines = Path(f'tests/nep_models/{filename}').read_text().rstrip('\n').split('\n')
    if header is not None:
        lines[0] = header
    p = tmp_path / 'nep.txt'
    p.write_text('\n'.join(lines + extra_lines) + '\n')
    with pytest.raises(RuntimeError, match='holds more values than its header describes'):
        CPUNEP(str(p), atoms=atoms)


def test_trailing_blank_lines_are_accepted_in_the_nep_module(tmp_path):
    """Blank lines after the last value are not values."""
    p = tmp_path / 'nep.txt'
    p.write_text(Path('tests/nep_models/nep4_PbTe.txt').read_text() + '\n  \n\n')
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    expected = get_descriptors(structure, model_filename='tests/nep_models/nep4_PbTe.txt')
    assert np.array_equal(get_descriptors(structure, model_filename=str(p)), expected)


def test_model_is_read_independent_of_the_numeric_locale():
    """A decimal-comma locale of the process must not change how the model is read."""
    structure = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    model = 'tests/nep_models/nep4_PbTe.txt'
    expected = get_descriptors(structure, model_filename=model)
    previous = locale.setlocale(locale.LC_NUMERIC)
    for name in ['de_DE.UTF-8', 'en_DK.utf8', 'sv_SE.UTF-8', 'fr_FR.UTF-8']:
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
            break
        except locale.Error:
            continue
    else:
        pytest.skip('no decimal-comma locale is installed')
    try:
        assert locale.localeconv()['decimal_point'] == ','
        assert np.array_equal(get_descriptors(structure, model_filename=model), expected)
    finally:
        locale.setlocale(locale.LC_NUMERIC, previous)


def test_get_potential_and_forces_no_cell():
    """Should raise error if no cell is supplied"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)
    atoms = Atoms('Pb', positions=[(0, 0, 0)])
    atoms.calc = calc
    with pytest.raises(ValueError) as e:
        atoms.get_potential_energy()
    assert 'Atoms must have a defined cell.' in str(e)


def _set_non_finite_value(structure: Atoms, quantity: str, value: float):
    """Sets the first component of the first position or cell vector to ``value``."""
    if quantity == 'positions':
        structure.positions[0, 0] = value
    else:
        cell = structure.cell.array.copy()
        cell[0, 0] = value
        structure.set_cell(cell)


_NON_FINITE_MESSAGES = {
    'positions': 'The positions must be finite',
    'cell': 'The cell must have a finite, positive volume',
}


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('quantity', ['positions', 'cell'])
def test_non_finite_structure_raises_after_evaluation(PbTeBulk, NEP4File, quantity, value):
    """A structure changed in place to a non-finite value is refused before the evaluation."""
    PbTeBulk.calc = CPUNEP(NEP4File)
    PbTeBulk.get_potential_energy()
    _set_non_finite_value(PbTeBulk, quantity, value)
    with pytest.raises(ValueError, match=_NON_FINITE_MESSAGES[quantity]):
        PbTeBulk.get_potential_energy()


@pytest.mark.parametrize('value', [np.nan, np.inf])
@pytest.mark.parametrize('quantity', ['positions', 'cell'])
def test_non_finite_structure_raises_on_setup(PbTeBulk, NEP4File, quantity, value):
    """A structure that is non-finite from the start is refused when NEPY is built."""
    _set_non_finite_value(PbTeBulk, quantity, value)
    with pytest.raises(ValueError, match=_NON_FINITE_MESSAGES[quantity]):
        CPUNEP(NEP4File, atoms=PbTeBulk)


# A cell of 4 Å takes the neighbor search over periodic images and one of 64 Å the binned search.
# Powers of two keep the fractional coordinates exact.
@pytest.mark.parametrize('cell_length', [4.0, 64.0])
@pytest.mark.parametrize('shift', [2.0**60, -2.0**60])
def test_large_coordinate_is_wrapped(NEP4File, cell_length, shift):
    """A coordinate many cell lengths away gives the energy of its image in the cell."""
    structure = Atoms('PbTe', positions=[(0, 0, 0), (0, 0, 2)], cell=cell_length * np.eye(3),
                      pbc=True)
    structure.calc = CPUNEP(NEP4File)
    expected = structure.get_potential_energy()
    structure.positions[1, 0] += shift
    assert structure.get_potential_energy() == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize('model_filename, symbols', [
    ('tests/nep_models/nep_cm1.txt', 'BaTiO3'),
    ('tests/nep_models/nep_cm2.txt', 'BaTiO3'),
    ('tests/nep_models/nep4_vdw_PbTe.txt', 'PbTePbTePb'),
])
def test_large_coordinate_is_wrapped_in_reciprocal_space(model_filename, symbols):
    """A coordinate many cell lengths away gives the energy of its image in the cell, also in the
    reciprocal-space sum."""
    # Offsets of multiples of 1/8 Å stay exact next to a shift of 2**40 Å.
    positions = [(0.125, 0.25, 0.375), (2, 2, 2), (0, 2, 2), (2, 0, 2), (2, 2, 0)]
    structure = Atoms(symbols, positions=positions, cell=4.0 * np.eye(3), pbc=True)
    structure.calc = CPUNEP(model_filename)
    expected = structure.get_potential_energy()
    structure.positions[0, 0] += 2.0**40
    assert structure.get_potential_energy() == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize('cell', [
    1e200 * np.eye(3),
    1e-200 * np.eye(3),
    [[4, 0, 0], [8, 0, 0], [0, 0, 4]],
    [[1e200, 0, 0], [0, 1e200, 0], [0, 0, 1e-250]],
])
def test_cell_without_finite_positive_volume_raises(PbTeBulk, NEP4File, cell):
    """A cell whose volume is zero or not representable, or with a face whose area is not, is
    refused."""
    PbTeBulk.set_cell(cell)
    with pytest.raises(ValueError, match='The cell must have a finite, positive volume'):
        CPUNEP(NEP4File, atoms=PbTeBulk)
    PbTeBulk.set_cell(4 * np.eye(3))
    PbTeBulk.calc = CPUNEP(NEP4File)
    PbTeBulk.get_potential_energy()
    PbTeBulk.set_cell(cell)
    with pytest.raises(ValueError, match='The cell must have a finite, positive volume'):
        PbTeBulk.get_potential_energy()


def _shift_atom_and_set_nan_cell(structure):
    structure.positions[0] += 0.3
    cell = structure.cell.array.copy()
    cell[0, 0] = np.nan
    structure.set_cell(cell)


def _shift_atom_and_set_coplanar_cell(structure):
    structure.positions[0] += 0.3
    cell = structure.cell.array.copy()
    cell[2] = cell[0] + cell[1]
    structure.set_cell(cell)


def _swap_species_and_set_nan_position(structure):
    structure.numbers[[0, 1]] = structure.numbers[[1, 0]]
    structure.positions[2, 0] = np.nan


@pytest.mark.parametrize('refused_change', [
    _shift_atom_and_set_nan_cell,
    _shift_atom_and_set_coplanar_cell,
    _swap_species_and_set_nan_position,
])
def test_restored_structure_after_refused_change(PbTeBulk, NEP4File, refused_change):
    """A structure restored after a refused change gives the energy of a new calculator."""
    structure = PbTeBulk.repeat(2)
    structure.rattle(0.05, seed=1)
    original = structure.copy()
    structure.calc = CPUNEP(NEP4File)
    structure.get_potential_energy()
    refused_change(structure)
    with pytest.raises(ValueError):
        structure.get_potential_energy()
    structure.numbers = original.numbers
    structure.positions = original.positions
    structure.set_cell(original.cell)
    original.calc = CPUNEP(NEP4File)
    assert structure.get_potential_energy() == pytest.approx(original.get_potential_energy(),
                                                             abs=1e-10)


def test_thin_cell_raises(PbTeBulk, NEP4File):
    """A cell too thin for the cutoff to search over its periodic images is refused."""
    PbTeBulk.set_cell(1e-4 * np.eye(3), scale_atoms=True)
    PbTeBulk.calc = CPUNEP(NEP4File)
    with pytest.raises(ValueError, match='The cell is too thin for the cutoff'):
        PbTeBulk.get_potential_energy()


def test_thin_cell_raises_for_number_of_atoms(NEP4File):
    """A cell is refused when its periodic images times the number of atoms exceed an int."""
    # The radial cutoff of 8 Å gives 1100 images per direction, 1.33e9 in total, which an int
    # holds, while twice that number does not.
    structure = Atoms('PbTe', scaled_positions=[(0, 0, 0), (0.5, 0.5, 0.5)],
                      cell=16 / 1099.5 * np.eye(3), pbc=True)
    structure.calc = CPUNEP(NEP4File)
    with pytest.raises(ValueError, match='The cell is too thin for the cutoff'):
        structure.get_potential_energy()


@pytest.mark.parametrize('model_filename, get_gradient', [
    ('tests/nep_models/nep4_dipole_water.txt',
     lambda calculator: calculator.get_dipole_gradient(method='central difference')),
    ('tests/nep_models/nep4_dipole_water.txt',
     lambda calculator: calculator.get_dipole_gradient(
         method='second order central difference')),
    ('tests/nep_models/nep4_polarizability_water.txt',
     lambda calculator: calculator.get_polarizability_gradient()),
])
def test_gradient_after_refused_cell(model_filename, get_gradient):
    """A gradient refused for a thin cell leaves the positions of NEPY unchanged."""
    structure = read('tests/example_files/dipole/test.xyz')
    cell = structure.cell.copy()
    calculator = CPUNEP(model_filename)
    calculator.atoms = structure.copy()
    calculator.atoms.set_cell(1e-4 * np.eye(3), scale_atoms=False)
    with pytest.raises(ValueError, match='The cell is too thin for the cutoff'):
        get_gradient(calculator)
    calculator.atoms.set_cell(cell, scale_atoms=False)
    reference = CPUNEP(model_filename)
    reference.atoms = structure.copy()
    np.testing.assert_allclose(get_gradient(calculator), get_gradient(reference),
                               atol=1e-10, rtol=0)


def test_get_potential_and_forces_no_potential():
    """Tries to get potentials and forces without specifying potential"""
    with pytest.raises(FileNotFoundError) as e:
        CPUNEP('nep.txt')
    assert 'nep.txt does not exist.' in str(e)


@pytest.mark.parametrize('version_token', ['nep3', 'nep5'])
def test_cpunep_rejects_unsupported_version(tmp_path, version_token):
    """CPUNEP must reject a NEP3 or NEP5 model before it ever reaches the C++ backend."""
    p = tmp_path / 'nep.txt'
    rows = [
        f'{version_token} 2 C H',
        'cutoff 8 4 12 12',
        'n_max 8 6',
        'basis_size 12 12',
        'l_max 4 2 0',
        'ANN 50 0',
    ]
    p.write_text('\n'.join(rows))
    with pytest.raises(ValueError, match='Unsupported NEP version'):
        CPUNEP(str(p))


def test_get_potential_and_forces_no_atoms():
    """Tries to get potential and forces without specifying atoms"""
    nep4 = 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    calc = CPUNEP(nep4)
    with pytest.raises(ValueError) as e:
        calc.calculate()
    assert 'Atoms must be defined when calculating properties.' in str(e)


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep4_v3.9.5_PbTe.txt',
        'tests/nep_models/nep4_v3.9.5_PbTe_typewise_cutoffs_zbl.txt',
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


VDW_MODEL = 'tests/nep_models/nep4_vdw_PbTe.txt'


def test_vdw_model_exposes_the_base_properties():
    """A vdW model predicts energies, forces and stresses, and no charge related property."""
    calc = CPUNEP(VDW_MODEL)
    assert calc.model_type == 'potential'
    assert calc.nep_version == 4
    assert set(calc.implemented_properties) == set(CPUNEP.base_implemented_properties)


# The reference values are the prediction of the `nep` executable of GPUMD 2c93346f for
# _rattled_PbTe(lattice_constant), quoted to six significant digits. They are regenerated by
#     batch_predict_properties([_rattled_PbTe(lattice_constant)], model, command=<nep>)
# followed by the conversion of the stress to a virial per atom that the test applies. Only
# the first three atoms of the force array are pinned, which is enough to fail on any of the
# mutations that matter.
# The values need GPUMD at 4cfb1594 or later, where the dispersion sum includes k = 0 and
# leaves out the r = 0 self interaction.
_VDW_REFERENCE = {
    'uniform': dict(
        model='tests/nep_models/nep4_vdw_PbTe.txt',
        lattice_constant=6.0,
        energy_per_atom=-4.00855,
        energy_atol=1e-5,
        forces=[[-0.00489288, -0.0271952, -0.0396536],
                [-0.0170903, 0.00649256, 0.04696],
                [-0.0731527, 0.0572978, 0.0339918]],
        virial_per_atom=[-1.27592, -1.29807, -1.27612,
                         -0.00582032, -0.00260643, -0.0048284],
        force_atol=2e-6,
        virial_atol=1e-5,
    ),
    'typewise': dict(
        model='tests/nep_models/nep4_vdw_PbTe_typewise.txt',
        lattice_constant=6.0,
        energy_per_atom=-3.97035,
        energy_atol=1e-5,
        forces=[[-0.00322381, 0.000385366, -0.0417104],
                [-0.00741144, 0.000572232, 0.00158545],
                [-0.0505162, 0.0530807, 0.00106587]],
        virial_per_atom=[-0.993135, -0.99096, -0.997856,
                         0.000612136, -0.00322168, -0.00321164],
        force_atol=2e-6,
        virial_atol=2e-6,
    ),
    'zbl': dict(
        model='tests/nep_models/nep4_zbl_vdw_PbTe.txt',
        lattice_constant=3.6,
        energy_per_atom=2.86232,
        energy_atol=1e-4,
        forces=[[-55.5166, 20.2935, -18.0262],
                [54.4557, 50.7796, -39.7465],
                [7.05009, 33.401, 1.98584]],
        virial_per_atom=[51.4528, 47.5011, 59.0615, 2.4748, 3.64827, 6.42613],
        force_atol=1.5e-3,
        virial_atol=5e-4,
    ),
}


def _rattled_PbTe(lattice_constant):
    atoms = bulk('PbTe', crystalstructure='rocksalt', a=lattice_constant) * (2, 2, 2)
    atoms.rattle(0.1, seed=7)
    return atoms


@pytest.mark.parametrize('case', list(_VDW_REFERENCE))
def test_vdw_reproduces_nep_prediction(case):
    """CPUNEP must reproduce what the nep executable predicts for a vdW model.

    The three cases cover a uniform cutoff line, a per-type cutoff line, and ZBL repulsion.
    The per-type case is the one that distinguishes the per-pair cutoff the model is defined
    with from the largest cutoff in the file; evaluating it with the latter shifts the energy
    by 8e-3 eV/atom, which no finite-difference check would notice, since the forces stay
    consistent with the energy it then computes. The ZBL case is run on a compressed cell so
    that pairs fall between the inner and outer ZBL cutoffs, where the ZBL term is switched
    on gradually and both terms contribute.

    GPUMD evaluates the model in single precision, so each case carries its own absolute
    tolerance. Cancellation sets the error floor for the whole structure rather than for
    each component, so the small components of the ZBL case, whose forces run to 250 eV/A,
    deviate as much as the large ones. The tolerances sit a factor of three to ten above the
    largest deviation observed.
    """
    reference = _VDW_REFERENCE[case]
    atoms = _rattled_PbTe(reference['lattice_constant'])
    atoms.calc = CPUNEP(reference['model'])

    virial_per_atom = -atoms.get_stress() * atoms.get_volume() / len(atoms)
    assert np.isclose(atoms.get_potential_energy() / len(atoms), reference['energy_per_atom'],
                      rtol=0, atol=reference['energy_atol'])
    np.testing.assert_allclose(atoms.get_forces()[:3], reference['forces'],
                               rtol=0, atol=reference['force_atol'])
    np.testing.assert_allclose(virial_per_atom, reference['virial_per_atom'],
                               rtol=0, atol=reference['virial_atol'])


def test_vdw_uses_the_per_pair_cutoff(tmp_path):
    """A model with per-type cutoffs must be evaluated with the per-pair average.

    Rewriting the cutoff line to carry only the two global values changes the model, so the
    energy has to change with it. This pins the mechanism without depending on reference
    values, and it fails if the evaluation falls back on the largest cutoff in the file.
    """
    typewise = 'tests/nep_models/nep4_vdw_PbTe_typewise.txt'
    lines = Path(typewise).read_text().split('\n')
    assert lines[1].split() == ['cutoff', '7', '5', '5.5', '4', '32', '18']
    lines[1] = 'cutoff 7 5 32 18'
    uniform = tmp_path / 'nep.txt'
    uniform.write_text('\n'.join(lines))

    atoms = _rattled_PbTe(6.0)
    atoms.calc = CPUNEP(typewise)
    energy_typewise = atoms.get_potential_energy()
    atoms.calc = CPUNEP(str(uniform))
    energy_uniform = atoms.get_potential_energy()

    assert abs(energy_typewise - energy_uniform) > 1e-3


def test_reciprocal_sum_agrees_with_an_independent_sum(tmp_path):
    """The reciprocal sum of a qNEP model must equal an Ewald sum evaluated here.

    The descriptor weights of the model are zero and the energy output is switched off, so
    the charges are constant per species and the energy is the reciprocal sum alone, which
    charge mode 2 evaluates for a periodic structure. The wave vectors and their weights
    depend on two pi, which the dispersion sum shares, and the comparison resolves a relative
    error of 1e-12.
    """
    model = read_model('tests/nep_models/nep_cm2.txt')
    charges = {'Ba': 2.0, 'Ti': 4.0, 'O': -2.0}
    n_neuron = model.n_neuron
    for symbol in model.types:
        parameters = model.ann_parameters[symbol]
        parameters['w0'] = np.zeros_like(parameters['w0'])
        parameters['b0'] = -np.ones_like(parameters['b0'])
        parameters['w1'] = np.zeros_like(parameters['w1'])
        parameters['w1_charge'] = np.full(n_neuron, charges[symbol] / (n_neuron * np.tanh(1)))
    model.ann_parameters['b1'] = 0.0
    filename = str(tmp_path / 'nep.txt')
    model.write(filename)

    atoms = Atoms('BaTiO3', cell=4.0 * np.eye(3), pbc=True,
                  scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0],
                                    [0.5, 0, 0.5], [0, 0.5, 0.5]]) * (2, 2, 2)
    atoms.rattle(0.1, seed=3)
    atoms.set_cell(atoms.cell.array @ [[1, 0.05, 0], [0, 1, 0.03], [0.02, 0, 1]],
                   scale_atoms=True)
    atoms.calc = CPUNEP(filename)
    # nep.txt holds eight significant digits, so the sum takes the charges of the model.
    q = atoms.get_charges()
    np.testing.assert_allclose(q, [charges[symbol] for symbol in atoms.get_chemical_symbols()],
                               rtol=0, atol=1e-7)

    # Wave vectors with |k| < 2 pi alpha in one half of reciprocal space, each weighted by
    # 4 pi exp(-k^2 / 4 alpha^2) / (V k^2), which includes the omitted half.
    alpha = np.pi / model.radial_cutoff
    reciprocal_cell = 2 * np.pi * np.linalg.inv(atoms.cell.array).T
    n = np.arange(-10, 11)
    indices = np.stack(np.meshgrid(n, n, n, indexing='ij'), axis=-1).reshape(-1, 3)
    first, second, third = indices.T
    in_half = (first > 0) | ((first == 0) & ((second > 0) | ((second == 0) & (third > 0))))
    indices = indices[in_half]
    k_vectors = indices @ reciprocal_cell
    k_squared = np.sum(k_vectors ** 2, axis=1)
    within = k_squared < (2 * np.pi * alpha) ** 2
    k_vectors, k_squared = k_vectors[within], k_squared[within]
    weights = (4 * np.pi / (atoms.get_volume() * k_squared)
               * np.exp(-k_squared / (4 * alpha ** 2)))
    structure_factors = np.exp(-1j * atoms.positions @ k_vectors.T).T @ q
    expected = 14.399645 * np.sum(weights * np.abs(structure_factors) ** 2)
    assert np.isclose(atoms.get_potential_energy(), expected, rtol=1e-12, atol=0)


def _model_with_header(tmp_path, token):
    """Writes a copy of the vdW fixture whose first token is replaced.
    A token naming ZBL starts from the ZBL fixture, which carries the ``zbl`` line."""
    p = tmp_path / 'nep.txt'
    source = 'tests/nep_models/nep4_zbl_vdw_PbTe.txt' if '_zbl' in token else VDW_MODEL
    lines = Path(source).read_text().split('\n')
    lines[0] = ' '.join([token] + lines[0].split()[1:])
    p.write_text('\n'.join(lines))
    return str(p)


_UNSUPPORTED_MODEL_KINDS = [
    ('nep4_charge_vdw', ValueError, 'Combined charge and van der Waals'),
    ('nep4_zbl_charge_vdw', ValueError, 'Combined charge and van der Waals'),
]


@pytest.mark.parametrize('token, exception, message', _UNSUPPORTED_MODEL_KINDS)
def test_unsupported_model_kinds_are_rejected(tmp_path, token, exception, message):
    """Every model kind the backend does not implement has to raise with a message.

    A combined charge and vdW model is refused in Python, which names the kind of model.
    GPUMD writes both of these headers today.
    """
    model = _model_with_header(tmp_path, token)
    atoms = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    with pytest.raises(exception, match=message):
        atoms.calc = CPUNEP(model)
        atoms.get_potential_energy()


@pytest.mark.parametrize('model_filename', [VDW_MODEL, 'tests/nep_models/nep4_PbTe.txt'])
@pytest.mark.parametrize('first_line', ['3 Pb Te', '1 Pb Te'])
def test_species_count_must_match_the_symbols(tmp_path, model_filename, first_line):
    """The backend has to name a species count that disagrees with the symbols."""
    p = tmp_path / 'nep.txt'
    lines = Path(model_filename).read_text().split('\n')
    lines[0] = ' '.join([lines[0].split()[0], first_line])
    p.write_text('\n'.join(lines))
    atoms = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    atoms.calc = CPUNEP(str(p))
    with pytest.raises(RuntimeError, match='atom symbols'):
        atoms.get_potential_energy()


@pytest.mark.parametrize('token, exception, message', _UNSUPPORTED_MODEL_KINDS)
def test_unsupported_model_kinds_are_rejected_by_the_nep_module(
        tmp_path, token, exception, message, PbTeBulk):
    """The nep module builds the backend through its own path, which needs the same check."""
    from calorine.nep import get_descriptors

    model = _model_with_header(tmp_path, token)
    with pytest.raises(exception, match=message):
        get_descriptors(PbTeBulk, model_filename=model)


def test_vdw_unsupported_element_is_rejected_by_the_nep_module(tmp_path, PbTeBulk):
    """The element check has to hold on the nep module path as well as on the calculator one."""
    from calorine.nep import get_descriptors

    p = tmp_path / 'nep.txt'
    lines = Path(VDW_MODEL).read_text().split('\n')
    lines[0] = lines[0].replace('nep4_vdw 2 Pb Te', 'nep4_vdw 2 Am Te')
    p.write_text('\n'.join(lines))
    with pytest.raises(RuntimeError, match='elements from H to Pu'):
        get_descriptors(PbTeBulk, model_filename=str(p))


def test_vdw_unsupported_element_is_rejected(tmp_path):
    """The free-atom C6 table covers H to Pu.

    A symbol outside that range has to be named. An unmatched symbol leaves the atomic number
    at the index of hydrogen inside the backend, so without this check the model would be
    evaluated with the reference value of hydrogen and report success.
    """
    p = tmp_path / 'nep.txt'
    lines = Path(VDW_MODEL).read_text().split('\n')
    lines[0] = lines[0].replace('nep4_vdw 2 Pb Te', 'nep4_vdw 2 Am Te')
    p.write_text('\n'.join(lines))
    atoms = bulk('PbTe', crystalstructure='rocksalt', a=6.0)
    atoms.set_chemical_symbols(['Am', 'Te'])
    atoms.calc = CPUNEP(str(p))
    with pytest.raises(RuntimeError, match='elements from H to Pu'):
        atoms.get_potential_energy()


@pytest.mark.parametrize('nep_file', [
    'tests/nep_models/nep_cm1.txt',
    'tests/nep_models/nep_cm2.txt',
])
def test_qnep_reuse_after_cell_shrink(nep_file):
    """Shrinking the cell of an attached structure must not leave the reciprocal-space sum
    running on the k points of the larger cell.

    The number of k points falls with the volume. Reusing the calculator through an in-place
    cell change is what exercises it, since assigning the calculator again rebuilds the
    backend and hides the difference.
    """
    scaled_positions = [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
    atoms = Atoms('BaTiO3', scaled_positions=scaled_positions, pbc=True, cell=3 * [9.0])
    atoms.calc = CPUNEP(nep_file)
    atoms.get_potential_energy()

    atoms.set_cell(3 * [3.9], scale_atoms=True)
    energy_reused = atoms.get_potential_energy()
    forces_reused = atoms.get_forces()

    fresh = atoms.copy()
    fresh.calc = CPUNEP(nep_file)
    assert np.isclose(energy_reused, fresh.get_potential_energy(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(forces_reused, fresh.get_forces(), atol=1e-12, rtol=0)


def test_vdw_forces_agree_with_finite_differences(PbTeBulk):
    """Analytic forces from CPUNEP must match central-difference numerical forces for a vdW
    model, which covers the chain rule from the dispersion energy back through C6 to the
    descriptor."""
    atoms = PbTeBulk
    atoms.positions[1] += [0.05, -0.03, 0.04]
    atoms.calc = CPUNEP(VDW_MODEL)
    forces_analytic = atoms.get_forces()

    delta = 1e-4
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
    np.testing.assert_allclose(forces_analytic, forces_numerical, atol=1e-6, rtol=0)


def test_vdw_stress_agrees_with_finite_differences(PbTeBulk):
    """The stress of a vdW model must be the strain derivative of its energy, which covers
    the reciprocal-space virial term."""
    atoms = PbTeBulk
    atoms.positions[1] += [0.05, -0.03, 0.04]
    atoms.calc = CPUNEP(VDW_MODEL)
    stress_analytic = atoms.get_stress()
    volume = atoms.get_volume()
    original_cell = atoms.cell.copy()
    scaled_positions = atoms.get_scaled_positions()

    delta = 1e-5
    voigt_pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    stress_numerical = np.zeros(6)
    for k, (a, b) in enumerate(voigt_pairs):
        energies = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[a, b] += sign * delta / 2
            strain[b, a] += sign * delta / 2
            atoms.set_cell(original_cell @ strain, scale_atoms=False)
            atoms.set_scaled_positions(scaled_positions)
            energies.append(atoms.get_potential_energy())
        stress_numerical[k] = (energies[0] - energies[1]) / (2 * delta * volume)

    atoms.set_cell(original_cell, scale_atoms=False)
    atoms.set_scaled_positions(scaled_positions)
    np.testing.assert_allclose(stress_analytic, stress_numerical, atol=1e-8, rtol=0)


def test_vdw_dispersion_reaches_beyond_the_cutoff():
    """The dispersion term is summed in reciprocal space, so it contributes even when every
    pair separation exceeds the cutoffs. A plain NEP model gives the same energy for both
    cells below, since neither leaves any neighbor inside its cutoff of 8 A, while the vdW
    model does not."""
    small = bulk('PbTe', crystalstructure='rocksalt', a=20)
    large = bulk('PbTe', crystalstructure='rocksalt', a=22)

    plain = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    small.calc = plain
    large.calc = plain
    assert np.isclose(small.get_potential_energy(), large.get_potential_energy(), atol=1e-12)

    vdw = CPUNEP(VDW_MODEL)
    small.calc = vdw
    large.calc = vdw
    assert abs(small.get_potential_energy() - large.get_potential_energy()) > 1e-4


@pytest.mark.parametrize(
    'nep_file',
    [
        'tests/nep_models/nep_cm1.txt',
        'tests/nep_models/nep_cm2.txt',
    ],
)
def test_qnep_results_independent_of_an_earlier_larger_cell(BTO, nep_file):
    """A qNEP model gives the same results for a cell whether or not the calculator
    evaluated a cell with more k-points before it."""
    small = BTO.repeat(2)
    small.rattle(0.02, seed=3)
    small.calc = CPUNEP(nep_file)

    large = small.copy()
    large.set_cell(1.25 * small.cell, scale_atoms=True)
    large.calc = CPUNEP(nep_file)
    large.get_potential_energy()
    large.set_cell(small.cell)
    large.positions = small.positions

    assert large.get_potential_energy() == small.get_potential_energy()
    np.testing.assert_array_equal(large.get_forces(), small.get_forces())
    np.testing.assert_array_equal(large.get_stress(), small.get_stress())


@pytest.mark.gpumd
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


@pytest.mark.gpumd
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
@pytest.mark.gpumd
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


@pytest.mark.gpumd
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
@pytest.mark.gpumd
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


def test_cpunep_readwrite_dict(NEP4CPUNEP):
    dict = NEP4CPUNEP.todict()
    assert dict['model_filename'] == 'tests/nep_models/nep4_v3.9.5_PbTe.txt'
    restored_calc = CPUNEP(**dict)
    all_keys = dict.keys()
    assert all(
        [getattr(restored_calc, key) == getattr(NEP4CPUNEP, key) for key in all_keys]
    )


def test_cpunep_tostr(NEP4CPUNEP):
    s = str(NEP4CPUNEP)
    assert 'tests/nep_models/nep4_v3.9.5_PbTe.txt' in s


def test_cpunep_readwrite_db(tmpdir, NEP4CPUNEP, PbTeBulk):
    PbTeBulk.calc = NEP4CPUNEP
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
        [getattr(atoms.calc, key) == getattr(NEP4CPUNEP, key) for key in all_keys]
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
        displacement=0.01, method='central difference', charge=1.0
    )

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


def test_get_dipole_gradient_invalid_potential(NEP4CPUNEP, PbTe):
    """Tries to get dipole gradient with a non-dipole model"""
    with pytest.raises(ValueError) as e:
        NEP4CPUNEP.atoms = PbTe
        NEP4CPUNEP.get_dipole_gradient()
    assert 'Dipole gradients are only defined for dipole NEP models.' in str(e)


# --- get_polarizability ---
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


def test_get_polarizability_invalid_potential(NEP4CPUNEP, PbTe):
    """Tries to get dipole gradient with a non-polarizability model"""
    with pytest.raises(ValueError) as e:
        NEP4CPUNEP.atoms = PbTe
        NEP4CPUNEP.get_polarizability()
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


def test_get_polarizability_gradient_invalid_potential(NEP4CPUNEP, PbTe):
    """Tries to get polarizability gradient with a non-polarizability model"""
    with pytest.raises(ValueError) as e:
        NEP4CPUNEP.atoms = PbTe
        NEP4CPUNEP.get_polarizability_gradient()
    assert (
        'Polarizability gradients are only defined for polarizability NEP models.'
        in str(e)
    )


def test_get_polarizability_gradient_invalid_displacement(
    PolarizabilityNEP4CPUNEP, PbTe
):
    """Tries to get polarizability gradient with an invalid displacement"""
    with pytest.raises(ValueError) as e:
        PolarizabilityNEP4CPUNEP.atoms = PbTe
        PolarizabilityNEP4CPUNEP.get_polarizability_gradient(displacement=-0.01)
    assert 'displacement must be > 0 Å' in str(e)


# --- get_descriptors ---
@pytest.mark.parametrize(
    'file_fixture,structure_fixture',
    [
        ('PolarizabilityFileNEP4', 'H2O'),
        ('NEP4File', 'PbTe'),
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


def test_get_descriptors_move_atoms(PbTe, NEP4File):
    calc = CPUNEP(NEP4File)
    PbTe.calc = calc

    # move one of the atoms
    before = calc.get_descriptors()
    r = PbTe.positions
    r[0] += 0.2
    PbTe.positions = r
    after = calc.get_descriptors()
    assert not np.allclose(before, after)


def test_get_descriptors_no_atoms(PbTe, NEP4File):
    calc = CPUNEP(NEP4File)
    with pytest.raises(ValueError) as e:
        calc.get_descriptors()
    assert 'Atoms must be defined when calculating properties.' in str(e)


# --- meta data ---
@pytest.mark.parametrize(
    'nep_file,version,species',
    [
        ('./tests/nep_models/nep4_v3.9.5_PbTe.txt', 4, ['Pb', 'Te']),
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
        ('./tests/nep_models/nep4_v3.8_CH_zbl.txt', 'PbTe', True),
        ('./tests/nep_models/nep4_v3.9.5_PbTe.txt', 'C', True),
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


def test_get_charges_invalid_potential(NEP4CPUNEP, PbTeBulk):
    """Raises a ValueError if the model is not a charge model."""
    NEP4CPUNEP.atoms = PbTeBulk
    with pytest.raises(PropertyNotImplementedError) as e:
        NEP4CPUNEP.get_charges()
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


def test_get_born_effective_charges_invalid_potential(NEP4CPUNEP, PbTeBulk):
    """Raises a ValueError if the model is not a charge model."""
    NEP4CPUNEP.atoms = PbTeBulk
    with pytest.raises(ValueError) as e:
        NEP4CPUNEP.get_born_effective_charges()
    assert (
        'This model does not support the calculation of Born effective charges.'
        in str(e)
    )


def _write_qnep_with_q_112(directory):
    """Write qnep_BTO with a q_112 term carrying nonzero weights, and the same model with a
    q_1111 term of zero weights added, which precedes q_112 in the descriptor."""
    model = read_model('tests/nep_models/qnep_BTO.txt').set_restart_sigma()
    model = model.augment(has_q_112=True)
    untrained = np.all(np.isnan(model.restart_parameters['ann_sigma']['Ba']['w0']), axis=0)
    rng = np.random.default_rng(0)
    for s in model.types:
        model.ann_parameters[s]['w0'][:, untrained] = 0.3 * rng.standard_normal(
            (model.n_neuron, np.count_nonzero(untrained)))
    model.write(f'{directory}/q_112.txt')
    model.augment(l_max_5b=1).write(f'{directory}/q_1111_q_112.txt')
    return f'{directory}/q_112.txt', f'{directory}/q_1111_q_112.txt'


def test_get_born_effective_charges_with_higher_body_terms(BTO, tmp_path):
    """A descriptor term with zero weights leaves the Born effective charges unchanged."""
    q_112_file, q_1111_q_112_file = _write_qnep_with_q_112(tmp_path)
    structure = BTO.repeat(2)
    structure.rattle(0.1, seed=7)
    structure.calc = CPUNEP('tests/nep_models/qnep_BTO.txt')
    bec_without_q_112 = structure.calc.get_born_effective_charges()
    structure.calc = CPUNEP(q_112_file)
    bec = structure.calc.get_born_effective_charges()
    # The q_112 term changes the Born effective charges by up to 18e.
    assert np.abs(bec - bec_without_q_112).max() > 1
    structure.calc = CPUNEP(q_1111_q_112_file)
    np.testing.assert_allclose(structure.calc.get_born_effective_charges(), bec, atol=1e-12)


@pytest.mark.gpumd
def test_CPUNEP_GPUNEP_equivalent_born_effective_charges_with_higher_body_terms(BTO, tmp_path):
    """CPUNEP and GPUNEP agree on the Born effective charges of a qNEP model with a q_112
    term.

    The largest disagreement measured here is 1.0e-4 for charges of up to 18e, which comes from
    the single precision of GPUMD.
    """
    q_112_file, _ = _write_qnep_with_q_112(tmp_path)
    structure = BTO.repeat(2)
    structure.rattle(0.1, seed=7)
    structure.calc = CPUNEP(q_112_file)
    bec_cpu = structure.calc.get_born_effective_charges()
    structure.calc = GPUNEP(q_112_file, directory=str(tmp_path / 'gpumd'))
    bec_gpu = structure.calc.get_born_effective_charges()
    np.testing.assert_allclose(bec_gpu, bec_cpu, atol=5e-4)


# --- reuse of a calculator across structures ---
@pytest.fixture
def PbTeSmall():
    return bulk('PbTe', crystalstructure='rocksalt', a=6.0)


@pytest.fixture
def PbTeLarge(PbTeSmall):
    return PbTeSmall * (2, 2, 2)


@pytest.mark.parametrize('order', ['growing', 'shrinking'])
def test_reuse_calculator_across_sizes_descriptors(
    NEP4File, PbTeSmall, PbTeLarge, order
):
    """Descriptors must describe the structure that is passed in, whatever
    structure the calculator saw first."""
    structures = [PbTeSmall, PbTeLarge]
    if order == 'shrinking':
        structures = structures[::-1]

    calc = CPUNEP(NEP4File)
    for structure in structures:
        descriptors = calc.get_descriptors(structure)
        expected = get_descriptors(structure, NEP4File)
        assert descriptors.shape == (len(structure), expected.shape[1])
        assert np.allclose(descriptors, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('order', ['growing', 'shrinking'])
def test_reuse_calculator_across_sizes_energy_forces_stress(
    NEP4File, PbTeSmall, PbTeLarge, order
):
    """Energy, forces and stress must match a freshly created calculator."""
    structures = [PbTeSmall, PbTeLarge]
    if order == 'shrinking':
        structures = structures[::-1]

    calc = CPUNEP(NEP4File)
    for structure in structures:
        reference = CPUNEP(NEP4File)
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


def test_reuse_calculator_same_size_different_species(NEP4File):
    """Species and masses must be updated when the number of atoms is unchanged."""
    TePb = Atoms('TePb', positions=[(0, 0, 0), (0, 0, 1.1)], cell=vacuum_cell)
    Pb2 = Atoms('Pb2', positions=[(0, 0, 0), (0, 0, 1.1)], cell=vacuum_cell)

    calc = CPUNEP(NEP4File)
    for structure in (TePb, Pb2):
        reference = CPUNEP(NEP4File)
        assert np.isclose(
            calc.get_potential_energy(structure),
            reference.get_potential_energy(structure),
            atol=1e-12,
            rtol=0,
        )


def test_results_not_reused_across_structures(NEP4File, PbTeSmall):
    """Cached results must not survive a change of structure."""
    displaced = PbTeSmall.copy()
    displaced.positions[0] += 0.3

    calc = CPUNEP(NEP4File)
    energy_first = calc.get_potential_energy(PbTeSmall)
    calc.get_descriptors(displaced)
    energy_second = calc.get_potential_energy(displaced)

    expected = CPUNEP(NEP4File).get_potential_energy(displaced)
    assert np.isclose(energy_second, expected, atol=1e-12, rtol=0)
    assert not np.isclose(energy_second, energy_first)


def test_nepy_reused_when_structure_unchanged(NEP4File, PbTeSmall):
    """The backend must not be rebuilt when nothing has changed."""
    calc = CPUNEP(NEP4File)
    calc.get_descriptors(PbTeSmall)
    nepy = calc.nepy
    calc.get_descriptors(PbTeSmall)
    assert calc.nepy is nepy


def test_nepy_rebuilt_when_number_of_atoms_changes(NEP4File, PbTeSmall, PbTeLarge):
    """The backend must be rebuilt when the number of atoms changes."""
    calc = CPUNEP(NEP4File)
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
def test_invalid_species_through_atoms_argument(NEP4File, PbTeBulk, C, entry_point):
    """Passing an unsupported structure must raise rather than end the process."""
    calc = CPUNEP(NEP4File)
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
def make_nepy(NEP4File):
    """Creates a NEPY object for a two-atom PbTe structure."""
    cell = [6.0, 0, 0, 0, 6.0, 0, 0, 0, 6.0]
    positions = [0.0, 1.5, 0.0, 0.0, 0.0, 0.0]  # [x1, x2, y1, y2, z1, z2]
    return _nepy.NEPY(
        NEP4File, 2, cell, ['Pb', 'Te'], positions, [207.2, 127.6]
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
def test_nepy_setters_reject_wrong_size(NEP4File, setter, argument):
    """The setters must raise rather than write outside their buffers."""
    nepy = make_nepy(NEP4File)
    with pytest.raises(RuntimeError) as e:
        getattr(nepy, setter)(argument)
    assert 'Expected' in str(e)
    # The object must be untouched and still usable.
    model = read_model(NEP4File)
    dimension = model.n_descriptor_radial + model.n_descriptor_angular
    assert len(nepy.get_descriptors()) == 2 * dimension


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nepy_rejects_non_finite_positions(NEP4File, value):
    """The constructor and set_positions refuse a position that is not finite."""
    cell = [6.0, 0, 0, 0, 6.0, 0, 0, 0, 6.0]
    positions = [value, 1.5, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match='The positions must be finite'):
        _nepy.NEPY(NEP4File, 2, cell, ['Pb', 'Te'], positions, [207.2, 127.6])
    nepy = make_nepy(NEP4File)
    descriptors = nepy.get_descriptors()
    with pytest.raises(ValueError, match='The positions must be finite'):
        nepy.set_positions(positions)
    # The object must be untouched.
    assert np.array_equal(nepy.get_descriptors(), descriptors)


@pytest.mark.parametrize('symbols', [['Pb', 'C'], ['C', 'C']])
def test_nepy_rejects_unsupported_species(NEP4File, symbols):
    """An unsupported species must raise rather than end the process."""
    nepy = make_nepy(NEP4File)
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
    NEP4File, natoms, cell, symbols, positions, masses, error
):
    """The constructor must reject arguments that disagree on the atom count."""
    with pytest.raises(error):
        _nepy.NEPY(NEP4File, natoms, cell, symbols, positions, masses)


@pytest.fixture
def PbTe_bulk():
    """Rocksalt PbTe with one atom displaced, dense enough for dispersion to matter."""
    structure = bulk('PbTe', crystalstructure='rocksalt', a=4)
    structure[0].position += np.array([0.03, 0.02, 0])
    return structure


@pytest.fixture
def dftd3():
    """DFT-D3 settings for the PbTe test model.

    The energy is discontinuous at the potential cutoff, which is therefore placed between
    the neighbor shells at 7.48 and 8.00 Å.
    """
    return dict(functional='pbe', potential_cutoff=7.75, coordination_number_cutoff=6)


def test_init_with_dftd3(dftd3):
    """The settings are stored among the parameters with the functional in lower case."""
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dict(dftd3, functional='PBE'))
    assert calc.parameters['dftd3'] == dftd3


def test_init_without_dftd3():
    """The settings are None when no correction is requested."""
    assert CPUNEP('tests/nep_models/nep4_PbTe.txt').parameters['dftd3'] is None


@pytest.mark.parametrize(
    'initial',
    [None, dict(functional='pbe', potential_cutoff=5.3, coordination_number_cutoff=4.2)],
    ids=['without', 'with'],
)
def test_set_dftd3(PbTe_bulk, dftd3, initial):
    """Settings set on a calculator give the energy of a calculator created with them.

    The structure stays attached, so the energy can be requested without passing it.
    """
    reference = PbTe_bulk.copy()
    reference.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', atoms=PbTe_bulk, dftd3=initial)
    calc.get_potential_energy()

    assert calc.set(dftd3=dict(dftd3, functional='PBE')) == {'dftd3': dftd3}
    assert calc.results == {}
    assert calc.get_potential_energy() == reference.get_potential_energy()


def test_set_dftd3_to_none(PbTe_bulk, dftd3):
    """Setting the settings to None removes the correction."""
    reference = PbTe_bulk.copy()
    reference.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', atoms=PbTe_bulk, dftd3=dftd3)
    calc.get_potential_energy()

    assert calc.set(dftd3=None) == {'dftd3': None}
    assert calc.get_potential_energy() == reference.get_potential_energy()


def test_set_dftd3_in_use_keeps_the_results(PbTe_bulk, dftd3):
    """Settings that normalize to those in use are no change, so the results are kept."""
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', atoms=PbTe_bulk, dftd3=dftd3)
    calc.get_potential_energy()
    results = dict(calc.results)
    assert calc.set(**calc.todict()) == {}
    assert calc.set(dftd3=dict(functional='PBE', potential_cutoff=Fraction(31, 4),
                               coordination_number_cutoff=6.0)) == {}
    assert calc.results == results
    assert CPUNEP('tests/nep_models/nep4_PbTe.txt').set(dftd3=None) == {}


@pytest.mark.parametrize(
    'model_filename, settings, expected_message',
    [
        ('tests/nep_models/nep4_PbTe.txt', 'pbe', 'dftd3 must be a dict, not str.'),
        ('tests/nep_models/nep4_PbTe.txt',
         dict(functional='pbe', potential_cutoff=6, coordination_number_cutoff=8),
         'The coordination number cutoff (8.0 Å) must not exceed the potential cutoff (6.0 Å).'),
        ('tests/nep_models/nep4_PbTe.txt',
         dict(functional='nosuchfunctional', potential_cutoff=10, coordination_number_cutoff=6),
         'The nosuchfunctional functional is not supported for DFT-D3 with BJ damping.'),
        ('tests/nep_models/nep4_dipole_water.txt',
         dict(functional='pbe', potential_cutoff=10, coordination_number_cutoff=6),
         'dispersion correction is available for a potential model'),
        (VDW_MODEL,
         dict(functional='pbe', potential_cutoff=10, coordination_number_cutoff=6),
         'carries its own dispersion term'),
    ],
)
def test_set_invalid_dftd3(model_filename, settings, expected_message):
    """Invalid settings are rejected by set as at creation, and the settings in use are kept."""
    calc = CPUNEP(model_filename)
    with pytest.raises(ValueError) as e:
        calc.set(dftd3=settings)
    assert expected_message in str(e.value)
    assert calc.parameters['dftd3'] is None


def test_set_dftd3_from_a_parameters_file(dftd3, tmp_path):
    """Settings read from a parameters file are checked and normalized as when passed to set."""
    filename = tmp_path / 'parameters.ase'
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    Parameters(dftd3=dict(dftd3, coordination_number_cutoff=8)).write(filename)
    with pytest.raises(ValueError) as e:
        calc.set(parameters=filename)
    assert 'must not exceed the potential cutoff' in str(e.value)
    assert calc.parameters['dftd3'] is None

    Parameters(dftd3=dict(dftd3, functional='PBE')).write(filename)
    assert calc.set(parameters=filename) == {'dftd3': dftd3}


def test_init_with_invalid_dftd3_leaves_the_atoms_alone(PbTe_bulk, dftd3):
    """A calculator that fails to be created is not attached to the structure."""
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    PbTe_bulk.calc = calc
    with pytest.raises(ValueError):
        CPUNEP('tests/nep_models/nep4_PbTe.txt', atoms=PbTe_bulk,
               dftd3=dict(dftd3, functional='nosuchfunctional'))
    assert PbTe_bulk.calc is calc


def test_set_model_filename(tmp_path):
    """The model is fixed when the calculator is created, and the model in use can be set."""
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    assert calc.set(model_filename='tests/nep_models/nep4_PbTe.txt') == {}

    with pytest.raises(ValueError) as e:
        calc.set(model_filename='tests/nep_models/nep4_v3.9.5_PbTe.txt')
    assert 'fixed when the calculator is created' in str(e.value)

    filename = tmp_path / 'parameters.ase'
    Parameters(model_filename='tests/nep_models/nep4_v3.9.5_PbTe.txt').write(filename)
    with pytest.raises(ValueError):
        calc.set(parameters=filename)
    assert calc.todict()['model_filename'] == 'tests/nep_models/nep4_PbTe.txt'


@pytest.mark.parametrize('created_with, set_with', [
    (Path('tests/nep_models/nep4_PbTe.txt'), 'tests/nep_models/nep4_PbTe.txt'),
    ('tests/nep_models/nep4_PbTe.txt', Path('tests/nep_models/nep4_PbTe.txt')),
    ('tests/nep_models/nep4_PbTe.txt', './tests/nep_models/nep4_PbTe.txt'),
    ('tests/nep_models/nep4_PbTe.txt', Path('tests/nep_models/nep4_PbTe.txt').resolve()),
])
def test_set_model_filename_compares_files(PbTe_bulk, created_with, set_with):
    """Another spelling of the model file in use is no change, so the results are kept."""
    calc = CPUNEP(created_with, atoms=PbTe_bulk)
    calc.get_potential_energy()
    results = dict(calc.results)
    assert calc.set(model_filename=set_with) == {}
    assert calc.results == results
    assert calc.todict()['model_filename'] == str(created_with)


_INVALID_FUNCTIONAL_MESSAGE = (
    'The functional must be a name of printable ASCII characters without whitespace, ')


@pytest.mark.parametrize(
    'settings, expected_message',
    [
        ('pbe', 'dftd3 must be a dict, not str.'),
        (dict(functional='pbe'), "missing: ['potential_cutoff', 'coordination_number_cutoff']"),
        (dict(functional='pbe', potential_cutoff=10, coordination_number_cutoff=6, cutoff=3),
         "unknown: ['cutoff']"),
        (dict(functional=10, potential_cutoff=10, coordination_number_cutoff=6),
         _INVALID_FUNCTIONAL_MESSAGE + 'not 10.'),
        (dict(functional='pbe 10', potential_cutoff=10, coordination_number_cutoff=6),
         _INVALID_FUNCTIONAL_MESSAGE + "not 'pbe 10'."),
        (dict(functional='pbe\x00junk', potential_cutoff=10, coordination_number_cutoff=6),
         _INVALID_FUNCTIONAL_MESSAGE + "not 'pbe\\x00junk'."),
        (dict(functional='pbe\udc80', potential_cutoff=10, coordination_number_cutoff=6),
         _INVALID_FUNCTIONAL_MESSAGE + "not 'pbe\\udc80'."),
        (dict(functional='pbe', potential_cutoff=0, coordination_number_cutoff=6),
         'potential_cutoff must be positive, not 0.'),
        (dict(functional='pbe', potential_cutoff=10, coordination_number_cutoff=-6),
         'coordination_number_cutoff must be positive, not -6.'),
        (dict(functional='pbe', potential_cutoff='10', coordination_number_cutoff=6),
         "potential_cutoff must be a number, not '10'."),
        (dict(functional='pbe', potential_cutoff=10, coordination_number_cutoff=True),
         'coordination_number_cutoff must be a number, not True.'),
        (dict(functional='pbe', potential_cutoff=float('nan'), coordination_number_cutoff=6),
         'potential_cutoff must be finite, not nan.'),
        (dict(functional='pbe', potential_cutoff=float('inf'), coordination_number_cutoff=6),
         'potential_cutoff must be finite, not inf.'),
        (dict(functional='pbe', potential_cutoff=10, coordination_number_cutoff=float('nan')),
         'coordination_number_cutoff must be finite, not nan.'),
        (dict(functional='pbe', potential_cutoff=6, coordination_number_cutoff=8),
         'The coordination number cutoff (8.0 Å) must not exceed the potential cutoff (6.0 Å).'),
        (dict(functional='nosuchfunctional', potential_cutoff=10, coordination_number_cutoff=6),
         'The nosuchfunctional functional is not supported for DFT-D3 with BJ damping.'),
    ],
)
def test_init_with_invalid_dftd3(settings, expected_message):
    """Invalid settings are rejected when the calculator is created."""
    with pytest.raises(ValueError) as e:
        CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=settings)
    assert expected_message in str(e.value)


@pytest.mark.parametrize(
    'model_filename',
    [
        'tests/nep_models/qnep_BTO.txt',
        'tests/nep_models/nep4_dipole_water.txt',
        'tests/nep_models/nep4_polarizability_water.txt',
    ],
)
def test_init_with_dftd3_for_unsupported_model(model_filename, dftd3):
    """The correction applies to the energy, so it is available for a potential model."""
    with pytest.raises(ValueError) as e:
        CPUNEP(model_filename, dftd3=dftd3)
    assert 'dispersion correction is available for a potential model' in str(e.value)


@pytest.mark.parametrize('model_filename', [VDW_MODEL, 'tests/nep_models/nep4_zbl_vdw_PbTe.txt'])
def test_init_with_dftd3_for_vdw_model(model_filename, dftd3):
    """A van der Waals model carries its own dispersion term, which D3 would add a second time."""
    with pytest.raises(ValueError, match='carries its own dispersion term'):
        CPUNEP(model_filename, dftd3=dftd3)


def test_dftd3_functional_is_checked_after_the_model(dftd3):
    """A missing model file and an unsupported model type are reported before the functional."""
    dftd3 = dict(dftd3, functional='nosuchfunctional')
    with pytest.raises(FileNotFoundError):
        CPUNEP('tests/nep_models/nosuchmodel.txt', dftd3=dftd3)
    with pytest.raises(ValueError) as e:
        CPUNEP('tests/nep_models/nep4_dipole_water.txt', dftd3=dftd3)
    assert 'available for a potential model' in str(e.value)


@pytest.mark.parametrize(
    'potential_cutoff, coordination_number_cutoff, expected_energy',
    [
        (5.3, 4.2, -7.9064803716),
        (7.75, 1.8, -9.5819208060),
    ],
)
def test_get_potential_energy_with_dftd3(
    PbTe_bulk, potential_cutoff, coordination_number_cutoff, expected_energy
):
    """The dispersion correction lowers the energy and depends on both cutoffs.

    A coordination number cutoff of 1.8 Å excludes the nearest neighbors at 1.97 Å.
    Both reference values agree with GPUMD to 5e-6 eV.
    """
    dftd3 = dict(functional='pbe',
                 potential_cutoff=potential_cutoff,
                 coordination_number_cutoff=coordination_number_cutoff)
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    energy = PbTe_bulk.get_potential_energy()
    assert abs(energy - expected_energy) < 1e-6

    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    assert energy < PbTe_bulk.get_potential_energy()


def test_dftd3_forces_match_finite_differences(PbTe_bulk, dftd3):
    """The forces with the correction are the negative gradient of the energy."""
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    forces = PbTe_bulk.get_forces()

    displacement = 1e-4
    finite_differences = np.zeros_like(forces)
    for atom in range(len(PbTe_bulk)):
        for direction in range(3):
            for sign in (1, -1):
                moved = PbTe_bulk.copy()
                moved.positions[atom, direction] += sign * displacement
                moved.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
                finite_differences[atom, direction] -= \
                    sign * moved.get_potential_energy() / (2 * displacement)
    assert np.allclose(forces, finite_differences, atol=1e-6)


def test_dftd3_stress_matches_finite_differences(PbTe_bulk, dftd3):
    """The stress with the correction is the strain derivative of the energy."""
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    stress = np.diag(PbTe_bulk.get_stress(voigt=False))

    strain = 1e-5
    volume = PbTe_bulk.get_volume()
    finite_differences = np.zeros(3)
    for direction in range(3):
        energies = []
        for sign in (1, -1):
            deformation = np.eye(3)
            deformation[direction, direction] += sign * strain
            moved = PbTe_bulk.copy()
            moved.set_cell(PbTe_bulk.cell @ deformation, scale_atoms=True)
            moved.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
            energies.append(moved.get_potential_energy())
        finite_differences[direction] = \
            (energies[0] - energies[1]) / (2 * strain * volume)
    assert np.allclose(stress, finite_differences, atol=1e-6)


def test_dftd3_is_recorded_among_the_parameters(dftd3):
    """An energy written from the calculator carries a record of the correction."""
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    assert calc.todict()['dftd3'] == dftd3
    assert 'dftd3' in str(calc)
    assert 'dftd3' not in CPUNEP('tests/nep_models/nep4_PbTe.txt').todict()
    assert CPUNEP(**calc.todict()).todict() == calc.todict()


def test_dftd3_with_a_cutoff_below_every_interatomic_distance(PbTe_bulk):
    """A cutoff below every interatomic distance leaves the energy of the model unchanged."""
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt',
                            dftd3=dict(functional='pbe',
                                       potential_cutoff=1e-6,
                                       coordination_number_cutoff=1e-6))
    energy = PbTe_bulk.get_potential_energy()
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    assert energy == PbTe_bulk.get_potential_energy()


def test_dftd3_with_the_smallest_positive_cutoff():
    """The smallest positive cutoff leaves the energy of the model unchanged.

    Twice the cutoff divided by the cell thickness underflows to zero.
    """
    structure = bulk('PbTe', 'rocksalt', a=6.4).repeat(2)
    structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt',
                            dftd3=dict(functional='pbe',
                                       potential_cutoff=5e-324,
                                       coordination_number_cutoff=5e-324))
    energy = structure.get_potential_energy()
    structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    assert energy == structure.get_potential_energy()


def test_get_potential_energy_in_a_large_vacuum_cell():
    """A cell far larger than the cutoff gives the energy of the same cluster in a smaller one.

    A 2500 Å cell holds 3e8 bins of half the cutoff of 8 Å.
    """
    energies = []
    for length in (100, 2500):
        structure = bulk('PbTe', crystalstructure='rocksalt', a=6.4, cubic=True)
        structure.set_cell([length] * 3)
        structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
        energies.append(structure.get_potential_energy())
    assert np.isclose(energies[0], energies[1], rtol=0, atol=1e-10)


def test_get_potential_energy_with_more_than_1000_neighbors():
    """A structure with more than 1000 neighbors per atom within the cutoff is evaluated.

    Rocksalt with a = 2.5 Å has 1044 neighbors within the cutoff of 8 Å, and 1086 with the
    displaced atom.
    The reference values are from neppo, an independent implementation of NEP, which agrees
    with CPUNEP to 1e-10 eV and eV/Å for the same structure at a = 6.46 Å.
    The calculator first evaluates the expanded cell, so the neighbor list has to grow.
    The repeated cubic cell is large enough to be divided into bins and has the energy per atom
    of the primitive cell.
    """
    structure = bulk('PbTe', crystalstructure='rocksalt', a=2.5)
    structure.positions[0] += [0.03, 0.02, 0.01]
    cell = structure.cell.copy()
    structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    structure.set_cell(6.46 / 2.5 * cell, scale_atoms=True)
    structure.get_potential_energy()
    structure.set_cell(cell, scale_atoms=True)
    assert np.isclose(structure.get_potential_energy(), -4.5544440124, rtol=0, atol=1e-8)
    expected_forces = [[-0.0336262672, -0.0224347524, -0.0112215252],
                       [0.0336262672, 0.0224347524, 0.0112215252]]
    assert np.allclose(structure.get_forces(), expected_forces, rtol=0, atol=1e-8)

    energies_per_atom = []
    for structure in (bulk('PbTe', crystalstructure='rocksalt', a=2.5),
                      bulk('PbTe', crystalstructure='rocksalt', a=2.5, cubic=True).repeat(9)):
        structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
        energies_per_atom.append(structure.get_potential_energy() / len(structure))
    assert np.isclose(energies_per_atom[0], energies_per_atom[1], rtol=0, atol=1e-9)


def test_dftd3_with_a_cutoff_beyond_the_model_cutoff(PbTe_bulk):
    """The correction has a neighbor list of its own, sized by its cutoff.

    A potential cutoff of 13 Å takes in 1188 neighbors per atom, beyond the cutoff of 8 Å of the
    model.
    The reference values agree with GPUMD to 6e-6 eV and 3e-6 eV/Å.
    """
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt',
                            dftd3=dict(functional='pbe',
                                       potential_cutoff=13,
                                       coordination_number_cutoff=6))
    assert abs(PbTe_bulk.get_potential_energy() - (-8.9977506751)) < 1e-6
    expected_forces = [[-0.2690146602, -0.1791889412, 0.0],
                       [0.2690146602, 0.1791889412, 0.0]]
    assert np.allclose(PbTe_bulk.get_forces(), expected_forces, rtol=0, atol=1e-8)


def test_dftd3_with_a_cutoff_beyond_the_model_cutoff_in_a_large_cell():
    """A cell large enough to be divided into bins has the energy per atom of the primitive cell.

    The cutoffs take in 1188 neighbors per atom.
    """
    dftd3 = dict(functional='pbe', potential_cutoff=13, coordination_number_cutoff=6)
    energies_per_atom = []
    for structure in (bulk('PbTe', crystalstructure='rocksalt', a=4),
                      bulk('PbTe', crystalstructure='rocksalt', a=4, cubic=True).repeat(9)):
        structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
        energies_per_atom.append(structure.get_potential_energy() / len(structure))
    assert np.isclose(energies_per_atom[0], energies_per_atom[1], rtol=0, atol=1e-9)


def test_dftd3_neighbor_list_grows_with_the_number_of_neighbors(PbTe_bulk):
    """A calculator whose structure gains neighbors gives the energy of a new calculator."""
    dftd3 = dict(functional='pbe', potential_cutoff=13, coordination_number_cutoff=6)
    structure = PbTe_bulk.copy()
    structure.set_cell(1.6 * structure.cell, scale_atoms=True)
    structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    structure.get_potential_energy()

    structure.set_cell(PbTe_bulk.cell, scale_atoms=True)
    energy = structure.get_potential_energy()
    PbTe_bulk.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt', dftd3=dftd3)
    assert energy == PbTe_bulk.get_potential_energy()


@pytest.mark.skipif(sys.platform != 'linux', reason='reads the address space from /proc')
def test_dftd3_after_a_neighbor_list_that_does_not_fit_in_memory():
    """A calculator whose neighbor list failed to grow still evaluates a structure that fits.

    The process runs with 256 MB of address space to spare, so the neighbor list of the
    compressed cell, 3.2e6 neighbors per atom and 360 MB, cannot be allocated.
    """
    script = textwrap.dedent("""
        import resource
        from ase.build import bulk
        from calorine.calculators import CPUNEP

        structure = bulk('PbTe', crystalstructure='rocksalt', a=6.46)
        cell = structure.cell.copy()
        structure.calc = CPUNEP('tests/nep_models/nep4_PbTe.txt',
                                dftd3=dict(functional='pbe',
                                           potential_cutoff=150,
                                           coordination_number_cutoff=6))
        energy = structure.get_potential_energy()

        with open('/proc/self/status') as status:
            line = next(line for line in status if line.startswith('VmSize'))
        address_space = int(line.split()[1]) * 1024
        resource.setrlimit(resource.RLIMIT_AS, (address_space + 2**28, resource.RLIM_INFINITY))

        structure.set_cell(0.5 * cell, scale_atoms=True)
        try:
            structure.get_potential_energy()
        except MemoryError:
            pass
        else:
            raise AssertionError('the neighbor list of the compressed cell was allocated')

        structure.set_cell(cell, scale_atoms=True)
        assert structure.get_potential_energy() == energy
    """)
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


TEMPERATURE_FILES = [
    'tests/nep_models/nep4_temperature_AuCu.txt',
    'tests/nep_models/nep4_zbl_temperature_AuCu.txt',
]


def _aucu_supercell():
    structure = bulk('Cu', 'fcc', a=3.7, cubic=True).repeat((2, 1, 1))
    structure.symbols[[0, 3]] = 'Au'
    structure.rattle(0.08, seed=4)
    return structure


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_temperature_model_forces_agree_with_finite_differences(nep_file):
    """The forces of a temperature model are the derivatives of the free energy at fixed
    temperature."""
    atoms = _aucu_supercell()
    atoms.calc = CPUNEP(nep_file, temperature=700)
    forces_analytic = atoms.get_forces()

    delta = 1e-4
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

    np.testing.assert_allclose(forces_analytic, forces_numerical, atol=1e-6, rtol=0)


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_temperature_model_energy_depends_on_temperature(nep_file):
    """The free energy changes with the temperature, and energy and free_energy agree."""
    atoms = _aucu_supercell()
    atoms.calc = CPUNEP(nep_file, temperature=100)
    energy_low = atoms.get_potential_energy()
    assert atoms.get_potential_energy(force_consistent=True) == energy_low
    atoms.calc.set(temperature=1500)
    energy_high = atoms.get_potential_energy()
    assert atoms.get_potential_energy(force_consistent=True) == energy_high
    assert abs(energy_high - energy_low) > 1e-3


@pytest.mark.parametrize('nep_file, temperature, free_energy', [
    (TEMPERATURE_FILES[0], 100, 0.256841274),
    (TEMPERATURE_FILES[0], 1500, 0.389729638),
    (TEMPERATURE_FILES[1], 100, 0.119698025),
    (TEMPERATURE_FILES[1], 1500, 0.194557488),
])
def test_temperature_model_reproduces_free_energy_of_nep(nep_file, temperature, free_energy):
    """CPUNEP reproduces the free energy per atom that nep predicts, which checks the temperature
    input without a GPU."""
    atoms = _aucu_supercell()
    atoms.calc = CPUNEP(nep_file, temperature=temperature)
    # Predicted by nep of GPUMD 5.9.1 in single precision. The largest residual is 6.9e-8 eV/atom,
    # while scaling the temperature input by 1.01 moves the free energy by 7.7e-5 eV/atom or more.
    assert atoms.get_potential_energy() / len(atoms) == pytest.approx(free_energy, abs=1e-6)


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_temperature_argument_takes_precedence(nep_file):
    """The temperature argument takes precedence over info['temperature'], which is used
    without one."""
    reference = _aucu_supercell()
    reference.calc = CPUNEP(nep_file, temperature=400)
    energy_400 = reference.get_potential_energy()

    atoms = _aucu_supercell()
    atoms.info['temperature'] = 400
    atoms.calc = CPUNEP(nep_file)
    assert atoms.get_potential_energy() == energy_400

    atoms.calc = CPUNEP(nep_file, temperature=900)
    energy_900 = atoms.get_potential_energy()
    assert energy_900 != energy_400
    atoms.info['temperature'] = 50
    assert atoms.get_potential_energy() == energy_900


@pytest.mark.parametrize('nep_file', TEMPERATURE_FILES)
def test_temperature_change_in_info_is_recalculated(nep_file):
    """A change of info['temperature'] alone discards the cached results."""
    atoms = _aucu_supercell()
    atoms.info['temperature'] = 300
    atoms.calc = CPUNEP(nep_file)
    energy_300 = atoms.get_potential_energy()
    forces_300 = atoms.get_forces()
    atoms.info['temperature'] = 1200
    assert atoms.get_potential_energy() != energy_300
    assert not np.array_equal(atoms.get_forces(), forces_300)
    atoms.info['temperature'] = 300
    assert atoms.get_potential_energy() == energy_300


def test_temperature_model_without_temperature_raises():
    atoms = _aucu_supercell()
    atoms.calc = CPUNEP(TEMPERATURE_FILES[0])
    with pytest.raises(ValueError, match='needs a temperature'):
        atoms.get_potential_energy()


@pytest.mark.parametrize('temperature', [-1.0, np.nan, np.inf])
def test_temperature_model_refuses_invalid_temperature(temperature):
    atoms = _aucu_supercell()
    atoms.calc = CPUNEP(TEMPERATURE_FILES[0], temperature=temperature)
    with pytest.raises(ValueError, match='finite and non-negative'):
        atoms.get_potential_energy()


def test_temperature_refused_for_other_models():
    """A temperature for a model that takes none is refused."""
    with pytest.raises(ValueError, match='Only a temperature model takes a temperature'):
        CPUNEP('tests/nep_models/nep4_PbTe.txt', temperature=300)
    calc = CPUNEP('tests/nep_models/nep4_PbTe.txt')
    with pytest.raises(ValueError, match='Only a temperature model takes a temperature'):
        calc.set(temperature=300)


def test_temperature_can_be_set_after_construction():
    """A calculator created with a structure that has no temperature takes one later."""
    atoms = _aucu_supercell()
    calc = CPUNEP(TEMPERATURE_FILES[0], atoms=atoms)
    calc.set(temperature=400)
    reference = _aucu_supercell()
    reference.calc = CPUNEP(TEMPERATURE_FILES[0], temperature=400)
    assert atoms.get_potential_energy() == reference.get_potential_energy()


PBTE_MODEL = 'tests/nep_models/format_1/nep4_PbTe.txt'


def _PbTe_cluster(cell, pbc=False):
    """Returns a rattled cluster of 8 atoms, 6.46 Å across, in the given cell."""
    cluster = bulk('PbTe', 'rocksalt', a=6.46, cubic=True)
    cluster.rattle(0.1, seed=11)
    cluster.positions += 1.0
    cluster.set_cell(cell)
    cluster.pbc = pbc
    return cluster


def _PbTe_slab(repeat, height, pbc=(True, True, False)):
    """Returns a rattled slab of PbTe, periodic in x and y, with a cell of the given height."""
    slab = bulk('PbTe', 'rocksalt', a=6.46, cubic=True).repeat(repeat)
    slab.rattle(0.1, seed=13)
    slab.cell[2, 2] = height
    slab.pbc = pbc
    return slab


def _energy_and_forces(structure, **kwargs):
    structure = structure.copy()
    structure.calc = CPUNEP(PBTE_MODEL, **kwargs)
    return structure.get_potential_energy(), structure.get_forces()


@pytest.mark.parametrize('cell', [
    [3.0] * 3,
    [8.0] * 3,
    [30.0] * 3,
    [[8.0, 0.0, 0.0], [3.0, 8.0, 0.0], [1.0, 2.0, 8.0]],
])
def test_non_periodic_cluster_does_not_see_its_images(cell):
    """A cluster with pbc=False does not interact with its images, whatever the size of the
    cell, also when it extends beyond the cell."""
    reference_energy, reference_forces = _energy_and_forces(_PbTe_cluster([60.0] * 3, True))
    energy, forces = _energy_and_forces(_PbTe_cluster(cell))
    assert energy == pytest.approx(reference_energy, abs=1e-10)
    assert np.allclose(forces, reference_forces, rtol=0, atol=1e-10)


@pytest.mark.parametrize('repeat', [(1, 1, 2), (4, 4, 2)])
@pytest.mark.parametrize('height', [5.0, 12.92])
def test_slab_is_periodic_along_periodic_directions_only(repeat, height):
    """A slab with pbc=(True, True, False) has no images along z, and the energy equals that
    of the slab in a periodic cell with enough vacuum."""
    reference_energy, reference_forces = _energy_and_forces(
        _PbTe_slab(repeat, 60.0, pbc=True))
    energy, forces = _energy_and_forces(_PbTe_slab(repeat, height))
    assert energy == pytest.approx(reference_energy, abs=1e-9)
    assert np.allclose(forces, reference_forces, rtol=0, atol=1e-10)


def test_slab_with_two_cell_vectors_has_no_stress():
    """A slab whose cell has no vector along the non-periodic direction gives the energy and
    forces of the slab in a complete cell, and no stress, since its volume is not defined."""
    reference_energy, reference_forces = _energy_and_forces(_PbTe_slab((2, 2, 2), 60.0))
    slab = _PbTe_slab((2, 2, 2), 0.0)
    assert slab.cell.rank == 2
    slab.calc = CPUNEP(PBTE_MODEL)
    assert slab.get_potential_energy() == pytest.approx(reference_energy, abs=1e-9)
    assert np.allclose(slab.get_forces(), reference_forces, rtol=0, atol=1e-10)
    with pytest.raises(PropertyNotImplementedError):
        slab.get_stress()


def test_periodic_direction_without_cell_vector_raises():
    """A periodic direction along which the cell has no vector is refused."""
    slab = _PbTe_slab((1, 1, 2), 0.0, pbc=True)
    slab.calc = CPUNEP(PBTE_MODEL)
    with pytest.raises(ValueError, match='periodic direction 2 has a cell vector of length zero'):
        slab.get_potential_energy()
    with pytest.raises(ValueError, match='periodic direction 2 has a cell vector of length zero'):
        get_potential_forces_and_virials(slab, PBTE_MODEL)


@pytest.mark.parametrize('thickness, message', [
    (0.0, 'The cell must have a finite, positive volume'),
    (1e-310, 'The cell is too thin'),
    (1e-200, 'The cell is too thin'),
    (1e-8, 'The cell is too thin'),
])
def test_near_coplanar_cell_raises(thickness, message):
    """A cell whose thickness along a direction is far below the length of its vectors is
    refused, since the inverse of the cell loses the precision of the positions."""
    cluster = _PbTe_cluster([[10, 0, 0], [0, 10, 0], [10, 10, thickness]])
    cluster.calc = CPUNEP(PBTE_MODEL)
    with pytest.raises(ValueError, match=message):
        cluster.get_potential_energy()
    with pytest.raises(ValueError, match=message):
        get_potential_forces_and_virials(cluster, PBTE_MODEL)


def test_changing_pbc_clears_results():
    """A change of pbc reaches the backend, also for a structure changed in place."""
    cluster = _PbTe_cluster([8.0] * 3, pbc=True)
    cluster.calc = CPUNEP(PBTE_MODEL)
    periodic_energy = cluster.get_potential_energy()
    cluster.pbc = False
    non_periodic_energy = cluster.get_potential_energy()
    reference_energy, _ = _energy_and_forces(_PbTe_cluster([60.0] * 3, True))
    assert non_periodic_energy == pytest.approx(reference_energy, abs=1e-10)
    assert abs(non_periodic_energy - periodic_energy) > 0.1
    cluster.pbc = True
    assert cluster.get_potential_energy() == periodic_energy


def test_non_periodic_cluster_with_dftd3():
    """The DFT-D3 correction does not see the images of a cluster with pbc=False."""
    dftd3 = dict(functional='pbe', potential_cutoff=12, coordination_number_cutoff=6)
    reference_energy, reference_forces = _energy_and_forces(
        _PbTe_cluster([80.0] * 3, True), dftd3=dftd3)
    for cell in [[8.0] * 3, [40.0] * 3]:
        energy, forces = _energy_and_forces(_PbTe_cluster(cell), dftd3=dftd3)
        assert energy == pytest.approx(reference_energy, abs=1e-10)
        assert np.allclose(forces, reference_forces, rtol=0, atol=1e-10)


def test_non_periodic_cluster_with_functions_of_calorine_nep():
    """get_descriptors and get_potential_forces_and_virials honor pbc."""
    reference = _PbTe_cluster([60.0] * 3, True)
    cluster = _PbTe_cluster([8.0] * 3)
    assert np.allclose(
        get_descriptors(cluster, PBTE_MODEL), get_descriptors(reference, PBTE_MODEL),
        rtol=0, atol=1e-12)
    for value, reference_value in zip(
        get_potential_forces_and_virials(cluster, PBTE_MODEL),
        get_potential_forces_and_virials(reference, PBTE_MODEL),
    ):
        assert np.allclose(value, reference_value, rtol=0, atol=1e-10)


@pytest.mark.parametrize('model', [
    'tests/nep_models/nep_cm1.txt',
    'tests/nep_models/nep_cm2.txt',
    'tests/nep_models/nep4_vdw_PbTe.txt',
])
def test_long_range_model_refuses_non_periodic_direction(model):
    """A qNEP or van der Waals model sums over periodic images and refuses pbc=False."""
    symbols = read_model(model).types
    structure = bulk('NaCl', 'rocksalt', a=6.0, cubic=True)
    structure.symbols = [symbols[i % len(symbols)] for i in range(len(structure))]
    structure.pbc = (True, True, False)
    structure.calc = CPUNEP(model)
    with pytest.raises(ValueError, match='periodic in all three directions') as error:
        structure.get_potential_energy()
    assert 'Set atoms.pbc = True and add vacuum' in str(error.value)


@pytest.mark.gpumd
@pytest.mark.parametrize('pbc', [False, (True, True, False), (True, False, True)])
def test_non_periodic_directions_agree_with_gpunep(tmpdir, pbc):
    """CPUNEP and GPUNEP agree for a structure that is not periodic in every direction."""
    structure = _PbTe_slab((1, 1, 2), 12.92, pbc=pbc)
    energy, forces = _energy_and_forces(structure)
    structure.calc = GPUNEP(PBTE_MODEL, directory=str(tmpdir))
    assert energy == pytest.approx(structure.get_potential_energy(), abs=1e-4)
    assert np.allclose(forces, structure.get_forces(), rtol=0, atol=1e-4)
