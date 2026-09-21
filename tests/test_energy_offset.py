import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from calorine.calculators import CPUNEP
from calorine.nep import apply_energy_offsets, determine_energy_offsets

MU_TRUE = {'Ba': -3.7, 'Ti': -5.1, 'O': -1.9}


def _energy_from_counts(counts, mu=MU_TRUE, extra=0.0):
    return sum(counts.get(s, 0) * mu[s] for s in mu) + extra


def _make_structure(counts, energy, forces=None, stress=None):
    symbols = ''.join(s * n for s, n in counts.items())
    positions = [(i, 0, 0) for i in range(sum(counts.values()))]
    atoms = Atoms(symbols, positions=positions, cell=[10, 10, 10], pbc=True)
    properties = {}
    if energy is not None:
        properties['energy'] = energy
    if forces is not None:
        properties['forces'] = forces
    if stress is not None:
        properties['stress'] = stress
    atoms.calc = SinglePointCalculator(atoms, **properties)
    return atoms


@pytest.fixture
def varying_composition_structures():
    compositions = [
        {'Ba': 1, 'Ti': 1, 'O': 3},
        {'Ba': 2, 'Ti': 1, 'O': 4},
        {'Ba': 1, 'Ti': 2, 'O': 5},
        {'Ba': 3, 'Ti': 2, 'O': 8},
    ]
    return [_make_structure(c, _energy_from_counts(c)) for c in compositions]


@pytest.fixture
def nep4_PbTe():
    return 'tests/nep_models/nep4_v3.9.5_PbTe.txt'


def test_determine_energy_offsets_recovers_known_offsets(varying_composition_structures):
    offsets = determine_energy_offsets(varying_composition_structures)
    for s, mu in MU_TRUE.items():
        assert offsets[s] == pytest.approx(mu, abs=1e-8)


def test_determine_energy_offsets_no_intercept_is_size_invariant():
    """Regression test for the redundant-intercept bug: structures sharing the same
    Ba:Ti:O = 1:1:3 composition ratio but differing in size must give identical
    per-atom energies after correction, since the fit must not include a
    structure-size-independent constant term."""
    small = _make_structure(
        {'Ba': 1, 'Ti': 1, 'O': 3}, _energy_from_counts({'Ba': 1, 'Ti': 1, 'O': 3}))
    large = _make_structure(
        {'Ba': 4, 'Ti': 4, 'O': 12}, _energy_from_counts({'Ba': 4, 'Ti': 4, 'O': 12}))
    offsets = determine_energy_offsets([small, large])
    corrected = apply_energy_offsets([small, large], offsets)
    per_atom = [atoms.get_potential_energy() / len(atoms) for atoms in corrected]
    assert per_atom[0] == pytest.approx(0.0, abs=1e-8)
    assert per_atom[1] == pytest.approx(0.0, abs=1e-8)


def test_apply_energy_offsets_missing_species_raises(varying_composition_structures):
    with pytest.raises(ValueError, match='O'):
        apply_energy_offsets(varying_composition_structures, {'Ba': -3.7, 'Ti': -5.1})


def test_apply_energy_offsets_passes_through_forces_and_stress():
    counts = {'Ba': 1, 'Ti': 1, 'O': 3}
    forces = np.zeros((5, 3))
    forces[0, 0] = 1.23
    stress = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
    atoms = _make_structure(counts, _energy_from_counts(counts), forces=forces, stress=stress)
    corrected = apply_energy_offsets([atoms], MU_TRUE)[0]
    assert corrected.get_potential_energy() == pytest.approx(0.0, abs=1e-8)
    assert np.allclose(corrected.get_forces(), forces)
    assert np.allclose(corrected.get_stress(), stress)


def test_apply_energy_offsets_does_not_modify_input():
    counts = {'Ba': 1, 'Ti': 1, 'O': 3}
    atoms = _make_structure(counts, _energy_from_counts(counts))
    original_energy = atoms.get_potential_energy()
    apply_energy_offsets([atoms], MU_TRUE)
    assert atoms.get_potential_energy() == pytest.approx(original_energy)


@pytest.mark.gpumd
def test_determine_energy_offsets_with_reference_model(nep4_PbTe):
    """Fits offsets against the residual between target energies and a reference
    model's predictions, exercising the batch_predict_properties-backed branch.
    Three different Pb:Te ratios are used (rather than the 1:1 ratio of plain
    rocksalt PbTe) so that the two per-species offsets are individually
    identifiable, rather than only their sum."""
    base = bulk('PbTe', 'rocksalt', a=6.5) * (3, 3, 3)
    te_indices = [i for i, s in enumerate(base.get_chemical_symbols()) if s == 'Te']
    pb_indices = [i for i, s in enumerate(base.get_chemical_symbols()) if s == 'Pb']

    a1 = base.copy()
    a1.rattle(0.2, seed=1)
    a2 = base.copy()
    del a2[te_indices[:4]]  # Pb-rich
    a2.rattle(0.1, seed=2)
    a3 = base.copy()
    del a3[pb_indices[:4]]  # Te-rich
    a3.rattle(0.1, seed=3)
    structures = [a1, a2, a3]

    shift = {'Pb': 0.3, 'Te': -0.2}
    targets = []
    for atoms in structures:
        reference = atoms.copy()
        reference.calc = CPUNEP(nep4_PbTe)
        counts = {s: atoms.get_chemical_symbols().count(s) for s in shift}
        energy = reference.get_potential_energy() + _energy_from_counts(counts, mu=shift)
        target = atoms.copy()
        target.calc = SinglePointCalculator(target, energy=energy)
        targets.append(target)

    offsets = determine_energy_offsets(targets, reference=nep4_PbTe)
    for s, mu in shift.items():
        assert offsets[s] == pytest.approx(mu, abs=1e-2)


def test_apply_energy_offsets_structure_without_energy():
    """A structure whose calculator carries forces but no energy is returned without an energy.

    Its forces are passed through unchanged.
    """
    forces = np.zeros((5, 3))
    forces[0, 0] = 1.23
    atoms = _make_structure({'Ba': 1, 'Ti': 1, 'O': 3}, energy=None, forces=forces)

    corrected = apply_energy_offsets([atoms], MU_TRUE)[0]
    assert 'energy' not in corrected.calc.results
    assert np.allclose(corrected.get_forces(), forces)
