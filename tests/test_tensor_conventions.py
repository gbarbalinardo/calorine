import numpy as np

from calorine.nep.tensor_conventions import (
    ASE_VOIGT6_ORDER,
    BEC_FULL9_ORDER,
    NEP_REDUCED6_ORDER,
    nep_reduced6_to_ase_voigt6,
    reduced6_permutation,
    reduced6_to_full_3x3,
)


def test_reduced6_to_full_3x3_single_tensor():
    """Diagonal components must land on the diagonal, and each off-diagonal
    pair must be placed symmetrically according to NEP_REDUCED6_ORDER
    (xx, yy, zz, xy, yz, xz)."""
    values = np.array([0., 1., 2., 3., 4., 5.])
    full = reduced6_to_full_3x3(values)
    expected = np.array([
        [0., 3., 5.],
        [3., 1., 4.],
        [5., 4., 2.],
    ])
    assert full.shape == (3, 3)
    assert np.array_equal(full, expected)


def test_reduced6_to_full_3x3_batch_shape():
    """Should work uniformly for a batch of tensors, e.g. a polarizability
    gradient with shape (natoms, 3, 6)."""
    single = np.array([0., 1., 2., 3., 4., 5.])
    batch = np.stack([single, 2 * single, 3 * single], axis=0)
    batch = np.stack([batch, batch], axis=0)  # shape (2, 3, 6)
    full = reduced6_to_full_3x3(batch)
    assert full.shape == (2, 3, 3, 3)
    for i in range(2):
        for j, factor in enumerate([1, 2, 3]):
            assert np.array_equal(full[i, j], factor * reduced6_to_full_3x3(single))


def test_reduced6_to_full_3x3_ase_voigt_order():
    """Using order=ASE_VOIGT6_ORDER should reproduce ASE's own conversion."""
    from ase.stress import voigt_6_to_full_3x3_stress

    values = np.array([1., 2., 3., 4., 5., 6.])
    full = reduced6_to_full_3x3(values, order=ASE_VOIGT6_ORDER)
    assert np.array_equal(full, voigt_6_to_full_3x3_stress(values))


def test_reduced6_permutation_identity():
    """Permuting an order to itself should be the identity."""
    assert reduced6_permutation(NEP_REDUCED6_ORDER, NEP_REDUCED6_ORDER) == [0, 1, 2, 3, 4, 5]


def test_reduced6_permutation_round_trip():
    """Permuting nep order to ASE order and back should recover the original."""
    values = np.array([10., 20., 30., 40., 50., 60.])
    to_ase = reduced6_permutation(NEP_REDUCED6_ORDER, ASE_VOIGT6_ORDER)
    to_nep = reduced6_permutation(ASE_VOIGT6_ORDER, NEP_REDUCED6_ORDER)
    assert np.array_equal(values[to_ase][to_nep], values)


def test_nep_reduced6_to_ase_voigt6():
    """xx, yy, zz stay put; xy, yz, xz get moved to ASE's yz, xz, xy slots."""
    values = np.array([0., 1., 2., 3., 4., 5.])  # xx,yy,zz,xy,yz,xz
    ase_values = nep_reduced6_to_ase_voigt6(values)
    # ASE order: xx,yy,zz,yz,xz,xy
    assert np.array_equal(ase_values, [0., 1., 2., 4., 5., 3.])


def test_orders_are_internally_consistent():
    """All three order tuples must have the expected length and be
    permutations of the same six/nine labels."""
    assert len(NEP_REDUCED6_ORDER) == 6
    assert len(ASE_VOIGT6_ORDER) == 6
    assert set(NEP_REDUCED6_ORDER) == set(ASE_VOIGT6_ORDER) == {'xx', 'yy', 'zz', 'xy', 'yz', 'xz'}
    assert len(BEC_FULL9_ORDER) == 9
    assert set(BEC_FULL9_ORDER) == {'xx', 'xy', 'xz', 'yx', 'yy', 'yz', 'zx', 'zy', 'zz'}
