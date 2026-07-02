import numpy as np

# ASE's own canonical Voigt-6 convention (see ase.stress.voigt_notation).
ASE_VOIGT6_ORDER = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')

# Reduced-6 order used by the standalone `nep` executable's virial_*.out,
# stress_*.out, and polarizability_*.out files (training/prediction mode),
# and therefore by calorine.nep.io.read_structures. Established by GPUMD's
# main_nep/structure.cu: `reduced_index = {0, 3, 5, 3, 1, 4, 5, 4, 2}` (maps
# full-3x3 flat positions onto this 6-slot array; used identically for
# parsing both `virial=` and `pol=` extxyz fields). Also matches
# `get_polarizability` in src/nepy/nep.cpp. Independently confirmed
# empirically for stress by applying isolated shear strains and checking
# that each produces a response concentrated at the matching component.
NEP_REDUCED6_ORDER = ('xx', 'yy', 'zz', 'xy', 'yz', 'xz')

# Raw, unreduced, row-major full-3x3 order for Born effective charges (BEC
# is not symmetric, so no reduced form applies), used identically by
# src/nepy/nep.cpp (g_bec[n1+N*0..8]), GPUMD's src/force/nep_charge.cu
# (identical kernel/layout), and src/measure/dump_xyz.cu (writes `bec` with
# no reindexing).
BEC_FULL9_ORDER = ('xx', 'xy', 'xz', 'yx', 'yy', 'yz', 'zx', 'zy', 'zz')


def reduced6_to_full_3x3(values, order=NEP_REDUCED6_ORDER):
    """Expands an array whose last axis holds a reduced-6 symmetric tensor
    (in the component order given by `order`) into an array with two
    trailing 3x3 axes, e.g. shape (6,) -> (3,3) or (natoms,3,6) -> (natoms,3,3,3).
    Use ``order=ASE_VOIGT6_ORDER`` for ASE-Voigt input (equivalent to
    :func:`ase.stress.voigt_6_to_full_3x3_stress`, provided here for
    uniformity with the other conventions in this module).

    Parameters
    ----------
    values
        Array whose last axis has length 6, holding a reduced symmetric
        tensor in the component order given by `order`.
    order
        Component order of `values`' last axis. Defaults to
        :data:`NEP_REDUCED6_ORDER`.
    """
    values = np.asarray(values)
    idx = {label: i for i, label in enumerate(order)}
    index_grid = np.array([
        [idx['xx'], idx['xy'], idx['xz']],
        [idx['xy'], idx['yy'], idx['yz']],
        [idx['xz'], idx['yz'], idx['zz']],
    ])
    return values[..., index_grid]


def reduced6_permutation(source_order, target_order=ASE_VOIGT6_ORDER):
    """Returns the index array that permutes a reduced-6 array from
    `source_order` to `target_order`.

    Parameters
    ----------
    source_order
        Component order to permute from.
    target_order
        Component order to permute to. Defaults to :data:`ASE_VOIGT6_ORDER`.
    """
    return [source_order.index(label) for label in target_order]


def nep_reduced6_to_ase_voigt6(values):
    """Permutes a reduced-6 symmetric-tensor array (last axis) from `nep`'s
    native order (:data:`NEP_REDUCED6_ORDER`) to ASE's Voigt-6 order
    (:data:`ASE_VOIGT6_ORDER`).

    Parameters
    ----------
    values
        Array whose last axis has length 6, holding a reduced symmetric
        tensor in :data:`NEP_REDUCED6_ORDER`.
    """
    return np.asarray(values)[..., reduced6_permutation(NEP_REDUCED6_ORDER)]
