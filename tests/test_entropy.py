import importlib
import sys
from unittest import mock

import pytest
from ase import Atoms

from calorine.nep import get_descriptors
import calorine.tools.entropy as entropy_module
from calorine.tools.entropy import get_entropy, _get_entropy_numpy, _get_entropy_torch
import numpy as np


@pytest.fixture
def PbTe():
    return Atoms(
        'TePb',
        positions=[(0, 0, 0), (0, 0.0, 1.1)],
        cell=([100, 0, 0], [0, 100, 0], [0, 0, 100]),
    )


@pytest.fixture
def PbTe_descriptors(PbTe):
    """Yield the descriptors for two structures."""
    nep3 = 'tests/nep_models/nep3_v3.3.1_PbTe_Fan22.txt'
    descriptors_PbTe = get_descriptors(PbTe, model_filename=nep3)
    return descriptors_PbTe


# Entropy
def test_get_entropy(PbTe_descriptors):
    entropy, subvals = get_entropy(PbTe_descriptors, width=0.1)
    cumulative_entropy, cumulative_subvals = get_entropy(PbTe_descriptors,
                                                         width=0.1,
                                                         cumulative=True)
    assert isinstance(entropy, float)
    assert subvals.shape == (2,)
    assert cumulative_entropy.shape == (2,)
    assert cumulative_subvals.shape == (2, 2)
    assert np.isclose(entropy, cumulative_entropy[-1])


def test_get_entropy_numpy_torch_consistent(PbTe_descriptors):
    h = 0.1
    entropy_numpy, subvals_numpy = _get_entropy_numpy(PbTe_descriptors,
                                                      width=h,
                                                      use_tqdm=False,
                                                      block=128,
                                                      eps=1e-12,
                                                      cumulative=False)
    entropy_torch, subvals_torch = _get_entropy_torch(PbTe_descriptors,
                                                      width=h,
                                                      use_tqdm=False,
                                                      block=128,
                                                      eps=1e-12,
                                                      device='cpu',
                                                      cumulative=False)
    cumulative_entropy_numpy, cumulative_subvals_numpy = _get_entropy_numpy(PbTe_descriptors,
                                                                            width=h,
                                                                            use_tqdm=False,
                                                                            block=128,
                                                                            eps=1e-12,
                                                                            cumulative=True)
    cumulative_entropy_torch, cumulative_subvals_torch = _get_entropy_torch(PbTe_descriptors,
                                                                            width=h,
                                                                            use_tqdm=False,
                                                                            block=128,
                                                                            eps=1e-12,
                                                                            device='cpu',
                                                                            cumulative=True)

    assert np.allclose(cumulative_entropy_numpy, cumulative_entropy_torch)
    assert np.allclose(cumulative_subvals_numpy, cumulative_subvals_torch)
    assert np.isclose(entropy_numpy, entropy_torch)
    assert np.allclose(subvals_numpy, subvals_torch)


@pytest.mark.parametrize('descriptors,expected', [
    ([[1, 2, 3], [1, 2, 3]], 0.0),           # K(x1, x2) = e^{0}
    ([[0.0, 0.0], [0.0, np.sqrt(2)*0.1]],
     -np.log(0.5 * (1 + np.exp(-1)))),       # K(x1, x2) = e^{-1} with h = 0.1
    ([[0.0, 0.0], [0.0, 100]], np.log(2)),  # No overlap, maximum entropy
    ])
def test_get_entropy_numeric(descriptors, expected):
    h = 0.1
    entropy, subvals = _get_entropy_numpy(descriptors,
                                          width=h,
                                          use_tqdm=False,
                                          block=128,
                                          eps=1e-12,
                                          cumulative=False)
    assert entropy == expected


@pytest.mark.parametrize('descriptor_cumulative,expected_cumulative', [
    ([[0.0, 0.0], [0.0, np.sqrt(2)*0.1], [0.0, 2*np.sqrt(2)*0.1]],
     [0.0,
      -np.log(0.5*(1+np.exp(-1))),
      -2/3*np.log(1/3*(1+np.exp(-1)+np.exp(-4)))-1/3*np.log(1/3*(1+2*np.exp(-1)))])
    ])
def test_get_entropy_cumulative_numeric(descriptor_cumulative, expected_cumulative):
    h = 0.1
    entropy_cumulative, subvals_cumulative = _get_entropy_numpy(descriptor_cumulative,
                                                                width=h,
                                                                use_tqdm=False,
                                                                block=128,
                                                                eps=1e-12,
                                                                cumulative=True)
    assert np.allclose(entropy_cumulative, expected_cumulative)


def test_get_entropy_block_size_independence():
    """Ensure that the predictions are independent of block size"""
    N = int(1e4)
    D = 50
    descriptors = np.random.normal(size=(N, D))
    block_sizes = [1, 2, 10, 128, 256, 1024, 2048]
    entropies = []
    entropies_cumulative = []
    for b in block_sizes:
        entropy, _ = get_entropy(descriptors, width=0.1, block=b)  # Use pytorch
        # The following line uses numpy and is considerably slower
        # entropy, _ = _get_entropy_numpy(descriptors,
        #                                 width=1,
        #                                 use_tqdm=False,
        #                                 block=b,
        #                                 eps=1e-12,
        #                                 cumulative=False)
        entropies.append(entropy)

        entropy_cumulative, _ = get_entropy(descriptors, width=0.1, block=b, cumulative=True)
        # entropy_cumulative, _ = _get_entropy_numpy(descriptors,
        #                                            width=1,
        #                                            use_tqdm=False,
        #                                            block=b,
        #                                            eps=1e-12,
        #                                            cumulative=True)
        entropies_cumulative.append(entropy_cumulative)

    entropies = np.array(entropies)
    entropies_cumulative = np.array(entropies_cumulative)
    # The entropies are almost numerically equivalent
    assert np.allclose(entropies, entropies[0], rtol=1e-5, atol=1e-10)
    assert np.allclose(entropies_cumulative, entropies_cumulative[0], rtol=1e-5, atol=1e-10)


def test_get_entropy_without_tqdm(PbTe_descriptors):
    """tqdm is an optional dependency, so the calculation has to run without it.

    The module is reloaded with tqdm made unimportable, which selects the fallback
    defined in calorine.tools.entropy.
    """
    expected, expected_subvals = get_entropy(PbTe_descriptors, width=0.1)
    with mock.patch.dict(sys.modules, {'tqdm': None, 'tqdm.auto': None}):
        module = importlib.reload(entropy_module)
        try:
            entropy, subvals = module.get_entropy(PbTe_descriptors, width=0.1)
        finally:
            importlib.reload(entropy_module)
    assert np.isclose(entropy, expected)
    assert np.allclose(subvals, expected_subvals)


@pytest.mark.parametrize('use_tqdm', [True, False])
def test_get_entropy_use_tqdm_reaches_tqdm(PbTe_descriptors, monkeypatch, use_tqdm):
    """The use_tqdm argument decides whether the progress bar is disabled."""
    calls = []

    def spy(iterable, **kwargs):
        calls.append(kwargs)
        return iterable

    monkeypatch.setattr(entropy_module, 'tqdm', spy)
    get_entropy(PbTe_descriptors, width=0.1, use_tqdm=use_tqdm)
    assert len(calls) > 0
    assert all(kwargs['disable'] == (not use_tqdm) for kwargs in calls)
