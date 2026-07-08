import os
import warnings

import numpy as np
import pytest
from pandas import DataFrame

from calorine.gpumd import read_dpdt
from calorine.tools import get_dielectric_function
from calorine.tools.kramers_kronig import (
    apply_kramers_kronig,
    _hilbert,
    _kramers_kronig_fft,
    _kramers_kronig_vectorized,
)

cwd = os.path.dirname(os.path.abspath(__file__))
dpdt_file = os.path.join(cwd, 'example_files', 'dpdt.out')


# ── read_dpdt ────────────────────────────────────────────────────────────────

@pytest.fixture
def dpdt_df():
    return read_dpdt(dpdt_file)


def test_read_dpdt_columns(dpdt_df):
    """DataFrame should have the seven expected column names."""
    assert list(dpdt_df.columns) == ['time', 'dPx', 'dPy', 'dPz', 'Px', 'Py', 'Pz']


def test_read_dpdt_shape(dpdt_df):
    """DataFrame should have one row per time step."""
    assert dpdt_df.shape == (250, 7)


def test_read_dpdt_time_conversion(dpdt_df):
    """Time column should be converted from fs to ps (x1e-3)."""
    assert np.allclose(dpdt_df['time'].iloc[0], 0.001, rtol=0.0, atol=1e-10)
    assert np.allclose(dpdt_df['time'].iloc[-1], 0.25, rtol=0.0, atol=1e-10)


def test_read_dpdt_values(dpdt_df):
    """Spot-check a few values against the raw file."""
    assert np.allclose(dpdt_df['dPx'].iloc[0], -9.10887, rtol=0.0, atol=1e-5)
    assert np.allclose(dpdt_df['Pz'].iloc[0], -4.08236, rtol=0.0, atol=1e-5)
    assert np.allclose(dpdt_df['dPy'].iloc[-1], -1.59105, rtol=0.0, atol=1e-5)


# ── Kramers-Kronig ───────────────────────────────────────────────────────────

def _lorentzian(omega, omega0=2.0, gamma=0.2):
    """Analytical Lorentzian susceptibility satisfying the KK relation."""
    denom = (omega0**2 - omega**2)**2 + (gamma * omega)**2
    chi_imag = gamma * omega / denom
    chi_real = (omega0**2 - omega**2) / denom
    return chi_real, chi_imag


@pytest.fixture
def lorentzian_grid():
    """Fine uniform angular frequency grid starting at zero with a Lorentzian spectrum."""
    omega = np.linspace(0, 10, 3000)
    chi_real, chi_imag = _lorentzian(omega)
    return omega, chi_real, chi_imag


def test_vectorized_zero_input():
    """Zero imaginary part should produce zero real part."""
    omega = np.linspace(0, 5, 200)
    result = _kramers_kronig_vectorized(omega, np.zeros_like(omega))
    np.testing.assert_array_equal(result, 0.0)


def test_fft_zero_input():
    """Zero imaginary part should produce zero real part."""
    omega = np.linspace(0, 5, 200)
    result = _kramers_kronig_fft(omega, np.zeros_like(omega))
    assert np.allclose(result, 0.0, rtol=0.0, atol=1e-10)


def test_hilbert_odd_length():
    """_hilbert odd-length branch should return zero for a zero input."""
    result = _hilbert(np.zeros(201))
    assert np.allclose(result, 0.0, rtol=0.0, atol=1e-10)


def test_apply_kramers_kronig_zero_input():
    """apply_kramers_kronig: zero epsilon_imag should produce zero epsilon_real."""
    omega = np.linspace(0, 5, 200)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    result = apply_kramers_kronig(df)
    assert 'epsilon_real' in result.columns
    assert np.allclose(result['epsilon_real'], 0.0, rtol=0.0, atol=1e-10)


def test_vectorized_and_fft_agree(lorentzian_grid):
    """Vectorized and FFT results should agree to within ~2% on a fine Lorentzian grid."""
    omega, _, chi_imag = lorentzian_grid
    ref = _kramers_kronig_vectorized(omega, chi_imag)
    mask = (omega > 0.5) & (np.abs(omega - 2.0) > 0.3) & (omega < 9.0)
    assert np.allclose(_kramers_kronig_fft(omega, chi_imag)[mask], ref[mask], rtol=0.0, atol=0.02)


def test_vectorized_recovers_lorentzian(lorentzian_grid):
    """Vectorized method should recover Re[chi] from Im[chi] for a Lorentzian."""
    omega, chi_real_exact, chi_imag = lorentzian_grid
    chi_real = _kramers_kronig_vectorized(omega, chi_imag)
    mask = (omega > 0.5) & (np.abs(omega - 2.0) > 0.3) & (omega < 9.0)
    assert np.allclose(chi_real[mask], chi_real_exact[mask], rtol=0.0, atol=0.01)


def test_apply_kramers_kronig_recovers_lorentzian(lorentzian_grid):
    """apply_kramers_kronig should recover Re[chi] from Im[chi] for a Lorentzian."""
    omega, chi_real_exact, chi_imag = lorentzian_grid
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': chi_imag})
    result = apply_kramers_kronig(df)
    mask = (omega > 0.5) & (np.abs(omega - 2.0) > 0.3) & (omega < 9.0)
    assert np.allclose(result['epsilon_real'].to_numpy()[mask], chi_real_exact[mask],
                       rtol=0.0, atol=0.02)


def test_apply_kramers_kronig_fft_method(lorentzian_grid):
    """apply_kramers_kronig with method='fft' should add epsilon_real."""
    omega, _, chi_imag = lorentzian_grid
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': chi_imag})
    result = apply_kramers_kronig(df, method='fft')
    assert 'epsilon_real' in result.columns
    assert result['epsilon_real'].dtype == np.float64


def test_apply_kramers_kronig_invalid_method():
    """apply_kramers_kronig should raise ValueError for an unknown method."""
    omega = np.linspace(0, 5, 100)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    with pytest.raises(ValueError, match="method must be 'fft' or 'vectorized'"):
        apply_kramers_kronig(df, method='bad')


def test_apply_kramers_kronig_no_mutation():
    """apply_kramers_kronig should not mutate the input DataFrame."""
    omega = np.linspace(0, 5, 200)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    cols_before = list(df.columns)
    apply_kramers_kronig(df)
    assert list(df.columns) == cols_before


# ── Kramers-Kronig memory guard ───────────────────────────────────────────────

def test_apply_kramers_kronig_raises_for_large_grid():
    """A grid whose n x n matrix would exceed the default 4 GB limit should raise
    ValueError before attempting the allocation (cheap: omega itself is tiny)."""
    omega = np.linspace(0, 5, 15000)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    with pytest.raises(ValueError, match='GB'):
        apply_kramers_kronig(df, method='vectorized')


def test_apply_kramers_kronig_max_memory_gb_override():
    """A tiny max_memory_gb should trigger the guard even for a small grid."""
    omega = np.linspace(0, 5, 200)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    with pytest.raises(ValueError, match='GB'):
        apply_kramers_kronig(df, method='vectorized', max_memory_gb=1e-9)


def test_apply_kramers_kronig_max_memory_gb_none_disables_check():
    """max_memory_gb=None should bypass the guard regardless of grid size."""
    omega = np.linspace(0, 5, 200)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    result = apply_kramers_kronig(df, method='vectorized', max_memory_gb=None)
    assert 'epsilon_real' in result.columns


def test_apply_kramers_kronig_guard_ignored_for_fft():
    """The memory guard only applies to method='vectorized', not 'fft'."""
    omega = np.linspace(0, 5, 15000)
    df = DataFrame({'angular_frequency': omega, 'epsilon_imag': np.zeros_like(omega)})
    result = apply_kramers_kronig(df, method='fft', max_memory_gb=1e-9)
    assert 'epsilon_real' in result.columns


def test_get_dielectric_function_kk_max_memory_gb_raises():
    """kk_max_memory_gb should be forwarded from get_dielectric_function and raise."""
    raw = read_dpdt(dpdt_file)
    with pytest.raises(ValueError, match='GB'):
        get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP',
                                kk_max_memory_gb=1e-9)


# ── read_dpdt (additional) ────────────────────────────────────────────────────

def test_read_dpdt_dtypes(dpdt_df):
    """All columns should be float64."""
    for col in dpdt_df.columns:
        assert dpdt_df[col].dtype == np.float64, f'column {col} has dtype {dpdt_df[col].dtype}'


def test_read_dpdt_file_not_found():
    """read_dpdt should raise an error when the file does not exist."""
    with pytest.raises(Exception):
        read_dpdt('nonexistent_file.txt')


# ── get_dielectric_function ─────────────────────────────────────────────────────

_VOLUME = 531196.7   # Å³ (representative BaTiO3 supercell)
_TEMPERATURE = 450   # K

_VOIGT_LABELS = ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']
_EXPECTED_COLUMNS = (
    ['angular_frequency', 'wavenumber_invcm']
    + [f'epsilon_imag_{lbl}' for lbl in _VOIGT_LABELS]
    + [f'conductivity_{lbl}' for lbl in _VOIGT_LABELS]
    + [f'epsilon_real_{lbl}' for lbl in _VOIGT_LABELS]
)
_EXPECTED_COLUMNS_IMAG_ONLY = (
    ['angular_frequency', 'wavenumber_invcm']
    + [f'epsilon_imag_{lbl}' for lbl in _VOIGT_LABELS]
    + [f'conductivity_{lbl}' for lbl in _VOIGT_LABELS]
)


@pytest.fixture
def dielectric_df():
    """Dielectric tensor computed from the example dpdt.out fixture."""
    raw = read_dpdt(dpdt_file)
    return get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP')


def test_get_dielectric_function_columns(dielectric_df):
    """Output should have exactly the 14 expected columns in Voigt order."""
    assert list(dielectric_df.columns) == _EXPECTED_COLUMNS


def test_get_dielectric_function_all_finite(dielectric_df):
    """All output values should be finite (no NaN or Inf)."""
    assert dielectric_df.notna().all().all()
    assert np.isfinite(dielectric_df.values).all()


def test_get_dielectric_function_diagonal_positive_peak(dielectric_df):
    """The dominant diagonal epsilon_imag and conductivity peaks should be positive."""
    for lbl in ['xx', 'yy', 'zz']:
        assert dielectric_df[f'epsilon_imag_{lbl}'].max() > 0
        assert dielectric_df[f'conductivity_{lbl}'].max() > 0


def test_get_dielectric_function_wavenumber_increasing(dielectric_df):
    """Wavenumber axis should be strictly increasing."""
    wn = dielectric_df['wavenumber_invcm'].to_numpy()
    assert (np.diff(wn) > 0).all()


def test_get_dielectric_function_t_sigma_changes_result():
    """Applying a Gaussian window (t_sigma) should change the spectrum.

    window_size is fixed for both calls so only the windowing itself differs.
    """
    raw = read_dpdt(dpdt_file)
    df_base = get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP', window_size=0.2)
    df_windowed = get_dielectric_function(raw, _VOLUME, _TEMPERATURE,
                                          column='dP', t_sigma=0.05, window_size=0.2)
    assert not np.allclose(df_windowed['epsilon_imag_zz'].to_numpy(),
                           df_base['epsilon_imag_zz'].to_numpy())


def test_get_dielectric_function_window_size_reduces_points(dielectric_df):
    """Specifying window_size (ps) should reduce the number of output frequency points."""
    raw = read_dpdt(dpdt_file)
    df_short = get_dielectric_function(raw, _VOLUME, _TEMPERATURE,
                                       column='dP', window_size=0.01)
    assert len(df_short) < len(dielectric_df)


def test_get_dielectric_function_window_size_defaults_to_t_sigma_multiple():
    """window_size=None with t_sigma given should match an explicit 5*t_sigma window."""
    raw = read_dpdt(dpdt_file)
    df_default = get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP', t_sigma=0.01)
    df_explicit = get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP',
                                          t_sigma=0.01, window_size=0.05)
    np.testing.assert_allclose(df_default['epsilon_imag_zz'].to_numpy(),
                               df_explicit['epsilon_imag_zz'].to_numpy(), rtol=1e-10)


def test_get_dielectric_function_window_size_too_small_warns():
    """window_size below 3*t_sigma should warn about an undecayed Gaussian window."""
    raw = read_dpdt(dpdt_file)
    with pytest.warns(UserWarning, match='window_size'):
        get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP',
                                t_sigma=0.01, window_size=0.015)


def test_get_dielectric_function_window_size_sufficient_no_warning():
    """window_size at exactly 3*t_sigma should not warn."""
    raw = read_dpdt(dpdt_file)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP',
                                t_sigma=0.01, window_size=0.03)


def test_get_dielectric_function_window_size_exceeds_trajectory_raises():
    """An explicit window_size longer than the trajectory should raise ValueError."""
    raw = read_dpdt(dpdt_file)
    with pytest.raises(ValueError, match='window_size'):
        get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP', window_size=1.0)


def test_get_dielectric_function_window_size_default_exceeds_trajectory_raises():
    """A t_sigma whose 5*t_sigma default exceeds the trajectory should raise ValueError."""
    raw = read_dpdt(dpdt_file)
    with pytest.raises(ValueError, match='window_size'):
        get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='dP', t_sigma=0.1)


def test_get_dielectric_function_column_P():
    """column='P' should also produce valid output with real and imaginary parts."""
    raw = read_dpdt(dpdt_file)
    df = get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='P')
    assert list(df.columns) == _EXPECTED_COLUMNS
    assert np.isfinite(df.values).all()
    for lbl in ['xx', 'yy', 'zz']:
        assert df[f'epsilon_imag_{lbl}'].max() > 0


def test_get_dielectric_function_missing_columns():
    """Signal missing required columns should raise ValueError."""
    from pandas import DataFrame as DF
    with pytest.raises(ValueError, match='missing columns'):
        get_dielectric_function(DF({'time': [0.02, 0.04], 'dPx': [0.0, 1.0]}),
                                _VOLUME, _TEMPERATURE, column='dP')


def test_get_dielectric_function_unknown_column():
    """Unknown column value should raise ValueError."""
    raw = read_dpdt(dpdt_file)
    with pytest.raises(ValueError, match='column'):
        get_dielectric_function(raw, _VOLUME, _TEMPERATURE, column='bad')


def test_get_dielectric_function_missing_time_no_dt():
    """Step-indexed signal without explicit dt should raise ValueError."""
    from pandas import DataFrame as DF
    step_df = DF({'dPx': np.zeros(10), 'dPy': np.zeros(10), 'dPz': np.zeros(10)})
    with pytest.raises(ValueError, match='dt must be provided'):
        get_dielectric_function(step_df, _VOLUME, _TEMPERATURE, column='dP')


def test_get_dielectric_function_return_real_part_false():
    """return_real_part=False should omit epsilon_real_* columns."""
    raw = read_dpdt(dpdt_file)
    df = get_dielectric_function(raw, _VOLUME, _TEMPERATURE, return_real_part=False)
    assert list(df.columns) == _EXPECTED_COLUMNS_IMAG_ONLY
    assert not any(c.startswith('epsilon_real') for c in df.columns)


def test_get_dielectric_function_kk_method_fft():
    """kk_method='fft' should produce finite epsilon_real_* columns."""
    raw = read_dpdt(dpdt_file)
    df = get_dielectric_function(raw, _VOLUME, _TEMPERATURE,
                                 return_real_part=True, kk_method='fft')
    for lbl in _VOIGT_LABELS:
        assert f'epsilon_real_{lbl}' in df.columns
        assert np.isfinite(df[f'epsilon_real_{lbl}'].to_numpy()).all()


def test_apply_kramers_kronig_tensor():
    """apply_kramers_kronig should add 6 epsilon_real_* columns for a tensor DataFrame."""
    raw = read_dpdt(dpdt_file)
    df_imag = get_dielectric_function(raw, _VOLUME, _TEMPERATURE, return_real_part=False)
    result = apply_kramers_kronig(df_imag)
    for lbl in _VOIGT_LABELS:
        assert f'epsilon_real_{lbl}' in result.columns
        assert np.isfinite(result[f'epsilon_real_{lbl}'].to_numpy()).all()
