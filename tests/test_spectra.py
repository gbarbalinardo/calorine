import os
import warnings

import numpy as np
import pytest
from ase.units import _e as e_SI, _eps0 as eps0_SI, _k as kB_SI
from pandas import DataFrame

from calorine.tools import (apply_quantum_correction, get_absorption_coefficient,
                            get_dielectric_function, get_ir_spectrum, get_raman_spectrum,
                            get_refractive_index)

cwd = os.path.dirname(os.path.abspath(__file__))

_DT = 0.001          # 1 fs = 0.001 ps
_VOL = 5e4           # Å³ (representative cell)
_TEMP = 300          # K
_N = 10000           # frames for synthetic data


# ── Synthetic fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def sinusoidal_dipole():
    """Isotropic 3-component dipole with a clear 5 THz peak (≈167 cm⁻¹)."""
    t = np.arange(_N) * _DT
    sig = np.sin(2 * np.pi * 5e-3 * t)  # 5 THz in THz·ps units
    return DataFrame({'time_ps': t, 'dipole_x': sig, 'dipole_y': sig, 'dipole_z': sig})


@pytest.fixture
def sinusoidal_polarizability():
    """Polarizability with a clear 3 THz peak (≈100 cm⁻¹) in the trace only."""
    t = np.arange(_N) * _DT
    signal = np.sin(2 * np.pi * 3e-3 * t)
    pol = np.zeros((_N, 6))
    pol[:, 0] = pol[:, 1] = pol[:, 2] = signal   # pure isotropic (gamma non-zero, beta=0)
    df = DataFrame(pol, columns=['pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx'])
    df.insert(0, 'time_ps', t)
    return df


@pytest.fixture
def anisotropic_polarizability():
    """Polarizability with signal only in the off-diagonal (pure anisotropic)."""
    t = np.arange(_N) * _DT
    signal = np.sin(2 * np.pi * 4e-3 * t)
    pol = np.zeros((_N, 6))
    pol[:, 3] = signal   # only alpha_xy: traceless, so gamma=0
    return DataFrame(pol, columns=['pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx'])


def test_constant_time_column_is_rejected(sinusoidal_polarizability):
    """A constant time column is uniformly spaced with dt = 0."""
    df = sinusoidal_polarizability.copy()
    df['time_ps'] = 0.0
    with pytest.raises(ValueError) as e:
        get_raman_spectrum(df)
    assert 'positive' in str(e.value)


# ── get_ir_spectrum ───────────────────────────────────────────────────────────

@pytest.fixture
def ir_with_volume(sinusoidal_dipole):
    return get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP, column='mu')


@pytest.fixture
def ir_no_volume(sinusoidal_dipole):
    return get_ir_spectrum(sinusoidal_dipole, column='mu')


def test_ir_with_volume_columns(ir_with_volume):
    assert set(ir_with_volume.columns) == {
        'angular_frequency', 'wavenumber_invcm', 'epsilon_imag', 'conductivity'
    }


def test_ir_no_volume_columns(ir_no_volume):
    assert set(ir_no_volume.columns) == {
        'angular_frequency', 'wavenumber_invcm', 'ir_intensity'
    }
    assert 'epsilon_imag' not in ir_no_volume.columns


def test_ir_3d_columns(sinusoidal_dipole):
    df = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP, column='mu')
    assert set(df.columns) == {
        'angular_frequency', 'wavenumber_invcm', 'epsilon_imag', 'conductivity'
    }


def test_ir_all_finite(ir_with_volume):
    assert ir_with_volume.notna().all().all()
    assert np.isfinite(ir_with_volume.values).all()


def test_ir_positive_peak(ir_with_volume):
    assert ir_with_volume['epsilon_imag'].max() > 0


def test_ir_wavenumber_increasing(ir_with_volume):
    wn = ir_with_volume['wavenumber_invcm'].to_numpy()
    assert (np.diff(wn) > 0).all()


def test_ir_t_sigma_changes_result(sinusoidal_dipole):
    """Fix window_size for both calls so only the Gaussian windowing itself differs."""
    df_base = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                              column='mu', window_size=5.0)
    df_win = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                             column='mu', t_sigma=1.0, window_size=5.0)
    assert not np.allclose(df_base['epsilon_imag'].to_numpy(),
                           df_win['epsilon_imag'].to_numpy())


def test_ir_window_size_reduces_points(ir_with_volume, sinusoidal_dipole):
    """window_size (ps) truncates the ACF relative to the full-length default."""
    df_short = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                               column='mu', window_size=1.0)
    assert len(df_short) < len(ir_with_volume)


def test_ir_window_size_defaults_to_t_sigma_multiple(sinusoidal_dipole):
    """window_size=None with t_sigma given should match an explicit 5*t_sigma window."""
    df_default = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                                 column='mu', t_sigma=1.0)
    df_explicit = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                                  column='mu', t_sigma=1.0, window_size=5.0)
    np.testing.assert_allclose(df_default['epsilon_imag'].to_numpy(),
                               df_explicit['epsilon_imag'].to_numpy(), rtol=1e-10)


def test_ir_window_size_too_small_warns(sinusoidal_dipole):
    """window_size below 3*t_sigma should warn about an undecayed Gaussian window."""
    with pytest.warns(UserWarning, match='window_size'):
        get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                        column='mu', t_sigma=1.0, window_size=2.0)


def test_ir_window_size_sufficient_no_warning(sinusoidal_dipole):
    """window_size at exactly 3*t_sigma should not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                        column='mu', t_sigma=1.0, window_size=3.0)


def test_ir_window_size_exceeds_trajectory_raises(sinusoidal_dipole):
    """An explicit window_size longer than the trajectory should raise ValueError."""
    with pytest.raises(ValueError, match='window_size'):
        get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                        column='mu', window_size=20.0)


def test_ir_window_size_default_exceeds_trajectory_raises(sinusoidal_dipole):
    """A t_sigma whose 5*t_sigma default exceeds the trajectory should raise ValueError."""
    with pytest.raises(ValueError, match='window_size'):
        get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                        column='mu', t_sigma=3.0)


def test_ir_column_mu_vs_dP_differ(sinusoidal_dipole):
    """column='mu' (derivative=False) and column='dP' (derivative=True) should differ."""
    df_mu = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP, column='mu')
    dP_df = sinusoidal_dipole.rename(
        columns={'dipole_x': 'dpdt_x', 'dipole_y': 'dpdt_y', 'dipole_z': 'dpdt_z'})
    df_dP = get_ir_spectrum(dP_df, volume=_VOL, temperature=_TEMP, column='dP')
    assert not np.allclose(df_mu['epsilon_imag'].to_numpy(),
                           df_dP['epsilon_imag'].to_numpy())


def test_ir_requires_temperature_when_volume_given(sinusoidal_dipole):
    with pytest.raises(ValueError, match='temperature'):
        get_ir_spectrum(sinusoidal_dipole, volume=_VOL, column='mu')


def test_ir_unknown_column(sinusoidal_dipole):
    with pytest.raises(ValueError, match='column'):
        get_ir_spectrum(sinusoidal_dipole, column='bad')


def test_ir_missing_time_no_dt(sinusoidal_dipole):
    """Step-indexed signal without explicit dt should raise ValueError."""
    step_df = sinusoidal_dipole.rename(columns={'time_ps': 'step'})
    with pytest.raises(ValueError, match='dt must be provided'):
        get_ir_spectrum(step_df, column='mu')


def test_ir_dt_auto_extracted_from_time_column(sinusoidal_dipole):
    """Without explicit dt, dt is auto-extracted from the time column and
    the calculation proceeds, matching the result with dt given explicitly."""
    df_auto = get_ir_spectrum(sinusoidal_dipole, column='mu')
    df_explicit = get_ir_spectrum(sinusoidal_dipole, column='mu', dt=_DT)
    np.testing.assert_allclose(df_auto['wavenumber_invcm'].to_numpy(),
                               df_explicit['wavenumber_invcm'].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(df_auto['ir_intensity'].to_numpy(),
                               df_explicit['ir_intensity'].to_numpy(), rtol=1e-12)


def test_ir_no_time_column_no_dt(sinusoidal_dipole):
    """Signal without a time column and no explicit dt should raise ValueError."""
    no_time_df = sinusoidal_dipole.drop(columns=['time_ps'])
    with pytest.raises(ValueError, match='dt must be provided'):
        get_ir_spectrum(no_time_df, column='mu')


def test_ir_too_short_time_column_no_dt(sinusoidal_dipole):
    """Signal with a time column with only one row and no explicit dt should raise ValueError."""
    short_df = sinusoidal_dipole.iloc[:1]
    with pytest.raises(ValueError, match='fewer than two rows'):
        get_ir_spectrum(short_df, column='mu')


# ── get_raman_spectrum ────────────────────────────────────────────────────────

@pytest.fixture
def raman_df(sinusoidal_polarizability):
    return get_raman_spectrum(sinusoidal_polarizability, _DT)


def test_raman_columns_default(raman_df):
    assert set(raman_df.columns) == {
        'angular_frequency', 'wavenumber_invcm', 'raman_isotropic', 'raman_anisotropic'
    }


def test_raman_all_finite(raman_df):
    assert raman_df.notna().all().all()
    assert np.isfinite(raman_df.values).all()


def test_raman_positive_peak(raman_df):
    assert raman_df['raman_isotropic'].max() > 0


def test_raman_wavenumber_increasing(raman_df):
    wn = raman_df['wavenumber_invcm'].to_numpy()
    assert (np.diff(wn) > 0).all()


def test_raman_isotropic_zero_for_traceless(anisotropic_polarizability):
    """Pure off-diagonal (traceless) alpha should give near-zero isotropic spectrum."""
    df = get_raman_spectrum(anisotropic_polarizability, _DT)
    assert df['raman_isotropic'].max() < 1e-20


def test_raman_anisotropic_zero_for_pure_isotropic(sinusoidal_polarizability):
    """Pure trace (alpha = gamma*I) has beta = 0, so anisotropic spectrum should be zero."""
    df = get_raman_spectrum(sinusoidal_polarizability, _DT)
    assert df['raman_anisotropic'].max() < 1e-20


def test_raman_polarized_column_added(sinusoidal_polarizability):
    n_in = np.array([1.0, 0.0, 0.0])
    n_out = np.array([1.0, 0.0, 0.0])
    df = get_raman_spectrum(sinusoidal_polarizability, _DT,
                            polarization_in=n_in, polarization_out=n_out)
    assert 'raman_polarized' in df.columns
    assert np.isfinite(df['raman_polarized'].to_numpy()).all()


@pytest.mark.parametrize('column, n_in, n_out', [
    ('pol_xy', [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ('pol_yz', [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ('pol_zx', [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
])
def test_raman_polarized_reads_the_off_diagonal_component_of_the_geometry(column, n_in, n_out):
    """The polarized intensity of a crossed geometry comes from its off-diagonal
    component alone."""
    t = np.arange(_N) * _DT
    pol = DataFrame(0.0, index=range(_N), columns=['pol_xx', 'pol_yy', 'pol_zz',
                                                   'pol_xy', 'pol_yz', 'pol_zx'])
    pol[column] = np.sin(2 * np.pi * 4e-3 * t)
    pol.insert(0, 'time_ps', t)
    crossed = get_raman_spectrum(pol, polarization_in=np.array(n_in),
                                 polarization_out=np.array(n_out))
    assert crossed['raman_polarized'].max() > 0
    parallel = get_raman_spectrum(pol, polarization_in=np.array(n_in),
                                  polarization_out=np.array(n_in))
    assert parallel['raman_polarized'].max() < 1e-20


def test_raman_polarized_column_absent_without_vectors(raman_df):
    assert 'raman_polarized' not in raman_df.columns


def test_raman_t_sigma_changes_result(sinusoidal_polarizability):
    """Fix window_size for both calls so only the Gaussian windowing itself differs."""
    df_base = get_raman_spectrum(sinusoidal_polarizability, _DT, window_size=5.0)
    df_win = get_raman_spectrum(sinusoidal_polarizability, _DT, t_sigma=1.0, window_size=5.0)
    assert not np.allclose(df_base['raman_isotropic'].to_numpy(),
                           df_win['raman_isotropic'].to_numpy(), atol=0, rtol=1e-3)


def test_raman_missing_columns():
    """DataFrame missing required columns should raise ValueError."""
    with pytest.raises(ValueError, match='missing columns'):
        get_raman_spectrum(DataFrame({'pol_xx': np.ones(100), 'pol_yy': np.ones(100)}), _DT)


def test_raman_invalid_polarization_shape(sinusoidal_polarizability):
    with pytest.raises(ValueError):
        get_raman_spectrum(sinusoidal_polarizability, _DT,
                           polarization_in=np.array([1.0, 0.0]),
                           polarization_out=np.array([1.0, 0.0, 0.0]))


def test_raman_missing_time_no_dt(sinusoidal_polarizability):
    """Step-indexed polarizability without explicit dt should raise ValueError."""
    step_df = sinusoidal_polarizability.rename(columns={'time_ps': 'step'})
    with pytest.raises(ValueError, match='dt must be provided'):
        get_raman_spectrum(step_df)


def test_raman_non_uniform_time_column(sinusoidal_polarizability):
    """A time column that is not uniformly spaced cannot supply `dt`."""
    df = sinusoidal_polarizability.copy()
    df.loc[df.index[-1], 'time_ps'] = df['time_ps'].iloc[-1] * 2
    with pytest.raises(ValueError) as e:
        get_raman_spectrum(df)
    assert 'not uniformly spaced' in str(e)


def test_raman_dt_auto_extracted_from_time_column(sinusoidal_polarizability):
    """Without explicit dt, dt is auto-extracted from the time column and
    the calculation proceeds, matching the result with dt given explicitly."""
    df_auto = get_raman_spectrum(sinusoidal_polarizability)
    df_explicit = get_raman_spectrum(sinusoidal_polarizability, dt=_DT)
    np.testing.assert_allclose(df_auto['wavenumber_invcm'].to_numpy(),
                               df_explicit['wavenumber_invcm'].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(df_auto['raman_isotropic'].to_numpy(),
                               df_explicit['raman_isotropic'].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(df_auto['raman_anisotropic'].to_numpy(),
                               df_explicit['raman_anisotropic'].to_numpy(), rtol=1e-12)


def test_raman_no_time_column_no_dt(sinusoidal_polarizability):
    """Polarizability without a time column and no explicit dt should raise ValueError."""
    no_time_df = sinusoidal_polarizability.drop(columns=['time_ps'])
    with pytest.raises(ValueError, match='dt must be provided'):
        get_raman_spectrum(no_time_df)


# ── apply_quantum_correction ──────────────────────────────────────────────────

@pytest.fixture
def raman_for_qc(sinusoidal_polarizability):
    return get_raman_spectrum(sinusoidal_polarizability, _DT)


def test_qc_adds_qm_column(raman_for_qc):
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic')
    assert 'raman_isotropic_qm' in result.columns


def test_qc_no_mutation(raman_for_qc):
    cols_before = list(raman_for_qc.columns)
    apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic')
    assert list(raman_for_qc.columns) == cols_before


def test_qc_first_order_increases_intensity(raman_for_qc):
    """For T < ∞ the quantum correction factor ≥ 1, so positive intensities grow."""
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='first')
    orig = raman_for_qc['raman_isotropic'].to_numpy()
    corrected = result['raman_isotropic_qm'].to_numpy()
    # Only check where the original intensity is positive (PSD can have tiny negative artefacts).
    positive = orig > 0
    assert (corrected[positive] >= orig[positive]).all()


def test_qc_first_order_formula(raman_for_qc):
    """Spot-check the first-order factor at a specific frequency."""
    from ase.units import _k as kB, _hbar as hbar
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='first')
    # Pick one interior frequency point.
    idx = len(raman_for_qc) // 3
    w = raman_for_qc['angular_frequency'].iloc[idx] * 1e12  # THz → rad/s
    x = hbar * w / (kB * _TEMP)
    expected_factor = x / (1.0 - np.exp(-x))
    actual_factor = (result['raman_isotropic_qm'].iloc[idx]
                     / raman_for_qc['raman_isotropic'].iloc[idx])
    assert np.isclose(actual_factor, expected_factor, rtol=1e-10)


def test_qc_orders_differ(raman_for_qc):
    """The first-order factor differs from the second-order ones."""
    r1 = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='first')
    r3 = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='combination')
    # Use atol=0 so tiny spectral values are compared relatively, not swamped by default atol.
    assert not np.allclose(r1['raman_isotropic_qm'].to_numpy(),
                           r3['raman_isotropic_qm'].to_numpy(), atol=0, rtol=1e-3)


def test_qc_overtone_equals_combination_upper_bound(raman_for_qc):
    r2 = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='overtone')
    r3 = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='combination')
    assert np.allclose(r2['raman_isotropic_qm'].to_numpy(),
                       r3['raman_isotropic_qm'].to_numpy(), atol=0, rtol=1e-12)


def test_qc_invalid_order_raises(raman_for_qc):
    with pytest.raises(ValueError, match='order'):
        apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='bad')


def test_qc_refuses_ir_intensity(sinusoidal_dipole):
    df = get_ir_spectrum(sinusoidal_dipole, column='mu')
    with pytest.raises(ValueError, match='fluctuation-dissipation'):
        apply_quantum_correction(df, _TEMP, 'ir_intensity')


def test_qc_raises_if_already_corrected(raman_for_qc):
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic')
    with pytest.raises(ValueError, match='already exists'):
        apply_quantum_correction(result, _TEMP, 'raman_isotropic')


def test_qc_refuses_corrected_column(raman_for_qc):
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic')
    with pytest.raises(ValueError, match='already corrected'):
        apply_quantum_correction(result, _TEMP, 'raman_isotropic_qm')
    with pytest.raises(ValueError, match='already corrected'):
        apply_quantum_correction(result, _TEMP, 'raman_isotropic_qm', force=True)


def test_qc_force_override(raman_for_qc):
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic', order='first')
    result2 = apply_quantum_correction(result, _TEMP, 'raman_isotropic', order='overtone',
                                       force=True)
    assert 'raman_isotropic_qm' in result2.columns
    assert not np.array_equal(result['raman_isotropic_qm'].to_numpy(),
                              result2['raman_isotropic_qm'].to_numpy())


# ── Additional coverage ───────────────────────────────────────────────────────

def test_raman_only_polarization_in_raises(sinusoidal_polarizability):
    with pytest.raises(ValueError):
        get_raman_spectrum(sinusoidal_polarizability, _DT,
                           polarization_in=np.array([1.0, 0.0, 0.0]))


def test_raman_only_polarization_out_raises(sinusoidal_polarizability):
    with pytest.raises(ValueError):
        get_raman_spectrum(sinusoidal_polarizability, _DT,
                           polarization_out=np.array([1.0, 0.0, 0.0]))


def test_raman_window_size_reduces_points(raman_df, sinusoidal_polarizability):
    """window_size (ps) truncates the ACF relative to the full-length default."""
    df_short = get_raman_spectrum(sinusoidal_polarizability, _DT, window_size=1.0)
    assert len(df_short) < len(raman_df)


def test_raman_window_size_too_small_warns(sinusoidal_polarizability):
    """window_size below 3*t_sigma should warn about an undecayed Gaussian window."""
    with pytest.warns(UserWarning, match='window_size'):
        get_raman_spectrum(sinusoidal_polarizability, _DT, t_sigma=1.0, window_size=2.0)


def test_raman_window_size_sufficient_no_warning(sinusoidal_polarizability):
    """window_size at exactly 3*t_sigma should not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        get_raman_spectrum(sinusoidal_polarizability, _DT, t_sigma=1.0, window_size=3.0)


def test_raman_window_size_exceeds_trajectory_raises(sinusoidal_polarizability):
    """An explicit window_size longer than the trajectory should raise ValueError."""
    with pytest.raises(ValueError, match='window_size'):
        get_raman_spectrum(sinusoidal_polarizability, _DT, window_size=20.0)


def test_raman_window_size_default_exceeds_trajectory_raises(sinusoidal_polarizability):
    """A t_sigma whose 5*t_sigma default exceeds the trajectory should raise ValueError."""
    with pytest.raises(ValueError, match='window_size'):
        get_raman_spectrum(sinusoidal_polarizability, _DT, t_sigma=3.0)


@pytest.mark.parametrize('column', ['epsilon_imag', 'conductivity'])
def test_qc_refuses_dielectric_response(sinusoidal_dipole, column):
    df = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP, column='mu')
    with pytest.raises(ValueError, match='fluctuation-dissipation'):
        apply_quantum_correction(df, _TEMP, column)
    with pytest.raises(ValueError, match='fluctuation-dissipation'):
        apply_quantum_correction(df, _TEMP, column, force=True)


def test_qc_refuses_dielectric_tensor_components(sinusoidal_dipole):
    df = get_dielectric_function(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                                 column='mu')
    for column in ['epsilon_imag_xx', 'conductivity_xy']:
        with pytest.raises(ValueError, match='fluctuation-dissipation'):
            apply_quantum_correction(df, _TEMP, column)


@pytest.mark.parametrize('column', ['refractive_index_imag_xx', 'absorption_coefficient_xx'])
def test_qc_refuses_columns_derived_from_dielectric_function(sinusoidal_dipole, column):
    df = get_dielectric_function(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                                 column='mu')
    df = get_absorption_coefficient(get_refractive_index(df))
    assert column in df.columns
    with pytest.raises(ValueError, match='Raman'):
        apply_quantum_correction(df, _TEMP, column)


@pytest.mark.parametrize('temperature', [10, 300, 3000])
def test_ir_spectrum_of_harmonic_oscillator_satisfies_sum_rule(temperature):
    """The classical epsilon_imag of a harmonic oscillator equals the quantum one.

    For a charge q of mass m bound harmonically in a volume V, both the classical and the
    quantum response satisfy the f-sum rule
    int_0^inf omega eps2(omega) d omega = pi n q^2 / (2 eps0 m) with n = 1 / V,
    independent of the temperature and of the frequency of the oscillator.
    """
    from ase.units import _amu as amu_SI
    charge = 1.0  # e
    mass = 2.0  # amu
    frequency = 20.0  # THz
    volume = 1000.0  # Å^3
    omega0 = 2 * np.pi * frequency * 1e12  # rad/s
    # A single trajectory with the thermal mean square displacement kB T / (m omega0^2)
    amplitude = np.sqrt(2 * kB_SI * temperature / (mass * amu_SI)) / omega0 * 1e10  # Å
    t = np.arange(20000) * _DT
    displacement = amplitude * np.cos(2 * np.pi * frequency * t)
    dipole = charge * displacement
    df = DataFrame({'time_ps': t, 'dipole_x': dipole, 'dipole_y': dipole, 'dipole_z': dipole})
    ir = get_ir_spectrum(df, volume=volume, temperature=temperature, column='mu',
                         t_sigma=2.0)
    omega = ir['angular_frequency'].to_numpy() * 1e12  # rad/s
    integral = np.trapezoid(omega * ir['epsilon_imag'].to_numpy(), omega)
    expected = (np.pi * (charge * e_SI) ** 2
                / (2 * eps0_SI * mass * amu_SI * volume * 1e-30))
    assert np.isclose(integral, expected, rtol=1e-2)


@pytest.mark.parametrize('y', [0.1, 1.0, 5.0])
def test_qc_overtone_matches_bose_weighted_sum(y):
    """The overtone factor is the Stokes weight of Q^2 at 2 omega1 over the classical one.

    In units of hbar / (2 m omega1) and k_B T / (m omega1^2), the quantum weight is
    sum_n p_n (n + 1)(n + 2) and the classical one of a Gaussian Q is 2 / y^2.
    """
    from ase.units import _k as kB, _hbar as hbar
    omega = 2 * y * kB * _TEMP / hbar  # rad/s, with y = beta hbar omega / 2
    df = DataFrame({'angular_frequency': [omega * 1e-12], 'raman_overtone': [1.0]})
    result = apply_quantum_correction(df, _TEMP, 'raman_overtone', order='overtone')
    n = np.arange(int(100 / y))
    probability = (1 - np.exp(-y)) * np.exp(-n * y)
    expected = np.sum(probability * (n + 1) * (n + 2)) / (2 / y ** 2)
    assert np.isclose(result['raman_overtone_qm'].iloc[0], expected, rtol=1e-10)


def test_qc_combination_formula(raman_for_qc):
    from ase.units import _k as kB, _hbar as hbar
    result = apply_quantum_correction(raman_for_qc, _TEMP, 'raman_isotropic',
                                      order='combination')
    idx = len(raman_for_qc) // 3
    w = raman_for_qc['angular_frequency'].iloc[idx] * 1e12  # THz → rad/s
    y = hbar * w / (2 * kB * _TEMP)
    expected = (y / (1.0 - np.exp(-y))) ** 2
    actual = (result['raman_isotropic_qm'].iloc[idx]
              / raman_for_qc['raman_isotropic'].iloc[idx])
    assert np.isclose(actual, expected, rtol=1e-10)


def test_ir_3d_derivative_true():
    t = np.arange(_N) * _DT
    sig = np.sin(2 * np.pi * 5e-3 * t)
    dP_df = DataFrame({'time_ps': t, 'dpdt_x': sig, 'dpdt_y': sig, 'dpdt_z': sig})
    df = get_ir_spectrum(dP_df, volume=_VOL, temperature=_TEMP, column='dP')
    assert set(df.columns) == {
        'angular_frequency', 'wavenumber_invcm', 'epsilon_imag', 'conductivity'
    }
    assert np.isfinite(df.values).all()


def test_ir_polarized_isotropic_matches_average(sinusoidal_dipole):
    """Identical signal in all directions: any polarization gives the isotropic result."""
    df_iso = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP, column='mu')
    df_pol = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                             column='mu', polarization=np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(df_iso['epsilon_imag'].to_numpy(),
                               df_pol['epsilon_imag'].to_numpy(), rtol=1e-10)


def test_ir_polarized_anisotropic_selects_component():
    """Polarization along x selects the x component; y gives near-zero for an x-only signal."""
    t = np.arange(_N) * _DT
    sig_x = np.sin(2 * np.pi * 5e-3 * t)
    signal_df = DataFrame({'time_ps': t, 'dipole_x': sig_x, 'dipole_y': np.zeros(_N),
                           'dipole_z': np.zeros(_N)})
    df_x = get_ir_spectrum(signal_df, volume=_VOL, temperature=_TEMP,
                           column='mu', polarization=np.array([1.0, 0.0, 0.0]))
    df_y = get_ir_spectrum(signal_df, volume=_VOL, temperature=_TEMP,
                           column='mu', polarization=np.array([0.0, 1.0, 0.0]))
    assert df_x['epsilon_imag'].max() > df_y['epsilon_imag'].max() * 100


def test_ir_polarized_same_columns(sinusoidal_dipole):
    df = get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                         column='mu', polarization=np.array([1.0, 0.0, 0.0]))
    assert set(df.columns) == {
        'angular_frequency', 'wavenumber_invcm', 'epsilon_imag', 'conductivity'
    }


def test_ir_polarized_invalid_shape(sinusoidal_dipole):
    with pytest.raises(ValueError, match='shape'):
        get_ir_spectrum(sinusoidal_dipole, volume=_VOL, temperature=_TEMP,
                        column='mu', polarization=np.array([1.0, 0.0]))


# ── IR vs dielectric tensor: relative normalization ───────────────────────────

@pytest.fixture
def anisotropic_dipole():
    """Three-component dipole with a distinct frequency and amplitude per direction."""
    t = np.arange(_N) * _DT
    rng = np.random.default_rng(0)
    return DataFrame({
        'time_ps': t,
        'dipole_x': 1.0 * np.sin(2 * np.pi * 5e-3 * t) + 0.1 * rng.normal(size=_N),
        'dipole_y': 0.7 * np.sin(2 * np.pi * 7e-3 * t) + 0.1 * rng.normal(size=_N),
        'dipole_z': 0.4 * np.sin(2 * np.pi * 9e-3 * t) + 0.1 * rng.normal(size=_N),
    })


def test_ir_isotropic_matches_trace_of_dielectric_tensor(anisotropic_dipole):
    """get_ir_spectrum must equal one third of the trace of the dielectric tensor."""
    ir = get_ir_spectrum(anisotropic_dipole, volume=_VOL, temperature=_TEMP, column='mu')
    tensor = get_dielectric_function(anisotropic_dipole, volume=_VOL, temperature=_TEMP,
                                     column='mu', return_real_part=False)
    for prop in ('epsilon_imag', 'conductivity'):
        trace_third = np.mean([tensor[f'{prop}_{lbl}'].to_numpy() for lbl in ('xx', 'yy', 'zz')],
                              axis=0)
        scale = np.max(np.abs(trace_third))
        assert np.allclose(ir[prop].to_numpy(), trace_third, rtol=0.0, atol=1e-10 * scale)


def _project_tensor(tensor, prop, n):
    """Contract the Voigt columns of a dielectric tensor with a direction: n . eps . n."""
    voigt = {'xx': (0, 0), 'yy': (1, 1), 'zz': (2, 2), 'yz': (1, 2), 'xz': (0, 2), 'xy': (0, 1)}
    return sum((1 if a == b else 2) * n[a] * n[b] * tensor[f'{prop}_{lbl}'].to_numpy()
               for lbl, (a, b) in voigt.items())


@pytest.mark.parametrize('n', [np.array([1.0, 0.0, 0.0]),
                               np.array([0.0, 1.0, 0.0]),
                               np.array([0.0, 0.0, 1.0]),
                               np.ones(3) / np.sqrt(3)])
def test_ir_polarized_matches_projected_dielectric_tensor(anisotropic_dipole, n):
    """A polarized spectrum must reproduce the tensor projected on that direction."""
    tensor = get_dielectric_function(anisotropic_dipole, volume=_VOL, temperature=_TEMP,
                                     column='mu', return_real_part=False)
    ir = get_ir_spectrum(anisotropic_dipole, volume=_VOL, temperature=_TEMP,
                         column='mu', polarization=n)
    for prop in ('epsilon_imag', 'conductivity'):
        expected = _project_tensor(tensor, prop, n)
        scale = np.max(np.abs(expected))
        assert np.allclose(ir[prop].to_numpy(), expected, rtol=0.0, atol=1e-10 * scale)


# ── Absolute normalization: Kramers-Kronig static limit ───────────────────────

@pytest.fixture
def exponential_dipole():
    """Single-component dipole with an exponentially decaying ACF (an AR(1) process)."""
    tau = 0.02  # ps, short enough to decay well inside the trajectory
    a = np.exp(-_DT / tau)
    rng = np.random.default_rng(42)
    x = np.zeros(_N)
    noise = rng.normal(size=_N) * np.sqrt(1 - a ** 2)
    for k in range(1, _N):
        x[k] = a * x[k - 1] + noise[k]
    return DataFrame({'time_ps': np.arange(_N) * _DT, 'dipole_x': x, 'dipole_y': 0.0,
                      'dipole_z': 0.0})


def _static_limit(df, column):
    """eps_s - 1 via the Kramers-Kronig relation, (2/pi) * integral of eps_2(w)/w dw."""
    w = df['angular_frequency'].to_numpy() * 1e12  # THz -> rad/s
    y = df[column].to_numpy() / w
    return (2 / np.pi) * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(w))


def test_static_limit_matches_fluctuation_formula(exponential_dipole):
    """The absolute magnitude must satisfy eps_s - 1 = <M^2> / (eps0 V kB T)."""
    mu_SI = exponential_dipole['dipole_x'].to_numpy() * e_SI * 1e-10
    expected = np.var(mu_SI) / (eps0_SI * _VOL * 1e-30 * kB_SI * _TEMP)
    ir = get_ir_spectrum(exponential_dipole, volume=_VOL, temperature=_TEMP, column='mu',
                         polarization=np.array([1.0, 0.0, 0.0]))
    tensor = get_dielectric_function(exponential_dipole, volume=_VOL, temperature=_TEMP,
                                     column='mu', return_real_part=False)
    assert _static_limit(ir, 'epsilon_imag') == pytest.approx(expected, rel=0.02)
    assert _static_limit(tensor, 'epsilon_imag_xx') == pytest.approx(expected, rel=0.02)


def test_ir_dt_from_time_fs_equals_dt_from_time_ps(sinusoidal_dipole):
    """A time_fs column in fs gives the same dt as the same series in time_ps."""
    df_fs = sinusoidal_dipole.rename(columns={'time_ps': 'time_fs'})
    df_fs['time_fs'] = df_fs['time_fs'] * 1e3
    df_ps = get_ir_spectrum(sinusoidal_dipole, column='mu')
    df_from_fs = get_ir_spectrum(df_fs, column='mu')
    np.testing.assert_allclose(df_from_fs['wavenumber_invcm'].to_numpy(),
                               df_ps['wavenumber_invcm'].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(df_from_fs['ir_intensity'].to_numpy(),
                               df_ps['ir_intensity'].to_numpy(), rtol=1e-12)
