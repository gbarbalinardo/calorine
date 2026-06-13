"""
Tools and helper functions for analyzing dpdt data from GPUMD (``dpdt.out``),
such as computing the imaginary dielectric function, using the Kramers-Kronig
relationship to obtain the real part of the dielectric function.
"""

import numpy as np
import pandas as pd
from ase.units import _k as kB_SI, _e as e_SI, _eps0 as eps0_SI, _c as c_SI

_THz_to_invcm = 1e12 / (c_SI * 100)


def _compute_correlation_function(Z1, Z2):
    """ Normalised cross-correlation; normalisation divides by the number of contributing pairs. """
    N = len(Z1)
    return np.correlate(Z1, Z2, mode='full')[N - 1:] / np.arange(N, 0, -1)


def _gaussian_decay(t, t_sigma):
    """ Gaussian envelope exp(-t^2/2 sigma^2) used as an ACF apodization window. """
    return np.exp(-0.5 * (t / t_sigma) ** 2)


def _psd_from_acf(acf, dt=1):
    """ Power spectral density via even extension of the ACF followed by rfft. """
    signal = np.hstack((acf, acf[:0:-1]))
    fft = dt * np.fft.rfft(signal)
    freqs = 2 * np.pi * np.fft.rfftfreq(len(signal), dt)
    return freqs, fft.real


def get_dielectric_function(dt: float, dpdt: np.ndarray, volume: float,
                            temperature: float, t_sigma: float = None,
                            n_max: int = None):
    r""" Compute the dielectric function tensor by Fourier transforming the
    polarization time derivative from the time to the frequency domain.

    Parameters
    ----------
    dt
        Time between consecutive frames in ps.
    dpdt
        Time derivative of polarization in eÅ/fs, shape ``(N, 3)`` with columns
        ordered as x, y, z.
    volume
        Volume of the cell in Å :math:`^3`.
    temperature
        Temperature in K.
    t_sigma
        Width of the Gaussian window applied to the ACF in the time domain (in
        ps).  Larger values preserve more of the correlation and yield
        sharper spectral features; smaller values act as a stronger apodization,
        smoothing the spectrum.  ``None`` uses the full correlation length
        without windowing.
    n_max
        Maximum number of ACF time lags to use; defaults to 25% of the
        signal length rounded to an even number.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``angular_frequency`` (rad/ps),
        ``wavenumber_invcm`` (:math:`\mathrm{cm}^{-1}`), and the six unique
        components of the symmetric dielectric tensor in Voigt order:
        ``epsilon_imag_xx``, ``epsilon_imag_yy``, ``epsilon_imag_zz``,
        ``epsilon_imag_yz``, ``epsilon_imag_xz``, ``epsilon_imag_xy``,
        followed by the corresponding ``conductivity_*`` columns (S/m).
    """

    dpdt = np.asarray(dpdt)
    if n_max is None:
        n_max = int(2 * len(dpdt) * 0.25) // 2

    D = e_SI * 1e-10 / 1e-15               # eÅ/fs -> A*m
    beta = 1.0 / (kB_SI * temperature)
    volume_SI = volume * 1e-30
    prefactor = beta * D**2 * 1e-12 / volume_SI

    # Voigt-ordered (alpha, beta, label) pairs.
    voigt_pairs = [(0, 0, 'xx'), (1, 1, 'yy'), (2, 2, 'zz'),
                   (1, 2, 'yz'), (0, 2, 'xz'), (0, 1, 'xy')]

    dpdt_c = dpdt - dpdt.mean(axis=0)       # mean-centre each component
    t_acf = dt * np.arange(n_max)           # ps

    eps_cols = {}
    cond_cols = {}
    mask = None

    for a, b, lbl in voigt_pairs:
        if a == b:
            acf = _compute_correlation_function(dpdt_c[:, a], dpdt_c[:, a])
            acf = np.real(acf)[:n_max]
        else:
            acf_ab = _compute_correlation_function(dpdt_c[:, a], dpdt_c[:, b])
            acf_ba = _compute_correlation_function(dpdt_c[:, b], dpdt_c[:, a])
            acf = np.real(acf_ab + acf_ba)[:n_max] / 2

        if t_sigma is not None:
            acf = acf * _gaussian_decay(t_acf, t_sigma=t_sigma)

        # w in rad/ps; S in (eÅ/fs)^2 * ps.
        w, S = _psd_from_acf(acf, dt)

        # Conductivity (S/m): D^2 converts (eÅ/fs)^2 to (A·m)^2; 1e-12 converts ps to s.
        cond = prefactor * S
        # Imaginary dielectric function; w in rad/ps = 1e12 rad/s.
        with np.errstate(divide='ignore', invalid='ignore'):
            eps = cond / (eps0_SI * w * 1e12)

        if mask is None:
            # Use zz (first diagonal hit at lbl=='zz') to set the finite mask.
            f = w / (2 * np.pi)             # THz
            mask = np.isfinite(eps)

        eps_cols[lbl] = eps
        cond_cols[lbl] = cond

    cols = ['angular_frequency', 'wavenumber_invcm']
    data_cols = [w[mask], f[mask] * _THz_to_invcm]
    for _, _, lbl in voigt_pairs:
        cols.append(f'epsilon_imag_{lbl}')
        data_cols.append(eps_cols[lbl][mask])
    for _, _, lbl in voigt_pairs:
        cols.append(f'conductivity_{lbl}')
        data_cols.append(cond_cols[lbl][mask])

    return pd.DataFrame(np.column_stack(data_cols), columns=cols)
