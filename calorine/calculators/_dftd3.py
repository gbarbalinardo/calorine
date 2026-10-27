import math
import numbers
from typing import Any

from ase.calculators.calculator import Parameters

# The fields of the DFT-D3 correction, in the order GPUMD writes them on the `dftd3` line.
DFTD3_KEYS = ('functional', 'potential_cutoff', 'coordination_number_cutoff')


def parse_dftd3(dftd3: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate DFT-D3 settings and return them in normalized form.

    The functional is returned in lower case, the form in which the extension reads it, and the
    cutoffs as floats.
    The keys follow the order of ``DFTD3_KEYS``.

    Parameters
    ----------
    dftd3
        Settings with the keys ``functional``, ``potential_cutoff`` and
        ``coordination_number_cutoff``, or None.

    Returns
    -------
        The normalized settings, or None.

    Example
    -------
    >>> parse_dftd3(dict(functional='PBE', potential_cutoff=12, coordination_number_cutoff=6))
    {'functional': 'pbe', 'potential_cutoff': 12.0, 'coordination_number_cutoff': 6.0}
    """
    if dftd3 is None:
        return None
    if not isinstance(dftd3, dict):
        raise ValueError(f'dftd3 must be a dict, not {type(dftd3).__name__}.')
    missing = [key for key in DFTD3_KEYS if key not in dftd3]
    unknown = [key for key in dftd3 if key not in DFTD3_KEYS]
    if missing or unknown:
        raise ValueError(f'dftd3 takes the keys {", ".join(DFTD3_KEYS)}; '
                         f'missing: {missing}, unknown: {unknown}.')

    functional = dftd3['functional']
    # CPUNEP checks the name against the parameter table of the extension, and GPUNEP writes it
    # to run.in for GPUMD to check against a table with the same names, all printable ASCII.
    # The extension reports an error as a C string, which ends at a NUL, and pybind11 refuses a
    # lone surrogate.
    if not (isinstance(functional, str) and functional.split() == [functional]
            and functional.isascii() and functional.isprintable()):
        raise ValueError('The functional must be a name of printable ASCII characters without '
                         f'whitespace, not {functional!r}.')

    cutoffs = []
    for key in DFTD3_KEYS[1:]:
        cutoff = dftd3[key]
        if isinstance(cutoff, bool) or not isinstance(cutoff, numbers.Real):
            raise ValueError(f'{key} must be a number, not {cutoff!r}.')
        # A comparison against zero accepts nan and infinity.
        if not math.isfinite(cutoff):
            raise ValueError(f'{key} must be finite, not {cutoff}.')
        if cutoff <= 0:
            raise ValueError(f'{key} must be positive, not {cutoff}.')
        # A Real such as a Fraction writes as 25/2 on the dftd3 line, which GPUMD reads as 25.
        cutoffs.append(float(cutoff))
    return dict(zip(DFTD3_KEYS, (functional.lower(), *cutoffs)))


def dftd3_values(dftd3: dict[str, Any]) -> tuple[str, float, float]:
    """Return normalized DFT-D3 settings as the values of the ``dftd3`` line, in its order."""
    return tuple(dftd3[key] for key in DFTD3_KEYS)


class ParameterCheckMixin:
    """Check the parameters that ``set`` receives, and keep the structure on a change.

    A calculator lists this class ahead of its ASE base class and implements
    ``_check_parameters``.
    """

    def set(self, **kwargs) -> dict[str, Any]:
        """Set parameters as defined by the ASE calculator interface.

        The parameters are checked as on creation, and ``dftd3`` settings are stored in
        normalized form.
        A change discards the results and keeps the attached structure.
        """
        if 'parameters' in kwargs:
            # Merged as Calculator.set merges it, with the other keyword arguments taking
            # precedence over the file, so that the settings of a file are checked as well.
            parameters = Parameters.read(kwargs.pop('parameters'))
            parameters.update(kwargs)
            kwargs = parameters
        kwargs = self._check_parameters(kwargs)
        changed_parameters = super().set(**kwargs)
        if changed_parameters:
            # Calculator.reset would also detach the structure, which CPUNEP reads when a
            # property is requested without one and GPUNEP.run_custom_md reads.
            self.results = {}
        return changed_parameters

    def _check_parameters(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Validate the keyword arguments of ``set`` and return them in normalized form."""
        raise NotImplementedError
