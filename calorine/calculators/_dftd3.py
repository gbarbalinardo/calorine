import math
import numbers
from typing import Any

# The fields of the DFT-D3 correction, in the order GPUMD writes them on the `dftd3` line.
DFTD3_KEYS = ('functional', 'potential_cutoff', 'coordination_number_cutoff')


def parse_dftd3(dftd3: dict[str, Any] | None) -> tuple[str, float, float] | None:
    """Validate DFT-D3 settings and return the values in the order GPUMD writes them.

    The functional is returned in lower case, the form in which the extension reads it.

    Parameters
    ----------
    dftd3
        Settings with the keys ``functional``, ``potential_cutoff`` and
        ``coordination_number_cutoff``, or None.

    Returns
    -------
        The three values in the order they take on the ``dftd3`` line, or None.

    Example
    -------
    >>> parse_dftd3(dict(functional='pbe', potential_cutoff=12, coordination_number_cutoff=6))
    ('pbe', 12.0, 6.0)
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
    return (functional.lower(), *cutoffs)
