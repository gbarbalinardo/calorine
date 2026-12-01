import copy
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any
from warnings import warn

import numpy as np
from ase.data import chemical_symbols

from calorine.nep.io import write_nepfile as _write_nepfile

NetworkWeights = dict[str, dict[str, np.ndarray]]
DescriptorWeights = dict[tuple[str, str], np.ndarray]
RestartParameters = dict[str, dict[str, dict[str, np.ndarray]]]

# the `model_type` value that each model type corresponds to in `nep.in`
_MODEL_TYPE_TO_INT = {
    'potential': 0,
    'potential_with_charges': 0,
    'dipole': 1,
    'polarizability': 2,
    'temperature': 3,
}

# The `nep.in` keywords that describe the model rather than the training run. These are the
# keywords that the `nep` executable checks against the `nep.txt` header (see
# `Parameters::compare_with_nep_txt` in `src/main_nep/parameters.cu` of GPUMD), plus `mode`,
# which `nep` rejects as an invalid keyword. `Model.write_nepfile` supplies all of them from the
# model and discards any value given for them, so that a value belonging to another model cannot
# reach the file. A supplied `mode` is replaced by `model_type`.
_MODEL_PARAMETERS = (
    'version',
    'model_type',
    'mode',
    'type',
    'cutoff',
    'n_max',
    'basis_size',
    'l_max',
    'neuron',
    'zbl',
    'use_typewise_cutoff_zbl',
    'charge_mode',
    'vdw',
    'charge_vdw',
)

# the factor that the `nep` executable uses when `use_typewise_cutoff_zbl` carries no value
_TYPEWISE_CUTOFF_ZBL_FACTOR_DEFAULT = 0.7

# the values that the `nep` executable assumes for fields missing from the `l_max` line,
# `L_max`, `has_q_222`, `has_q_1111`, `has_q_112`, `has_q_123`, `has_q_233` and `has_q_134`
_L_MAX_NEP_DEFAULTS = (4, 1, 0, 0, 0, 0, 0)

# an integer as `nep` reads it with `strtol(..., 0)`, in hexadecimal, octal or decimal notation
_C_INTEGER = re.compile(r'([+-]?)(?:0[xX]([0-9a-fA-F]+)|(0[0-7]*)|([1-9][0-9]*))')


def _nepfile_tokens(value: Any) -> list[str]:
    """Returns the value of a ``nep.in`` keyword as the list of whitespace separated tokens
    that it is written as, so that values read from a file can be compared with values taken
    from a model irrespective of how either is represented in Python.

    Parameters
    ----------
    value
        Value of a single ``nep.in`` keyword.
    """
    if isinstance(value, str):
        return value.split()
    if isinstance(value, Iterable):
        return [f'{v}' for v in value]
    return [f'{value}']


def _check_l_max_4b(l_max_4b: int | None) -> None:
    """Raises a ValueError unless ``l_max_4b`` is ``None`` or the integer 0 or 2.

    `nep` writes the four-body term to ``nep.txt`` as a flag of 0 or 2, and no ``nep.in``
    agrees with a ``nep.txt`` holding any other value.
    """
    if l_max_4b is None:
        return
    if isinstance(l_max_4b, bool) or not isinstance(l_max_4b, (int, np.integer)) \
            or l_max_4b not in (0, 2):
        raise ValueError(f'l_max_4b must be 0 or 2; got {l_max_4b!r}.')


def _check_l_max_5b(l_max_5b: int | None) -> None:
    """Raises a ValueError unless ``l_max_5b`` is ``None`` or a non-negative integer."""
    if l_max_5b is None:
        return
    if isinstance(l_max_5b, bool) or not isinstance(l_max_5b, (int, np.integer)) \
            or l_max_5b < 0:
        raise ValueError(f'l_max_5b must be a non-negative integer; got {l_max_5b!r}.')


def _same_nepfile_value(supplied: Any, model_value: Any) -> bool:
    """Returns whether two values of a ``nep.in`` keyword agree, comparing token by token and
    numerically where both tokens are numbers, so that e.g. ``6`` and ``6.0`` agree.

    Parameters
    ----------
    supplied
        Value to check, typically read from an existing ``nep.in`` file.
    model_value
        Value taken from the model, or ``None`` if the model does not set this keyword.
    """
    if model_value is None:
        return False
    left = _nepfile_tokens(supplied)
    right = _nepfile_tokens(model_value)
    if len(left) != len(right):
        return False
    for token_left, token_right in zip(left, right):
        if token_left == token_right:
            continue
        try:
            value_left, value_right = float(token_left), float(token_right)
        except ValueError:
            return False
        if abs(value_left - value_right) > 1e-6 * (abs(value_left) + abs(value_right)):
            return False
    return True


def _c_integer(token: str) -> int | None:
    """Returns a ``nep.in`` field as the integer ``nep`` reads it, or ``None`` if ``nep``
    rejects it.

    Parameters
    ----------
    token
        Field to parse.
    """
    match = _C_INTEGER.fullmatch(token)
    if match is None:
        return None
    sign, hexadecimal, octal, decimal = match.groups()
    if hexadecimal is not None:
        number = int(hexadecimal, 16)
    elif octal is not None:
        number = int(octal, 8)
    else:
        number = int(decimal)
    return -number if sign == '-' else number


def _l_max_as_read_by_nep(value: Any) -> list[int] | None:
    """Returns the ``l_max`` line of ``nep.in`` as ``nep`` reads it, padded with its defaults
    and with the four-body flag reduced to 0 or 1, or ``None`` if ``nep`` rejects a field.

    Parameters
    ----------
    value
        Value of the ``l_max`` keyword.
    """
    fields = [_c_integer(token) for token in _nepfile_tokens(value)]
    if not fields or None in fields:
        return None
    fields += _L_MAX_NEP_DEFAULTS[len(fields):]
    fields[1] = int(bool(fields[1]))
    return fields


def _format_nepfile_value(value: Any) -> str:
    """Returns the value of a ``nep.in`` keyword as it is written to file, for use in messages.

    Parameters
    ----------
    value
        Value of a single ``nep.in`` keyword.
    """
    return ' '.join(_nepfile_tokens(value))


def _get_restart_contents(filename: str) -> tuple[list[float], list[float],
                                                  list[float] | None]:
    """Parses a ``nep.restart`` file, and returns an unformatted list of the
    mean and standard deviation for all model parameters, and the energy references.
    Intended to be used by the :py:meth:`~Model.read_restart` function.

    A file in format 1 holds the tokens ``nep_restart``, ``energy_reference <count>
    <values>``, ``parameters <count>`` and the pairs of mean and standard deviation, which are
    read as tokens regardless of the lines, as ``read_nep_restart_file`` of GPUMD reads them.
    The energy references are ``None`` for a legacy file, which has no header.

    Parameters
    ----------
    filename
        input file name
    """
    mu = []     # Mean
    sigma = []  # Standard deviation
    with open(filename) as f:
        text = f.read()
    if text.split(maxsplit=1)[:1] == ['nep_restart']:
        return _get_format_1_restart_contents(filename, text.split())
    lines = text.splitlines()
    energy_reference = None
    for k, line in enumerate(lines):
        flds = line.split()
        if len(flds) == 0:
            raise IOError(f'Empty line number {k}')
        if len(flds) == 2:
            mu.append(float(flds[0]))
            sigma.append(float(flds[1]))
        else:
            raise IOError(f'Failed to parse line {k} from {filename}')
    return mu, sigma, energy_reference


def _get_format_1_restart_contents(filename: str, tokens: list[str]
                                   ) -> tuple[list[float], list[float], list[float]]:
    """Returns the mean and standard deviation of the parameters and the energy references
    from the tokens of a ``nep.restart`` file in format 1, see :func:`_get_restart_contents`.
    """
    def fail(problem):
        raise IOError(f'Failed to parse {filename}; {problem}')

    def get_count(index, name):
        if len(tokens) < index + 2 or tokens[index] != name or not tokens[index + 1].isdigit():
            fail(f'expected "{name} <count>"')
        return int(tokens[index + 1])

    n_references = get_count(1, 'energy_reference')
    references = tokens[3:3 + n_references]
    if len(references) != n_references or not all(
            _DECIMAL_NUMBER.fullmatch(value) and np.isfinite(float(value))
            for value in references):
        fail(f'expected {n_references} finite energy references')
    energy_reference = [float(value) for value in references]
    start = 3 + n_references
    n_parameters = get_count(start, 'parameters')
    values = tokens[start + 2:]
    if len(values) != 2 * n_parameters:
        fail(f'expected {n_parameters} pairs of mean and standard deviation, found '
             f'{len(values)} values')
    if not all(_is_block_value(value) for value in values):
        fail('expected finite decimal values of the mean and standard deviation')
    mu, sigma = [float(value) for value in values[::2]], [float(value) for value in values[1::2]]
    if min(sigma, default=0) < 0:
        fail('the standard deviation must be non-negative')
    return mu, sigma, energy_reference


def _write_lines(filename: str, lines: list[str]) -> None:
    """Writes `lines` to `filename`, each followed by a line break."""
    with open(filename, 'w') as f:
        f.write(''.join(f'{line}\n' for line in lines))


def _parse_nep_version(token: str) -> int:
    """Extracts the integer NEP version from a header token such as ``nep4``."""
    return int(token.replace('nep', '').split('_')[0])


def _require_nep4(version: int) -> None:
    """Raises a ValueError unless `version` is 4, the only version calorine supports."""
    if version != 4:
        raise ValueError(
            f'Unsupported NEP version {version}; only NEP4 models are supported.'
        )


def _get_network_architecture(filename: str) -> tuple[str, int]:
    """Returns the model type and the number of neurons in the second hidden layer, 0 for a
    single hidden layer, reading only the header of a ``nep.txt`` file.

    Parameters
    ----------
    filename
        Name of a file in ``nep.txt`` format.
    """
    if _is_format_1(filename):
        header = _get_nep_header(filename)
        return header['model_type'], header['ANN'][1]
    model_type = _get_nep_header(filename)['model_type']
    with open(filename) as f:
        f.readline()
        for line in f:
            fields = line.split()
            if len(fields) < 2:
                # the parameter values that follow the header take one field per line
                break
            if fields[0] == 'ANN' and len(fields) > 2 and fields[2].isdigit():
                # a malformed value is left to the reader of the file, which reports the line
                return model_type, int(fields[2])
    return model_type, 0


def _require_cpu_support(filename: str) -> None:
    """Raises a ValueError if ``filename`` holds a model that the CPU implementation cannot
    evaluate.

    The extension built from ``src/nepy`` raises a RuntimeError on a model with two hidden
    layers, naming the header line instead of the architecture.

    Parameters
    ----------
    filename
        Name of a file in ``nep.txt`` format.
    """
    _, n_neuron_second_layer = _get_network_architecture(filename)
    if n_neuron_second_layer > 0:
        raise ValueError(f'{filename} holds a model with two hidden layers, which the CPU '
                         'implementation of calorine does not support.')


def _get_nep_header(filename: str) -> dict:
    """Reads only the first line of a ``nep.txt`` file and returns the entries of the header
    dict that it determines.
    Cheaper than :func:`_get_nep_contents`, which parses every parameter.

    A file in format 1 identifies the model by its ``model`` field, which
    :func:`_get_format_1_header` reads.

    Parameters
    ----------
    filename
        input file name
    """
    if _is_format_1(filename):
        return _get_format_1_header(filename)
    with open(filename) as f:
        first_line = f.readline()
    flds = first_line.split()
    if not flds or not flds[0].startswith('nep'):
        raise ValueError(f'Invalid model file: {filename}')
    return _parse_first_line(flds)


# the first tokens of the legacy format that GPUMD and the C++ backend read, with the model
# type, the charge mode and the van der Waals flag of `Model` and whether a zbl line follows
_LEGACY_MODELS = {
    'nep4': ('potential', 0, False, False),
    'nep4_zbl': ('potential', 0, False, True),
    'nep4_temperature': ('temperature', 0, False, False),
    'nep4_zbl_temperature': ('temperature', 0, False, True),
    'nep4_charge1': ('potential_with_charges', 1, False, False),
    'nep4_zbl_charge1': ('potential_with_charges', 1, False, True),
    'nep4_charge2': ('potential_with_charges', 2, False, False),
    'nep4_zbl_charge2': ('potential_with_charges', 2, False, True),
    'nep4_dipole': ('dipole', 0, False, False),
    'nep4_polarizability': ('polarizability', 0, False, False),
    'nep4_vdw': ('potential', 0, True, False),
    'nep4_zbl_vdw': ('potential', 0, True, True),
    'nep4_charge_vdw': ('potential_with_charges', 2, True, False),
    'nep4_zbl_charge_vdw': ('potential_with_charges', 2, True, True),
}


def _get_legacy_model(token: str) -> tuple[str, int, bool, bool]:
    """Returns the entry of :data:`_LEGACY_MODELS` for the first token of a ``nep.txt`` file
    in the legacy format."""
    _require_nep4(_parse_nep_version(token))
    if token not in _LEGACY_MODELS:
        raise ValueError(f'{token} is an unsupported NEP model.')
    return _LEGACY_MODELS[token]


# the model types of the `model` field of format 1, with the model type, the charge mode and
# the van der Waals flag of `Model`
_FORMAT_1_MODELS = {
    'nep': ('potential', 0, False),
    'nep_temperature': ('temperature', 0, False),
    'qnep1': ('potential_with_charges', 1, False),
    'qnep2': ('potential_with_charges', 2, False),
    'nep_dipole': ('dipole', 0, False),
    'nep_polarizability': ('polarizability', 0, False),
    'nep_vdw': ('potential', 0, True),
    'qnep2_vdw': ('potential_with_charges', 2, True),
}
_FORMAT_1_MODEL_NAMES = {value: name for name, value in _FORMAT_1_MODELS.items()}

# the fields and blocks of format 1, which `nep_model_format.md` in `potentials/nep/` of GPUMD
# describes
_FORMAT_1_FIELDS = ('format_version', 'model', 'cutoff', 'n_max', 'basis_size', 'l_max', 'ann',
                    'energy_reference', 'zbl')
_FORMAT_1_BLOCKS = ('parameters', 'q_scaler', 'zbl_parameters')


# the elements of format 1, which GPUMD takes from H to Pu
_N_FORMAT_1_ELEMENTS = 94

# a decimal number as GPUMD reads the numbers of format 1
_DECIMAL_NUMBER = re.compile(r'[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')

# the largest value in single precision, compared in double precision as GPUMD compares it
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _parse_double(token: str) -> float | None:
    """Returns the value of `token` as ``NEP_File::parse_double`` of GPUMD reads it, a finite
    decimal number that does not round to zero unless it is zero, or ``None``."""
    if not _DECIMAL_NUMBER.fullmatch(token):
        return None
    value = float(token)
    is_nonzero = any(digit in '123456789' for digit in re.split('[eE]', token)[0])
    if not np.isfinite(value) or (value == 0 and is_nonzero):
        return None
    return value


def _is_float_value(value: float) -> bool:
    """Returns whether `value` converts to single precision as ``to_float`` of GPUMD requires,
    in range and not rounding to zero unless it is zero."""
    return abs(value) <= _FLOAT32_MAX and (value == 0 or np.float32(value) != 0)


def _is_block_value(token: str) -> bool:
    """Returns whether `token` is a value of a block of format 1, a decimal number that GPUMD
    reads in single precision."""
    value = _parse_double(token)
    return value is not None and _is_float_value(value)


def _is_format_1(filename: str) -> bool:
    """Returns whether ``filename`` holds a ``nep.txt`` file in format 1, whose first token is
    ``nep`` instead of a legacy token such as ``nep4_zbl``.

    Parameters
    ----------
    filename
        input file name
    """
    with open(filename) as f:
        flds = f.readline().split()
    return bool(flds) and flds[0].lower() == 'nep'


def _read_format_1_types(filename: str, first_line: str) -> tuple[str, ...]:
    """Returns the species of the first line of a file in format 1,
    ``nep <number of species> <species>``, with the symbols of the elements.

    Parameters
    ----------
    filename
        input file name, for the messages
    first_line
        first line of the file
    """
    flds = first_line.split('#')[0].split()
    if len(flds) < 3 or flds[0].lower() != 'nep':
        raise ValueError(f'Invalid model file {filename}; the first line must be '
                         '"nep <number of species> <species>"')
    elements = {symbol.lower(): symbol for symbol in chemical_symbols[1:_N_FORMAT_1_ELEMENTS + 1]}
    types = tuple(elements.get(token.lower(), token) for token in flds[2:])
    unknown = [symbol for symbol in types if symbol not in elements.values()]
    if unknown:
        raise ValueError(f'Invalid model file {filename}; unknown elements {unknown}')
    if (not flds[1].isdigit() or int(flds[1]) != len(types)
            or len(set(types)) != len(types)):
        raise ValueError(f'Invalid model file {filename}; the first line must list '
                         f'{flds[1]} distinct species, got {" ".join(types)}')
    return types


def _get_format_1_header(filename: str) -> dict:
    """Returns the entries of the header dict that the first line and the fields ``model`` and
    ``ann`` of a file in format 1 determine, as :func:`_get_nep_header` does.

    The fields are read up to the first block.
    A file without both fields there is read in full, which finds a field that follows the
    blocks and reports a malformed one.

    Parameters
    ----------
    filename
        input file name
    """
    fields = {}
    with open(filename) as f:
        types = _read_format_1_types(filename, f.readline())
        for line in f:
            flds = line.split('#')[0].split()
            if not flds:
                continue
            if flds[0] == '@':
                break
            fields.setdefault(flds[0].lower(), flds[1:])
            if 'model' in fields and 'ann' in fields:
                break
    model = ' '.join(fields.get('model', [])).lower()
    ann = fields.get('ann', [])
    if (model not in _FORMAT_1_MODELS or len(ann) != 2
            or not all(re.fullmatch('[0-9]+', value) for value in ann)):
        return _get_format_1_contents(filename)[0]
    model_type, charge_mode, vdw = _FORMAT_1_MODELS[model]
    return dict(version=4, types=types, model_type=model_type, charge_mode=charge_mode,
                vdw=vdw, model_token=model, ANN=tuple(map(int, ann)))


def _get_block_values(filename: str, block: str, count: int, tokens: list[str],
                      line_numbers: list[int]) -> list[float]:
    """Returns the values of a block of format 1, which must satisfy :func:`_is_block_value`.

    The values are checked together, and one by one only to report the first value that fails.

    Parameters
    ----------
    filename
        input file name, for the messages
    block
        name of the block
    count
        number of values of the block
    tokens
        values of the block as read from the file
    line_numbers
        line number of each token
    """
    if all(map(_DECIMAL_NUMBER.fullmatch, tokens)):
        values = np.array(tokens, dtype=float)
        is_in_range = np.abs(values) <= _FLOAT32_MAX
        rounds_to_zero = np.where(is_in_range, values, 1).astype(np.float32) == 0
        if is_in_range.all() and all(
                _is_block_value(tokens[index]) for index in np.flatnonzero(rounds_to_zero)):
            return values.tolist()
    index = next(index for index, token in enumerate(tokens) if not _is_block_value(token))
    raise ValueError(f'Invalid model file {filename}; block {block} holds {index} instead of '
                     f'{count} values, followed by "{tokens[index]}" (line '
                     f'{line_numbers[index]})')


def _read_format_1_records(filename: str, lines: list[str] | None = None
                           ) -> tuple[tuple[str, ...], dict[str, list[str]],
                                      dict[str, list[float]]]:
    """Reads a ``nep.txt`` file in format 1 and returns the species, the fields and the blocks.

    The first line is ``nep <number of species> <species>``.
    Every other line holds a field, ``<name> <values>``, a block marker, ``@ <name> <count>``,
    or values of the block that precedes it.
    Names and species are case-insensitive, and ``#`` starts a comment.
    The species are returned with the symbols of the elements, which GPUMD takes from H to Pu,
    and the values of the blocks must be finite decimal numbers in the range of single
    precision, as GPUMD reads them.

    Parameters
    ----------
    filename
        input file name
    lines
        lines of the file, which are read from ``filename`` if not given
    """
    if lines is None:
        with open(filename) as f:
            lines = f.read().splitlines()
    types = _read_format_1_types(filename, lines[0] if lines else '')
    fields, blocks = {}, {}
    block, count, tokens, line_numbers = None, 0, [], []
    for k, line in enumerate(lines[1:], start=2):
        flds = line.split('#')[0].split()
        if not flds:
            continue
        if block is not None and len(tokens) < count:
            tokens.extend(flds)
            line_numbers.extend([k] * len(flds))
            if len(tokens) >= count:
                blocks[block] = _get_block_values(filename, block, count, tokens, line_numbers)
                if len(tokens) > count:
                    raise ValueError(f'Invalid model file {filename}; block {block} holds more '
                                     f'than {count} values (line {k})')
            continue
        name = (flds[1] if flds[0] == '@' and len(flds) > 1 else flds[0]).lower()
        if name in fields or name in blocks:
            raise ValueError(f'Invalid model file {filename}; {name} appears twice (line {k})')
        if flds[0] == '@':
            if len(flds) != 3 or name not in _FORMAT_1_BLOCKS or not flds[2].isdigit():
                raise ValueError(f'Invalid model file {filename}; malformed block marker '
                                 f'"{line.strip()}" (line {k})')
            block, count, tokens, line_numbers = name, int(flds[2]), [], []
            blocks[block] = []
        elif name in _FORMAT_1_FIELDS:
            fields[name] = flds[1:]
        else:
            raise ValueError(f'Invalid model file {filename}; unknown field {flds[0]} '
                             f'(line {k})')
    if block is not None and len(tokens) < count:
        _get_block_values(filename, block, count, tokens, line_numbers)
        raise ValueError(f'Invalid model file {filename}; block {block} holds '
                         f'{len(tokens)} instead of {count} values')
    return types, fields, blocks


def _check_format_1_zbl(filename: str, zbl: tuple[float, ...], table: list[float]) -> None:
    """Raises a ValueError for ZBL cutoffs that format 1 does not allow.

    Each pair requires ``0 <= inner < outer``, the cutoffs ``0 0`` of a flexible ZBL potential
    take no factor, and a typewise factor is at least 0.5, as ``NEP_Model_File::read_zbl`` of
    GPUMD checks after the conversion to single precision.
    """
    zbl = np.float32(zbl)
    if _is_flexible_zbl(zbl):
        if len(zbl) == 3:
            raise ValueError(f'Invalid model file {filename}; flexible ZBL takes no cutoff '
                             'factor')
        # read_model reports a table of another size
        rows = np.reshape(table[:len(table) - len(table) % _N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR],
                          (-1, _N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR)).astype(np.float32)
        if np.any((rows[:, 0] < 0) | (rows[:, 1] <= rows[:, 0])):
            raise ValueError(f'Invalid model file {filename}; each row of zbl_parameters '
                             'requires 0 <= inner < outer')
    elif not 0 <= zbl[0] < zbl[1]:
        raise ValueError(f'Invalid model file {filename}; zbl requires 0 <= inner < outer')
    elif len(zbl) == 3 and zbl[2] < 0.5:
        raise ValueError(f'Invalid model file {filename}; the zbl cutoff factor must be at '
                         'least 0.5')


# the largest neighbor count that GPUMD reads
_INT_MAX = 2**31 - 1


def _read_format_1_fields(filename: str, fields: dict[str, list[str]], n_types: int) -> dict:
    """Returns the cutoffs, the descriptor and network sizes, the energy references and the ZBL
    cutoffs of a file in format 1, which ``NEP_Model_File`` of GPUMD reads with the ranges and
    the precision checked here.

    Parameters
    ----------
    filename
        input file name, for the messages
    fields
        fields of the file as returned by :func:`_read_format_1_records`
    n_types
        number of species
    """
    def fail(problem):
        raise ValueError(f'Invalid model file {filename}; {problem}')

    def get_values(name, minimum, maximum):
        values = fields[name]
        if not minimum <= len(values) <= maximum:
            expected = (str(minimum) if minimum == maximum
                        else f'{minimum} or {maximum}' if maximum == minimum + 1
                        else f'{minimum} to {maximum}')
            fail(f'{name} line must have {expected} entries, got {len(values)}')
        return values

    def read_integer(name, index, minimum, maximum):
        token = fields[name][index]
        if not re.fullmatch('[0-9]+', token) or not minimum <= int(token) <= maximum:
            fail(f'{name} requires an integer in [{minimum}, {maximum}], got {token}')
        return int(token)

    def read_float(name, index):
        value = _parse_double(fields[name][index])
        if value is None or not _is_float_value(value):
            fail(f'invalid float value in {name}, got {fields[name][index]}')
        return value

    cutoff = get_values('cutoff', 4, 2 * n_types + 2)
    n_cutoffs = 1 if len(cutoff) == 4 else n_types
    if len(cutoff) != 2 * n_cutoffs + 2:
        fail('cutoff requires two radii or one pair per species, followed by two neighbor '
             'counts')
    radii = [read_float('cutoff', index) for index in range(2 * n_cutoffs)]
    for radial, angular in np.float32(radii).reshape(-1, 2):
        if not 3 <= angular <= radial <= 100:
            fail('cutoff requires 3 <= angular <= radial <= 100 Å')
    counts = [read_integer('cutoff', index, 0, _INT_MAX)
              for index in range(2 * n_cutoffs, 2 * n_cutoffs + 2)]
    get_values('n_max', 2, 2)
    get_values('basis_size', 2, 2)
    l_max = get_values('l_max', 3, 7)
    get_values('ann', 2, 2)
    values = dict(
        cutoff=tuple(radii) + tuple(map(float, counts)),
        n_max=(read_integer('n_max', 0, 0, 15), read_integer('n_max', 1, 0, 14)),
        basis_size=(read_integer('basis_size', 0, 0, 16), read_integer('basis_size', 1, 0, 16)),
        l_max=(read_integer('l_max', 0, 2, 8),) + tuple(
            read_integer('l_max', index, 0, 2 if index == 1 else 1)
            for index in range(1, len(l_max))),
        ANN=(read_integer('ann', 0, 1, _MAX_NEURON), read_integer('ann', 1, 0, 120)),
    )
    if values['ANN'][0] > 120 and values['ANN'][1] > 0:
        fail('ann allows at most 120 neurons per layer with two hidden layers')
    if values['l_max'][1] == 1:
        fail('the q_222 value in l_max must be 0 or 2')
    if 'energy_reference' in fields:
        energy_reference = get_values('energy_reference', n_types, n_types)
        values['energy_reference'] = [_parse_double(token) for token in energy_reference]
        if None in values['energy_reference']:
            fail(f'invalid double value in energy_reference, got {" ".join(energy_reference)}')
    if 'zbl' in fields:
        get_values('zbl', 2, 3)
        values['zbl'] = tuple(read_float('zbl', index) for index in range(len(fields['zbl'])))
    return values


def _get_format_1_contents(filename: str, lines: list[str] | None = None
                           ) -> tuple[dict, list[float]]:
    """Parses a ``nep.txt`` file in format 1 and returns the header dict and the parameters,
    as :func:`_get_nep_contents` does.

    The parameters are the values of the blocks ``parameters``, ``q_scaler`` and
    ``zbl_parameters`` in this order, whose numbers of values the entry ``block_sizes`` of the
    header holds.

    Parameters
    ----------
    filename
        input file name
    lines
        lines of the file, which are read from ``filename`` if not given
    """
    types, fields, blocks = _read_format_1_records(filename, lines)
    for name in ('format_version', 'model', 'cutoff', 'n_max', 'basis_size', 'l_max', 'ann'):
        if name not in fields:
            raise ValueError(f'Invalid model file {filename}; {name} line is missing')
    if fields['format_version'] != ['1']:
        raise ValueError(f'Invalid model file {filename}; unsupported format_version '
                         f'{" ".join(fields["format_version"])}')
    model = ' '.join(fields['model']).lower()
    if len(fields['model']) != 1 or model not in _FORMAT_1_MODELS:
        raise ValueError(f'Invalid model file {filename}; unsupported model {model}')
    model_type, charge_mode, vdw = _FORMAT_1_MODELS[model]
    values = _read_format_1_fields(filename, fields, len(types))
    data = dict(
        version=4,
        types=types,
        model_type=model_type,
        charge_mode=charge_mode,
        vdw=vdw,
        model_token=model,
        **{name: values[name] for name in ('cutoff', 'n_max', 'basis_size', 'l_max', 'ANN')},
    )
    is_tensor_model = model_type in ('dipole', 'polarizability')
    if model in ('qnep1', 'qnep2') and len(data['cutoff']) != 4:
        raise ValueError(f'Invalid model file {filename}; a {model} model requires uniform '
                         'cutoffs')
    if 'zbl' in fields:
        if is_tensor_model:
            raise ValueError(f'Invalid model file {filename}; a {model_type} model has no zbl')
        data['zbl'] = values['zbl']
        _check_format_1_zbl(filename, data['zbl'], blocks.get('zbl_parameters', []))
    if 'zbl_parameters' in blocks and not _is_flexible_zbl(data.get('zbl')):
        raise ValueError(f'Invalid model file {filename}; block zbl_parameters requires flexible '
                         'ZBL')
    if is_tensor_model:
        if 'energy_reference' in fields:
            raise ValueError(f'Invalid model file {filename}; a {model_type} model has no '
                             'energy_reference')
    else:
        if 'energy_reference' not in fields:
            raise ValueError(f'Invalid model file {filename}; energy_reference line is missing')
        data['energy_reference'] = dict(zip(types, values['energy_reference']))
    for name in ('parameters', 'q_scaler'):
        if name not in blocks:
            raise ValueError(f'Invalid model file {filename}; block {name} is missing')
    data['block_sizes'] = {name: len(blocks.get(name, [])) for name in _FORMAT_1_BLOCKS}
    parameters = [value for name in _FORMAT_1_BLOCKS for value in blocks.get(name, [])]
    return data, parameters


def _parse_first_line(flds: list[str]) -> dict:
    """Parses the first line of a ``nep.txt`` file into the version, the species, the model
    type, the charge mode, the van der Waals flag and the model token.

    Parameters
    ----------
    flds
        First line of a NEP file, split by white space.
    """
    model_type, charge_mode, vdw, _ = _get_legacy_model(flds[0])
    return dict(
        version=4,
        types=flds[2:],
        model_type=model_type,
        charge_mode=charge_mode,
        vdw=vdw,
        model_token=flds[0],
    )


def _check_model_is_supported(header: dict) -> None:
    """Raises a :class:`ValueError` for a combined charge and van der Waals model, which the
    C++ backend reports only as an unsupported model.

    Parameters
    ----------
    header
        Header dict as returned by :func:`_get_nep_header` or :func:`_get_nep_contents`.
    """
    if header['vdw'] and header['charge_mode'] != 0:
        raise ValueError(
            'Combined charge and van der Waals NEP models (``model qnep2_vdw`` in format 1, '
            '``nep4_charge_vdw`` and ``nep4_zbl_charge_vdw`` in the legacy format) are not '
            'supported.'
        )


def _get_nep_contents(filename: str) -> tuple[dict, list[float]]:
    """Parses a ``nep.txt`` file, and returns a dict describing the header
    and an unformatted list of all model parameters.
    Intended to be used by the :func:`read_model <calorine.nep.read_model>` function.

    Parameters
    ----------
    filename
        input file name
    """
    if _is_format_1(filename):
        return _get_format_1_contents(filename)
    # parse file and split header and parameters
    header = []
    parameters = []
    nheader = 6  # nep4, cutoff, n_max, basis_size, l_max, ANN, and an optional zbl row
    with open(filename) as f:
        for k, line in enumerate(f.readlines()):
            flds = line.split()
            if len(flds) == 0:
                raise IOError(f'Empty line number {k}')
            if k == 0 and flds[0].startswith('nep') and _get_legacy_model(flds[0])[3]:
                nheader += 1
            if k < nheader:
                header.append(tuple(flds))
            elif len(flds) == 1:
                parameters.append(float(flds[0]))
            else:
                raise IOError(f'Failed to parse line {k} from {filename}')
    # compile data from the header into a dict
    data = {}
    for flds in header:
        if flds[0] in ['cutoff', 'zbl']:
            data[flds[0]] = tuple(map(float, flds[1:]))
        elif flds[0] in ['n_max', 'l_max', 'ANN', 'basis_size']:
            data[flds[0]] = tuple(map(int, flds[1:]))
        elif flds[0].startswith('nep'):
            data.update(_parse_first_line(flds))
        else:
            raise ValueError(f'Unknown field: {flds[0]}')
    return data, parameters


def _sort_descriptor_parameters(parameters: list[float],
                                types: list[str],
                                n_max_radial: int,
                                n_basis_radial: int,
                                n_max_angular: int,
                                n_basis_angular: int,
                                pair_major: bool = False) -> tuple[DescriptorWeights,
                                                                   DescriptorWeights]:
    """Reads a list of descriptors parameters and sorts them into two
    appropriately structured `dicts`, one for radial and one for angular descriptor weights.
    Intended to be used by the :func:`read_model <calorine.nep.read_model>` function.

    Format 1 stores the radial and then the angular parameters with the pair of species first
    (`pair_major`), as arrays of shape ``(n_types, n_types, n_max + 1, n_basis + 1)``.
    The legacy format stores them with the pair of species last.
    """
    n_types = len(types)
    if pair_major:
        n_radial = n_types**2 * (n_max_radial + 1) * (n_basis_radial + 1)
        radial = np.reshape(parameters[:n_radial],
                            (n_types, n_types, n_max_radial + 1, n_basis_radial + 1))
        angular = np.reshape(parameters[n_radial:],
                             (n_types, n_types, n_max_angular + 1, n_basis_angular + 1))
        pairs = list(product(range(n_types), repeat=2))
        return ({(types[i], types[j]): radial[i, j] for i, j in pairs},
                {(types[i], types[j]): angular[i, j] for i, j in pairs})
    # split up descriptor by chemical species and radial/angular
    n = len(parameters) // (n_types * n_types)

    m = (n_max_radial + 1) * (n_basis_radial + 1)
    descriptor_weights = parameters.reshape((n, n_types * n_types)).T
    descriptor_weights_radial = descriptor_weights[:, :m]
    descriptor_weights_angular = descriptor_weights[:, m:]

    # add descriptors to data dict
    radial_descriptor_weights = {}
    angular_descriptor_weights = {}
    m = -1
    for i, j in product(range(n_types), repeat=2):
        m += 1
        s1, s2 = types[i], types[j]
        radial_descriptor_weights[(s1, s2)] = descriptor_weights_radial[m, :].reshape(
            (n_max_radial + 1, n_basis_radial + 1)
        )
        angular_descriptor_weights[(s1, s2)] = descriptor_weights_angular[m, :].reshape(
            (n_max_angular + 1, n_basis_angular + 1)
        )
    return radial_descriptor_weights, angular_descriptor_weights


# inner and outer cutoff followed by the eight coefficients of the screening function
_N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR = 10


def _is_flexible_zbl(zbl: Sequence[float] | None) -> bool:
    """Returns whether the ZBL cutoffs mark a flexible ZBL potential, which GPUMD writes as
    ``zbl 0 0`` and recognizes by both cutoffs being zero."""
    return zbl is not None and zbl[0] == 0 and zbl[1] == 0


def _flexible_zbl_pairs(types: Sequence[str]) -> list[tuple[str, str]]:
    """Returns the pairs of species in the order of the flexible ZBL table in ``nep.txt``,
    which is 1-1, 1-2, ..., 1-n, 2-2, ..., n-n as read by ``src/force/nep.cu`` of GPUMD."""
    return [(types[i], types[j]) for i in range(len(types)) for j in range(i, len(types))]


def _flexible_zbl_rows(types: Sequence[str],
                       zbl_parameters: dict[tuple[str, str], np.ndarray] | None,
                       ) -> list[np.ndarray]:
    """Returns the rows of a flexible ZBL table in the order of :func:`_flexible_zbl_pairs`,
    taking each pair in either order of its species, and raises if one is missing or malformed.
    """
    if zbl_parameters is None:
        raise ValueError('A model with zbl (0, 0) has a flexible ZBL potential, whose '
                         'parameters have to be set in zbl_parameters.')
    rows = []
    for s1, s2 in _flexible_zbl_pairs(types):
        row = zbl_parameters.get((s1, s2), zbl_parameters.get((s2, s1)))
        if row is None:
            raise ValueError(f'zbl_parameters has no entry for the pair {s1}-{s2}.')
        row = np.asarray(row, dtype=float)
        if row.shape != (_N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR,):
            raise ValueError(f'zbl_parameters must hold {_N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR} '
                             f'values for each pair, got shape {row.shape} for {s1}-{s2}.')
        rows.append(row)
    return rows


def _number_of_output_biases(is_model_with_charges: bool) -> int:
    """Returns the number of output-layer bias values in a single network pass.

    This is the trailing block of a network pass in ``nep.txt`` and ``nep.restart``,
    counted per pass rather than per file. A polarizability model runs two passes and
    therefore carries twice this many bias values in total, while every other model
    type carries exactly this many.

    Parameters
    ----------
    is_model_with_charges
        Whether the model has a charge output head, i.e. whether its type is
        ``potential_with_charges``.

    Returns
    -------
    int
        Number of bias values per network pass: 2 for a model with charges, since
        ``sqrt_epsilon_infinity`` precedes the global bias, and 1 otherwise.

    Example
    -------
    >>> from calorine.nep.model import _number_of_output_biases
    >>> _number_of_output_biases(False)
    1
    >>> _number_of_output_biases(True)
    2
    """
    return 2 if is_model_with_charges else 1


def _number_of_network_inputs(n_descriptor: int, model_type: str) -> int:
    """Returns the number of inputs of the network, which is also the length of ``q_scaler``.

    A temperature model appends the temperature to the descriptor components.

    Parameters
    ----------
    n_descriptor
        Number of descriptor components, radial and angular.
    model_type
        Type of the model.
    """
    return n_descriptor + 1 if model_type == 'temperature' else n_descriptor


def _number_of_network_outputs(is_model_with_charges: bool, is_vdw_model: bool) -> int:
    """Returns the number of outputs of the network of one species.

    Each output has one weight per neuron in ``nep.txt`` and ``nep.restart``, in the order
    energy, charge and C6, as in ``apply_ann_one_layer_charge_vdw`` of GPUMD.

    Parameters
    ----------
    is_model_with_charges
        Whether the model has a charge output head.
    is_vdw_model
        Whether the model has a C6 output head for the van der Waals term.

    Example
    -------
    >>> from calorine.nep.model import _number_of_network_outputs
    >>> _number_of_network_outputs(True, True)
    3
    """
    return 1 + int(is_model_with_charges) + int(is_vdw_model)


def _number_of_network_parameters(n_input: int,
                                  n_neuron: int,
                                  n_neuron_second_layer: int,
                                  is_model_with_charges: bool,
                                  is_vdw_model: bool) -> int:
    """Returns the number of parameters of the network of one species, excluding the output
    biases that follow the networks of all species.

    Parameters
    ----------
    n_input
        Number of inputs of the network.
    n_neuron
        Number of neurons in the first hidden layer.
    n_neuron_second_layer
        Number of neurons in the second hidden layer, 0 for a single hidden layer.
    is_model_with_charges
        Whether the model has a charge output head.
    is_vdw_model
        Whether the model has a C6 output head for the van der Waals term.
    """
    if n_neuron_second_layer > 0:
        # w0, b0, w1, b1 and w2
        return (n_input + 1) * n_neuron + (n_neuron + 2) * n_neuron_second_layer
    # w0, b0 and w1, followed by w1_charge and w1_vdw where the model has them
    n_outputs = _number_of_network_outputs(is_model_with_charges, is_vdw_model)
    return (n_input + 1 + n_outputs) * n_neuron


def _output_bias_name(n_neuron_second_layer: int) -> str:
    """Returns the key of the output bias in ``ann_parameters``, which is ``b2`` for a model
    with two hidden layers and ``b1`` for a model with one.

    Parameters
    ----------
    n_neuron_second_layer
        Number of neurons in the second hidden layer, 0 for a single hidden layer.
    """
    return 'b2' if n_neuron_second_layer > 0 else 'b1'


# The heads of the network of one species in the order in which nep.txt and nep.restart store
# them, which _network_heads selects from for each architecture.
_ANN_HEADS = ('w0', 'b0', 'w1', 'b1', 'w2', 'w1_charge', 'w1_vdw')


def _network_suffixes(model_type: str) -> tuple[str, ...]:
    """Returns the suffix of the heads of each network pass, which is ``_polar`` for the second
    pass of a polarizability model.

    Parameters
    ----------
    model_type
        Type of the model.
    """
    return ('', '_polar') if model_type == 'polarizability' else ('',)


def _number_of_network_passes(model_type: str) -> int:
    """Returns the number of network passes stored in ``nep.txt`` and ``nep.restart``.

    Parameters
    ----------
    model_type
        Model type, e.g., ``potential`` or ``polarizability``.

    Returns
    -------
    int
        2 for a polarizability model and 1 otherwise.

    Example
    -------
    >>> from calorine.nep.model import _number_of_network_passes
    >>> _number_of_network_passes('dipole')
    1
    >>> _number_of_network_passes('polarizability')
    2
    """
    return len(_network_suffixes(model_type))


def _network_parameter_values(ann_parameters: dict,
                              types: Iterable[str],
                              model_type: str,
                              n_neuron_second_layer: int,
                              sqrt_epsilon_infinity: float | None) -> list[float]:
    """Returns the network parameters in the order of ``nep.txt`` and ``nep.restart``.

    Each network pass lists the heads of every species in turn, followed by
    ``sqrt_epsilon_infinity`` for a model with charges and by the output bias.
    Intended to be used by :meth:`Model.write` and :meth:`Model.write_restart`.

    Parameters
    ----------
    ann_parameters
        Network parameters, structured as :attr:`Model.ann_parameters`.
    types
        Species in the order of the model.
    model_type
        Type of the model.
    n_neuron_second_layer
        Number of neurons in the second hidden layer, 0 for a single hidden layer.
    sqrt_epsilon_infinity
        Value written ahead of the output bias, or ``None`` for a model without charges.
    """
    output_bias = _output_bias_name(n_neuron_second_layer)
    values = []
    for suffix in _network_suffixes(model_type):
        for s in types:
            for head in _ANN_HEADS:
                if f'{head}{suffix}' in ann_parameters[s]:
                    # the files hold each head in the row-major order of its array
                    values.extend(np.ravel(ann_parameters[s][f'{head}{suffix}']))
        if sqrt_epsilon_infinity is not None:
            values.append(sqrt_epsilon_infinity)
        values.append(ann_parameters[f'{output_bias}{suffix}'])
    return values


def _network_heads(n_input: int,
                   n_neuron: int,
                   n_neuron_second_layer: int,
                   is_model_with_charges: bool,
                   is_vdw_model: bool) -> list[tuple[str, tuple[int, ...]]]:
    """Returns the name and the shape of each head of the network of one species, in the order
    in which ``nep.txt`` and ``nep.restart`` store them.

    Parameters
    ----------
    n_input
        Number of inputs of the network.
    n_neuron
        Number of neurons in the first hidden layer.
    n_neuron_second_layer
        Number of neurons in the second hidden layer, 0 for a single hidden layer.
    is_model_with_charges
        Whether the model has a charge output head.
    is_vdw_model
        Whether the model has a C6 output head for the van der Waals term.
    """
    if n_neuron_second_layer > 0:
        return [('w0', (n_neuron, n_input)),
                ('b0', (n_neuron, 1)),
                ('w1', (n_neuron_second_layer, n_neuron)),
                ('b1', (n_neuron_second_layer, 1)),
                ('w2', (1, n_neuron_second_layer))]
    if is_model_with_charges or is_vdw_model:
        output_heads = (['w1_charge'] if is_model_with_charges else []) \
            + (['w1_vdw'] if is_vdw_model else [])
        return [('w0', (n_neuron, n_input)),
                ('b0', (n_neuron, 1)),
                ('w1', (n_neuron,))] + [(head, (n_neuron,)) for head in output_heads]
    return [('w0', (n_neuron, n_input)),
            ('b0', (n_neuron, 1)),
            ('w1', (1, n_neuron))]


def _check_network_architecture(model: 'Model', ann_parameters: dict) -> None:
    """Raises a ValueError if the heads in ``ann_parameters`` disagree with the architecture
    that the fields of ``model`` describe.

    Intended to be used by :meth:`Model.write` and :meth:`Model.write_restart` before they open
    the file, since both write the heads in the order and the shapes that the fields imply.

    Parameters
    ----------
    model
        Model whose fields describe the architecture.
    ann_parameters
        Network parameters, structured as :attr:`Model.ann_parameters`.
    """
    n_input = _number_of_network_inputs(
        model.n_descriptor_radial + model.n_descriptor_angular, model.model_type)
    heads = _network_heads(n_input, model.n_neuron, model.n_neuron_second_layer,
                           model.model_type == 'potential_with_charges', model.vdw)
    suffixes = _network_suffixes(model.model_type)
    expected = {f'{head}{suffix}': shape for suffix in suffixes for head, shape in heads}
    architecture = (f'model type {model.model_type!r}, {n_input} network inputs, '
                    f'hidden layers of {model.n_neuron} and {model.n_neuron_second_layer} neurons')
    for s in model.types:
        found = {name: np.shape(value) for name, value in ann_parameters[s].items()}
        if found != expected:
            raise ValueError(f'The network weights of {s!r} do not match the architecture of '
                             f'the model ({architecture}): expected {expected}, found {found}.')
    for suffix in suffixes:
        output_bias = f'{_output_bias_name(model.n_neuron_second_layer)}{suffix}'
        if output_bias not in ann_parameters:
            raise ValueError(f'The output bias {output_bias!r} is missing, which does not match '
                             f'the architecture of the model ({architecture}).')
    if len(model.q_scaler) != n_input:
        raise ValueError(f'q_scaler has {len(model.q_scaler)} entries, which does not match the '
                         f'architecture of the model ({architecture}).')


def _sort_ann_parameters(parameters: list[float],
                         ann_groupings: list[str],
                         n_neuron: int,
                         n_input: int,
                         model_type: str,
                         is_model_with_charges: bool,
                         n_neuron_second_layer: int,
                         is_vdw_model: bool,
                         ) -> NetworkWeights:
    """Reads a list of model parameters and sorts them into an appropriately structured `dict`.
    Intended to be used by the :func:`read_model <calorine.nep.read_model>` function
    and by :meth:`Model.read_restart <calorine.nep.Model.read_restart>`.

    The heads of one network follow ``apply_ann_one_layer`` and ``apply_ann_two_layers`` in
    ``src/utilities/nep_utilities.cuh`` of GPUMD, which index ``w0`` as ``n * n_input + d`` and
    the ``w1`` of two hidden layers as ``n * n_neuron + m``, the row-major order of the arrays
    stored here.
    """
    heads = _network_heads(n_input, n_neuron, n_neuron_second_layer,
                           is_model_with_charges, is_vdw_model)
    output_bias = _output_bias_name(n_neuron_second_layer)

    pars = {s: {} for s in ann_groupings}
    offset = 0
    for suffix in _network_suffixes(model_type):
        for s in ann_groupings:
            for head, shape in heads:
                size = int(np.prod(shape))
                pars[s][f'{head}{suffix}'] = np.array(
                    parameters[offset:offset + size], dtype=float).reshape(shape)
                offset += size
        if is_model_with_charges:
            pars['sqrt_epsilon_infinity'] = parameters[offset]
            offset += 1
        pars[f'{output_bias}{suffix}'] = parameters[offset]
        offset += 1

    n_parameters = _number_of_network_passes(model_type) * (
        _number_of_network_parameters(
            n_input, n_neuron, n_neuron_second_layer, is_model_with_charges, is_vdw_model)
        * len(ann_groupings)
        + _number_of_output_biases(is_model_with_charges)
    )
    assert offset == len(parameters) == n_parameters, (
        'Inconsistent number of parameters accounted for; please submit a bug report\n'
        f'{offset} != {len(parameters)}'
    )
    return pars


def _adaptive_sigma(mu_arr, sigma_factor: float, sigma_floor: float) -> np.ndarray:
    """Return adaptive SNES sigma: ``max(sigma_floor, sigma_factor * |mu|)``."""
    return np.maximum(sigma_floor, sigma_factor * np.abs(mu_arr))


def _format_header_float(value: float) -> str:
    """Format *value* the way GPUMD writes the float-valued fields and the values of the blocks
    of ``nep.txt`` and ``nep.restart``, which it does with ``%.9g`` (see ``write_nep_header`` and
    ``write_nep_block`` in ``src/main_nep/common/nep_io.cu``). A cutoff of 6 is therefore written
    as ``6`` rather than ``6.0``.

    ``%.9g`` is used only where it reproduces the value exactly.
    A value with more digits is written in full, which matters for a file that came from
    somewhere else.
    """
    text = f'{float(value):.9g}'
    return text if float(text) == float(value) else repr(float(value))


def _descriptor_parameter_values(radial_descriptor_weights: DescriptorWeights,
                                 angular_descriptor_weights: DescriptorWeights,
                                 types: Sequence[str]) -> list[float]:
    """Returns the descriptor parameters in the order of format 1 of ``nep.txt`` and
    ``nep.restart``, the radial and then the angular parameters, each with the pair of species
    first."""
    return [value
            for weights in (radial_descriptor_weights, angular_descriptor_weights)
            for s1, s2 in product(types, repeat=2)
            for value in np.ravel(weights[(s1, s2)])]


_RESTART_COMPONENTS = ('network_weights', 'descriptor', 'charge_head')


def _restart_leaves(model, restart_params, component=None, species=None):
    """Yield ``(mu, sigma_container, sigma_key)`` for every leaf entry of
    *restart_params* that matches the requested *component*/*species* filters.

    ``sigma_container[sigma_key]`` is either a numpy array or a scalar float;
    together with ``mu`` (same shape/type) this is everything
    :func:`_apply_sigma_strategy` needs to read and update one leaf.

    *component* selects among ``'network_weights'`` (w0, b0, w1, b1 and w2, the C6 head
    w1_vdw, and the global output bias b1 or b2), ``'descriptor'`` (radial/angular descriptor
    weight pairs), and
    ``'charge_head'`` (w1_charge and sqrt_epsilon_infinity). ``None`` means all
    three. *species* restricts per-species entries (and descriptor pairs
    involving that species) to the given species; global scalars (b1 or b2,
    sqrt_epsilon_infinity) are only included when *species* is ``None``, since
    they are not owned by a single species.
    """
    if component is None:
        wanted = set(_RESTART_COMPONENTS)
    else:
        wanted = {component} if isinstance(component, str) else set(component)
        unknown = wanted - set(_RESTART_COMPONENTS)
        if unknown:
            raise ValueError(
                f'Unknown component(s) {sorted(unknown)}; expected any of '
                f'{_RESTART_COMPONENTS}'
            )

    if species is None:
        species_filter = None
    else:
        species_filter = {species} if isinstance(species, str) else set(species)

    keys = model.types
    suffixes = _network_suffixes(model.model_type)
    ann_mu, ann_sigma = restart_params['ann_mu'], restart_params['ann_sigma']

    if 'network_weights' in wanted:
        for s in keys:
            if species_filter is not None and s not in species_filter:
                continue
            for suffix in suffixes:
                for head in _ANN_HEADS:
                    pname = f'{head}{suffix}'
                    if pname in ann_mu[s] and _parameter_component(pname) == 'network_weights':
                        yield ann_mu[s][pname], ann_sigma[s], pname
        if species_filter is None:
            for suffix in suffixes:
                pname = f'{_output_bias_name(model.n_neuron_second_layer)}{suffix}'
                if pname in ann_mu:
                    yield ann_mu[pname], ann_sigma, pname

    if 'charge_head' in wanted:
        for s in keys:
            if species_filter is not None and s not in species_filter:
                continue
            if 'w1_charge' in ann_mu[s]:
                yield ann_mu[s]['w1_charge'], ann_sigma[s], 'w1_charge'
        if species_filter is None and 'sqrt_epsilon_infinity' in ann_mu:
            yield ann_mu['sqrt_epsilon_infinity'], ann_sigma, 'sqrt_epsilon_infinity'

    if 'descriptor' in wanted:
        for desc_type in ('radial', 'angular'):
            mu_dict = restart_params[f'{desc_type}_descriptor_mu']
            sigma_dict = restart_params[f'{desc_type}_descriptor_sigma']
            for pair, mu_val in mu_dict.items():
                if species_filter is not None and not (species_filter & set(pair)):
                    continue
                yield mu_val, sigma_dict, pair


_CHARGE_HEAD_PARAMETERS = ('w1_charge', 'sqrt_epsilon_infinity')


def _parameter_component(name: str) -> str:
    """Return the restart component that the ANN parameter head *name* belongs to.

    Mirrors the grouping that :func:`_restart_leaves` applies to a loaded restart, for code
    that walks the parameters of the model instead.
    """
    base = name[:-len('_polar')] if name.endswith('_polar') else name
    if base in _CHARGE_HEAD_PARAMETERS:
        return 'charge_head'
    return 'network_weights'


# The axis along which each per-species head runs over the neurons of the hidden layer.
# The second network of a polarizability model has the same heads with the suffix '_polar'.
_NEURON_AXIS = {'w0': 0, 'b0': 0, 'w1': -1, 'w1_charge': -1, 'w1_vdw': -1}


def _split_network_suffix(name: str) -> tuple[str, str]:
    """Return the head and the network suffix of the per-species parameter *name*."""
    head = name.removesuffix('_polar')
    return head, name[len(head):]


def _append_filled(array: np.ndarray, count: int, axis: int, fill: float) -> np.ndarray:
    """Return *array* with *count* entries of value *fill* appended along *axis*."""
    shape = list(array.shape)
    shape[axis] = count
    return np.concatenate([array, np.full(shape, fill)], axis=axis)


# The higher-body descriptor terms, in the order in which the descriptor fills their blocks of
# n_max_angular + 1 components after the three-body terms (find_q in src/nepy/nep_utilities.h).
_HIGHER_BODY_TERMS = ('l_max_4b', 'l_max_5b', 'has_q_112', 'has_q_123', 'has_q_233', 'has_q_134')

# MAX_DIM and MAX_DIM_ANGULAR in src/nepy/nep_utilities.h and in the gpumd executable of GPUMD,
# which size fixed buffers. MAX_DIM holds the inputs of the network, which include the
# temperature of a temperature model. The nep executable of GPUMD reads at most 103 and 90.
_MAX_N_DESCRIPTOR = 150
_MAX_N_DESCRIPTOR_ANGULAR = 135
# MAX_NEURON in src/nepy/nep_utilities.h, the neurons of one hidden layer in format 1 of nep.txt.
_MAX_NEURON = 300


def _resolve_higher_body_terms(model: 'Model', requested: Iterable) -> list[int]:
    """Return the higher-body terms of *model* with the values *requested* applied, both
    ordered as ``_HIGHER_BODY_TERMS``. ``None`` keeps the current value, and a given value is
    stored as 0 or 2 for ``l_max_4b`` and as 0 or 1 otherwise."""
    return [getattr(model, name) if value is None
            else (2 if name == 'l_max_4b' else 1) * int(bool(value))
            for name, value in zip(_HIGHER_BODY_TERMS, requested)]


def _kept_descriptor_columns(model: 'Model',
                             new_terms: list[int]) -> tuple[list[int], list[int]]:
    """Return the positions of the network inputs that *model* keeps when its higher-body
    terms take the values *new_terms*, ordered as ``_HIGHER_BODY_TERMS``, in the old and in
    the new layout. These are the kept descriptor components followed by the temperature of a
    temperature model."""
    n_per = model.n_max_angular + 1
    old_cols = list(range(model.n_descriptor_radial + n_per * model.l_max_3b))
    new_cols = list(old_cols)
    old_offset = new_offset = len(old_cols)
    for name, new_val in zip(_HIGHER_BODY_TERMS, new_terms):
        old_val = getattr(model, name)
        if old_val > 0 and new_val > 0:
            old_cols.extend(range(old_offset, old_offset + n_per))
            new_cols.extend(range(new_offset, new_offset + n_per))
        old_offset += n_per * (old_val > 0)
        new_offset += n_per * (new_val > 0)
    if model.model_type == 'temperature':
        old_cols.append(old_offset)
        new_cols.append(new_offset)
    return old_cols, new_cols


def _insert_filled_columns(array: np.ndarray, columns: list[int], n_columns: int,
                           fill: float) -> np.ndarray:
    """Return an array of *n_columns* columns of value *fill*, with the columns of *array*
    placed at the positions *columns*."""
    expanded = np.full((array.shape[0], n_columns), fill)
    expanded[:, columns] = array
    return expanded


def _leaf_get(container, key):
    """Read a parameter leaf from *container*, which is either a dict or the model itself."""
    return container[key] if isinstance(container, dict) else getattr(container, key)


def _model_parameter_leaves(model, component=None, species=None):
    """Yield ``(container, key, species, name)`` for every parameter of *model*, so that the
    leaf can be read via :func:`_leaf_get`.

    This is the counterpart of :func:`_restart_leaves` for the parameters of the model
    itself. *species* is the species that owns the leaf, or ``None`` for the global scalars
    and the descriptor pairs, and *name* is the name of the parameter head as used in
    ``restart_parameters``, so that both can be used to look up the matching restart entry.

    The *component*/*species* filters work exactly as in :func:`_restart_leaves`: global
    scalars are only included when *species* is ``None``, and a descriptor pair is included
    when either of its two species is selected.
    """
    if component is None:
        wanted = set(_RESTART_COMPONENTS)
    else:
        wanted = {component} if isinstance(component, str) else set(component)
        unknown = wanted - set(_RESTART_COMPONENTS)
        if unknown:
            raise ValueError(
                f'Unknown component(s) {sorted(unknown)}; expected any of '
                f'{_RESTART_COMPONENTS}'
            )

    if species is None:
        species_filter = None
    else:
        species_filter = {species} if isinstance(species, str) else set(species)

    keys = model.types

    for s in keys:
        if species_filter is not None and s not in species_filter:
            continue
        for name in model.ann_parameters[s]:
            if _parameter_component(name) in wanted:
                yield model.ann_parameters[s], name, s, name

    if species_filter is None:
        for name in model.ann_parameters:
            if name in keys:
                continue  # per-species dictionaries, handled above
            if _parameter_component(name) in wanted:
                yield model.ann_parameters, name, None, name
        if model.sqrt_epsilon_infinity is not None and 'charge_head' in wanted:
            yield model, 'sqrt_epsilon_infinity', None, 'sqrt_epsilon_infinity'

    if 'descriptor' in wanted:
        for descriptor_type in ('radial', 'angular'):
            weights = getattr(model, f'{descriptor_type}_descriptor_weights')
            for pair in weights:
                if species_filter is not None and not (species_filter & set(pair)):
                    continue
                yield weights, pair, None, f'{descriptor_type}_descriptor'


def _apply_sigma_strategy(mu, sigma_container, sigma_key, strategy, target, rng, **kw):
    """Update ``sigma_container[sigma_key]`` in place at the positions selected
    by *target* (``'unset'`` -> NaN entries, ``'set'`` -> non-NaN entries,
    ``'all'`` -> everything), using *mu* and *strategy* to compute new values.

    :meth:`Model.set_restart_sigma` validates *strategy* before delegating, so the last arm of
    the dispatch takes every value that reaches here other than the four named ahead of it.
    """
    sigma = sigma_container[sigma_key]
    if np.isscalar(sigma) or isinstance(sigma, (float, int)):
        current = float(sigma)
        is_unset = np.isnan(current)
        apply_here = (
            target == 'all' or (target == 'unset' and is_unset)
            or (target == 'set' and not is_unset)
        )
        if not apply_here:
            return
        mu_val = float(mu)
        if strategy == 'constant':
            new_val = kw['value']
        elif strategy == 'scale_mu':
            new_val = float(_adaptive_sigma(np.array(mu_val), kw['factor'], kw['floor']))
        elif strategy == 'scale_sigma':
            if is_unset:
                raise ValueError(
                    f"strategy='scale_sigma' requires an existing sigma value, but "
                    f'{sigma_key!r} is unset (NaN); set it first, e.g. with '
                    "target='unset'."
                )
            new_val = current * kw['factor']
        elif strategy == 'uniform':
            new_val = float(rng.uniform(kw['low'], kw['high']))
        else:
            new_val = float(abs(rng.normal(kw['mean'], kw['std'])))
        sigma_container[sigma_key] = float(new_val)
        return

    sigma_arr = sigma_container[sigma_key]
    mu_arr = np.asarray(mu, dtype=float)
    if target == 'unset':
        mask = np.isnan(sigma_arr)
    elif target == 'set':
        mask = ~np.isnan(sigma_arr)
    else:
        mask = np.ones_like(sigma_arr, dtype=bool)
    if not np.any(mask):
        return

    if strategy == 'constant':
        sigma_arr[mask] = kw['value']
    elif strategy == 'scale_mu':
        sigma_arr[mask] = _adaptive_sigma(mu_arr[mask], kw['factor'], kw['floor'])
    elif strategy == 'scale_sigma':
        if np.any(np.isnan(sigma_arr[mask])):
            raise ValueError(
                f"strategy='scale_sigma' requires existing sigma values, but "
                f'{sigma_key!r} has unset (NaN) entries within the selected '
                "target; set them first, e.g. with target='unset'."
            )
        sigma_arr[mask] = sigma_arr[mask] * kw['factor']
    elif strategy == 'uniform':
        sigma_arr[mask] = rng.uniform(kw['low'], kw['high'], size=int(np.sum(mask)))
    else:
        sigma_arr[mask] = np.abs(rng.normal(kw['mean'], kw['std'], size=int(np.sum(mask))))


def _draw_values(strategy, rng, size=None, **kw):
    """Return parameter values drawn according to *strategy*: a single float if *size* is
    ``None``, otherwise an array of *size* values.

    Unlike the sigma strategies of :func:`_apply_sigma_strategy`, the drawn values are not
    forced to be positive, since a parameter value may have either sign.

    :meth:`Model.initialize_parameters` validates *strategy* before delegating, so the last arm
    of the dispatch takes every value that reaches here other than the two named ahead of it.
    """
    if strategy == 'constant':
        return float(kw['value']) if size is None else np.full(size, float(kw['value']))
    if strategy == 'uniform':
        return (float(rng.uniform(kw['low'], kw['high'])) if size is None
                else rng.uniform(kw['low'], kw['high'], size=size))
    return (float(rng.normal(kw['mean'], kw['std'])) if size is None
            else rng.normal(kw['mean'], kw['std'], size=size))


def _restart_leaf_for(restart_parameters, species, name, key):
    """Return ``(mu_container, sigma_container, restart_key)`` for the restart entry that
    corresponds to the model parameter leaf described by *species*, *name*, and *key*, or
    ``None`` if the restart has no counterpart for it.
    """
    if name.endswith('_descriptor'):
        mu_container = restart_parameters[f'{name}_mu']
        sigma_container = restart_parameters[f'{name}_sigma']
        restart_key = key
    elif species is None:
        mu_container = restart_parameters['ann_mu']
        sigma_container = restart_parameters['ann_sigma']
        restart_key = name
    else:
        mu_container = restart_parameters['ann_mu'][species]
        sigma_container = restart_parameters['ann_sigma'][species]
        restart_key = name
    if restart_key not in sigma_container or restart_key not in mu_container:
        # A parameter head that the restart tree in hand does not carry. Whether such a
        # parameter is new cannot be told from a sigma, so it is left alone. Every head of
        # every shipped model has a counterpart, so this guards against a tree assembled
        # by other means rather than against any model type in particular.
        return None
    return mu_container, sigma_container, restart_key


def _restart_sigma_counts(model, component=None) -> dict[str, int]:
    """Return the number of restart sigma entries of *model* as a dict with the keys
    ``'total'``, ``'frozen'`` (sigma of exactly zero) and ``'unset'`` (sigma of ``NaN``),
    restricted to *component* if given.

    The traversal goes through :func:`_restart_leaves`, so every parameter head
    registered there is covered automatically. Scalar leaves (the output bias and
    ``sqrt_epsilon_infinity``) count as one entry each.
    """
    total, frozen, unset = 0, 0, 0
    for _, sigma_container, sigma_key in _restart_leaves(
        model, model.restart_parameters, component
    ):
        sigma = np.asarray(sigma_container[sigma_key], dtype=float)
        total += int(sigma.size)
        frozen += int(np.count_nonzero(sigma == 0.0))
        unset += int(np.count_nonzero(np.isnan(sigma)))
    return {'total': total, 'frozen': frozen, 'unset': unset}


def _model_parameter_counts(model) -> dict[str, dict[str, int]]:
    """Return ``{component: {'total': n}}`` for the current parameters of *model*.

    Used when no restart is loaded, so there are no sigma values to split into frozen and
    unset entries. The traversal goes through :func:`_model_parameter_leaves`, which also
    drives :meth:`Model.initialize_parameters`, so the two cannot disagree on which
    component a parameter head belongs to. The ``q_scaler`` entries are excluded, since they
    are not fit parameters and have no restart counterpart.
    """
    counts = {}
    for component in _RESTART_COMPONENTS:
        total = sum(int(np.asarray(_leaf_get(container, key)).size)
                    for container, key, _, _ in _model_parameter_leaves(model, component))
        if total > 0:
            counts[component] = {'total': total}
    return counts


def _new_restart_parameters_from_model(model) -> RestartParameters:
    """Build a fresh restart-parameters dict from a model's current (trained)
    parameters: ``mu`` is copied from the model, ``sigma`` is set to ``NaN``
    everywhere (unset), to be filled in via :meth:`Model.set_restart_sigma`.
    """
    keys = model.types
    suffixes = _network_suffixes(model.model_type)

    ann_mu, ann_sigma = {}, {}
    for s in keys:
        params = model.ann_parameters[s]
        mu_entry, sigma_entry = {}, {}
        for suffix in suffixes:
            for base in _ANN_HEADS:
                pname = f'{base}{suffix}'
                if pname in params:
                    arr = np.array(params[pname], dtype=float)
                    mu_entry[pname] = arr.copy()
                    sigma_entry[pname] = np.full(arr.shape, np.nan)
        ann_mu[s] = mu_entry
        ann_sigma[s] = sigma_entry

    for suffix in suffixes:
        output_bias = f'{_output_bias_name(model.n_neuron_second_layer)}{suffix}'
        ann_mu[output_bias] = float(model.ann_parameters[output_bias])
        ann_sigma[output_bias] = float('nan')
    if model.sqrt_epsilon_infinity is not None:
        ann_mu['sqrt_epsilon_infinity'] = float(model.sqrt_epsilon_infinity)
        ann_sigma['sqrt_epsilon_infinity'] = float('nan')

    radial_mu = {
        k: np.array(v, dtype=float).copy() for k, v in model.radial_descriptor_weights.items()
    }
    radial_sigma = {k: np.full(v.shape, np.nan) for k, v in radial_mu.items()}
    angular_mu = {
        k: np.array(v, dtype=float).copy() for k, v in model.angular_descriptor_weights.items()
    }
    angular_sigma = {k: np.full(v.shape, np.nan) for k, v in angular_mu.items()}

    return {
        'ann_mu': ann_mu,
        'ann_sigma': ann_sigma,
        'radial_descriptor_mu': radial_mu,
        'radial_descriptor_sigma': radial_sigma,
        'angular_descriptor_mu': angular_mu,
        'angular_descriptor_sigma': angular_sigma,
    }


def _recalculate_parameter_counts(new) -> None:
    """Recompute n_ann_parameters, n_descriptor_parameters, and n_parameters on *new*.

    Reads all architectural state from *new* directly, so callers must update
    new.n_neuron, new.n_descriptor_radial/angular, new.model_type, and new.types
    before calling this function.
    """
    n_types = len(new.types)
    n_input = _number_of_network_inputs(
        new.n_descriptor_radial + new.n_descriptor_angular, new.model_type)
    is_charged = new.model_type == 'potential_with_charges'
    new.n_ann_parameters = (
        _number_of_network_parameters(
            n_input, new.n_neuron, new.n_neuron_second_layer, is_charged, new.vdw)
        * n_types + _number_of_output_biases(is_charged)
    )
    new.n_descriptor_parameters = n_types ** 2 * (
        (new.n_max_radial + 1) * (new.n_basis_radial + 1)
        + (new.n_max_angular + 1) * (new.n_basis_angular + 1)
    )
    new.n_parameters = (
        new.n_ann_parameters * _number_of_network_passes(new.model_type)
        + new.n_descriptor_parameters + n_input
    )


@dataclass
class Model:
    r"""Objects of this class represent a NEP model in a form suitable for
    inspection and manipulation. Typically a :class:`Model` object is instantiated
    by calling the :func:`read_model <calorine.nep.read_model>` function.

    Attributes
    ----------
    version : int
        NEP version. Currently the only supported version is NEP4.
    model_type: str
        One of ``potential``, ``potential_with_charges``, ``dipole``, ``polarizability`` or
        ``temperature``. A ``temperature`` model predicts the free energy and takes the
        temperature as an input of the network in addition to the descriptor.
    types : tuple[str, ...]
        Chemical species that this model represents.
    radial_cutoff : float | list[float]
        The radial cutoff parameter in Å.
        Is a list of radial cutoffs ordered after ``types`` in the case of typewise cutoffs.
    angular_cutoff : float | list[float]
        The angular cutoff parameter in Å.
        Is a list of angular cutoffs ordered after ``types`` in the case of typewise cutoffs.
    max_neighbors_radial : int
        Maximum number of neighbors in neighbor list for radial terms.
    max_neighbors_angular : int
        Maximum number of neighbors in neighbor list for angular terms.
    zbl : tuple[float, float]
        Inner and outer cutoff for transition to ZBL potential.
    zbl_typewise_cutoff_factor : float
        Optional typewise cutoff factor for the ZBL potential, corresponding to an
        optional third value on the ``zbl`` line in ``nep.txt`` when
        ``use_typewise_cutoff_zbl`` is enabled during training. ``None`` if not set.
    zbl_parameters : dict[tuple[str, str], np.ndarray] | None
        Parameters of a flexible ZBL potential, for which :attr:`zbl` is ``(0, 0)``.
        One array per pair of species, with the species of a pair in either order, holding
        the inner and outer cutoff in Å followed by the eight coefficients of the screening
        function. ``None`` for a model with the universal ZBL potential or without one.
    n_basis_radial : int
        Number of radial basis functions :math:`n_\mathrm{basis}^\mathrm{R}`.
    n_basis_angular : int
        Number of angular basis functions :math:`n_\mathrm{basis}^\mathrm{A}`.
    n_max_radial : int
        Maximum order of Chebyshev polymonials included in
        radial expansion :math:`n_\mathrm{max}^\mathrm{R}`.
    n_max_angular : int
        Maximum order of Chebyshev polymonials included in
        angular expansion :math:`n_\mathrm{max}^\mathrm{A}`.
    l_max_3b : int
        Maximum expansion order for three-body terms :math:`l_\mathrm{max}^\mathrm{3b}`.
    l_max_4b : int
        2 if the four-body terms are included and 0 otherwise.
    l_max_5b : int
        Maximum expansion order for five-body terms :math:`l_\mathrm{max}^\mathrm{5b}`.
    has_q_112 : int
        Flag enabling the 5-body :math:`q_{112}` descriptor (0 or 1).
    has_q_123 : int
        Flag enabling the 5-body :math:`q_{123}` descriptor (0 or 1).
    has_q_233 : int
        Flag enabling the 5-body :math:`q_{233}` descriptor (0 or 1).
    has_q_134 : int
        Flag enabling the higher-body :math:`q_{134}` descriptor (0 or 1).
    n_descriptor_radial : int
        Dimension of radial part of descriptor.
    n_descriptor_angular : int
        Dimension of angular part of descriptor.
    n_neuron : int
        Number of neurons in the first hidden layer.
    n_neuron_second_layer : int
        Number of neurons in the second hidden layer, 0 for a model with one hidden layer.
    n_parameters : int
        Total number of parameters including scalers (which are not fit parameters).
    n_descriptor_parameters : int
        Number of parameters in descriptor.
    n_ann_parameters : int
        Number of neural network weights.
    ann_parameters : dict[tuple[str, dict[str, np.darray]]]
        Neural network weights.
        The network of each species holds ``w0``, ``b0`` and ``w1`` for one hidden layer and
        ``w0``, ``b0``, ``w1``, ``b1`` and ``w2`` for two, indexed by layer.
        The output bias shared by all species is ``b1`` for one hidden layer and ``b2`` for
        two.
    q_scaler : list[float]
        Scaling parameters, one per network input.
        The last one of a ``temperature`` model scales the temperature.
    radial_descriptor_weights : dict[tuple[str, str], np.ndarray]
        Radial descriptor weights by combination of species; the array for each combination
        has dimensions of
        :math:`(n_\mathrm{max}^\mathrm{R}+1) \times (n_\mathrm{basis}^\mathrm{R}+1)`.
    angular_descriptor_weights : dict[tuple[str, str], np.ndarray]
        Angular descriptor weights by combination of species; the array for each combination
        has dimensions of
        :math:`(n_\mathrm{max}^\mathrm{A}+1) \times (n_\mathrm{basis}^\mathrm{A}+1)`.
    sqrt_epsilon_infinity : float | None
        Square root of epsilon infinity $\epsilon_\infty$ (only for NEP models with charges).
    charge_mode : int
        Charge algorithm variant for ``potential_with_charges`` models; 0 for
        non-charge-aware models. 1 corresponds to a qNEP model including both real- and
        reciprocal-space contributions. 2 corresponds to a qNEP model, including the
        reciprocal-space contribution only.
        A combined charge and van der Waals model has charge mode 2.
    vdw : bool
        Whether the model carries an environment-dependent van der Waals term.
        Its network has a further output, the C6 head, whose weights are stored per species
        as ``ann_parameters[symbol]['w1_vdw']``.
        A ``potential`` model with this term corresponds to ``vdw 1`` in ``nep.in``, and a
        ``potential_with_charges`` model with it to ``charge_vdw 1``.
    energy_reference : dict[str, float] | None
        Reference energy of each species in eV, which is added to the energy of each atom of
        the species.
        ``None`` for a dipole or polarizability model, and the same as zero for every species
        for a model with an energy.
    restart_parameters :  dict[str, dict[str, dict[str, np.ndarray]]]
        NEP restart parameters. A nested dictionary that contains the mean (mu) and standard
        deviation (sigma) for the ANN and descriptor parameters. Is set using the
        :py:meth:`~Model.read_restart` method. Defaults to None.
        The state of the sigma values is summarized by the
        :attr:`~Model.n_frozen_parameters` and :attr:`~Model.n_unset_parameters`
        properties, and broken down per category by :attr:`~Model.parameter_counts`.
    """

    version: int
    model_type: str
    types: tuple[str, ...]

    radial_cutoff: float | list[float]
    angular_cutoff: float | list[float]

    n_basis_radial: int
    n_basis_angular: int
    n_max_radial: int
    n_max_angular: int
    l_max_3b: int
    l_max_4b: int
    l_max_5b: int
    has_q_112: int
    has_q_123: int
    has_q_233: int
    has_q_134: int
    n_descriptor_radial: int
    n_descriptor_angular: int

    n_neuron: int
    n_parameters: int
    n_descriptor_parameters: int
    n_ann_parameters: int
    ann_parameters: NetworkWeights
    q_scaler: list[float]
    radial_descriptor_weights: DescriptorWeights
    angular_descriptor_weights: DescriptorWeights
    sqrt_epsilon_infinity: float = None
    charge_mode: int = 0
    vdw: bool = False
    n_neuron_second_layer: int = 0
    energy_reference: dict[str, float] = None
    restart_parameters: RestartParameters = None

    zbl: tuple[float, float] = None
    zbl_typewise_cutoff_factor: float = None
    zbl_parameters: dict[tuple[str, str], np.ndarray] = None
    max_neighbors_radial: int = None
    max_neighbors_angular: int = None

    _special_fields = [
        'ann_parameters',
        'q_scaler',
        'radial_descriptor_weights',
        'angular_descriptor_weights',
        'zbl_parameters',
    ]

    def __str__(self) -> str:
        s = []
        for fld in self.__dataclass_fields__:
            if fld not in self._special_fields:
                value = getattr(self, fld)
                if fld == 'restart_parameters':
                    value = self._restart_availability()
                s += [f'{fld:22} : {value}']
        return '\n'.join(s)

    def _repr_html_(self) -> str:
        s = []
        s += ['<table border="1" class="dataframe"']
        s += [
            '<thead><tr><th style="text-align: left;">Field</th><th>Value</th></tr></thead>'
        ]
        s += ['<tbody>']
        for fld in self.__dataclass_fields__:
            if fld not in self._special_fields:
                value = getattr(self, fld)
                if fld == 'restart_parameters':
                    value = self._restart_availability()
                s += [
                    f'<tr><td style="text-align: left;">{fld:22}</td>'
                    f'<td>{value}</td><tr>'
                ]
        for fld in self._special_fields:
            d = getattr(self, fld)
            if d is None:
                continue
            if fld.endswith('descriptor_weights'):
                dim = list(d.values())[0].shape
            elif fld == 'ann_parameters':
                dim = (len(self.types), len(list(d.values())[0]))
            else:
                dim = len(d)
            s += [
                f'<tr><td style="text-align: left;">Dimension of {fld:22}</td><td>{dim}</td><tr>'
            ]
        s += ['</tbody>']
        s += ['</table>']
        return ''.join(s)

    @property
    def training_parameters(self) -> dict:
        """Return the model parameters in the format accepted by :func:`write_nepfile
        <calorine.nep.write_nepfile>`.

        The result covers every ``nep.in`` keyword that describes the model itself, i.e. the
        keywords that the ``nep`` executable checks against the ``nep.txt`` header before
        training. It carries no training parameters (``lambda_*``, ``generation``, ``batch``,
        and the like). Use :meth:`write_nepfile` to combine the two and write the file, rather
        than merging the dictionaries by hand.

        Returns
        -------
        dict
            Keys ``version``, ``model_type``, ``type``, ``cutoff``, ``n_max``, ``basis_size``,
            ``l_max`` and ``neuron``, plus ``zbl`` and ``use_typewise_cutoff_zbl`` for a model
            with ZBL repulsion, ``charge_mode`` for a charge-aware model, ``vdw`` for a model
            with a van der Waals term, and ``charge_vdw`` instead of ``charge_mode`` for a
            combined charge and van der Waals model. ``zbl`` is the
            single outer cutoff value that the ``nep.in`` ``zbl`` keyword expects (the inner
            cutoff is always half of it), not the ``(inner, outer)`` pair stored in
            :attr:`zbl`. For a flexible ZBL potential, ``zbl`` is 2 Å and only enables ZBL,
            since ``nep`` takes the cutoffs from ``zbl.in``. ``neuron`` is the number of
            neurons for one hidden layer and the list of the numbers in both for two.

        Raises
        ------
        ValueError
            If :attr:`model_type` is not one of the known model types.

        """
        l_max = [self.l_max_3b, self.l_max_4b, self.l_max_5b,
                 self.has_q_112, self.has_q_123, self.has_q_233, self.has_q_134]
        # `nep` includes the four-body term by default, so a zero there has to be written
        while len(l_max) > 2 and l_max[-1] == 0:
            l_max = l_max[:-1]

        if isinstance(self.radial_cutoff, list):
            cutoff = []
            for rc, ac in zip(self.radial_cutoff, self.angular_cutoff):
                cutoff += [rc, ac]
        else:
            cutoff = [self.radial_cutoff, self.angular_cutoff]

        if self.model_type not in _MODEL_TYPE_TO_INT:
            raise ValueError(f'Unknown model_type: {self.model_type}')

        # `type` must precede `cutoff`, which the `nep` executable sizes by the number of
        # types, so the insertion order below is part of the contract.
        params = {
            'version': self.version,
            'model_type': _MODEL_TYPE_TO_INT[self.model_type],
            'type': [len(self.types)] + list(self.types),
            'cutoff': cutoff,
            'n_max': [self.n_max_radial, self.n_max_angular],
            'basis_size': [self.n_basis_radial, self.n_basis_angular],
            'l_max': l_max,
            'neuron': (self.n_neuron if self.n_neuron_second_layer == 0
                       else [self.n_neuron, self.n_neuron_second_layer]),
        }
        if self.zbl is not None:
            zbl_inner, zbl_outer = self.zbl
            if _is_flexible_zbl(self.zbl):
                # `nep` takes the cutoffs from `zbl.in` and only requires a value from 1 to 4 Å
                zbl_outer = 2.0
            elif abs(zbl_inner - 0.5 * zbl_outer) > 1e-6 * abs(zbl_outer):
                warn(f'The ZBL cutoffs of this model, {zbl_inner} and {zbl_outer} Å, are not '
                     'expressible in nep.in, where the inner cutoff is always half of the '
                     f'outer one. Writing zbl {zbl_outer}, which implies an inner cutoff of '
                     f'{0.5 * zbl_outer} Å.')
            params['zbl'] = zbl_outer
            if self.zbl_typewise_cutoff_factor is not None:
                params['use_typewise_cutoff_zbl'] = self.zbl_typewise_cutoff_factor
        if self.vdw:
            # `nep` rejects a non-zero charge_mode together with charge_vdw
            params['charge_vdw' if self.model_type == 'potential_with_charges' else 'vdw'] = 1
        elif self.charge_mode != 0:
            params['charge_mode'] = self.charge_mode
        return params

    def write_nepfile(self, filename: str, parameters: dict = None) -> None:
        """Writes a ``nep.in`` file for this model.

        The keywords that describe the model are taken from the model itself, via
        :attr:`training_parameters`, so the resulting file is consistent with the ``nep.txt``
        file written by :meth:`write`. This is the intended way to prepare the input for
        training a model that :meth:`augment`, :meth:`add_species`, :meth:`remove_species`,
        :meth:`keep_species` or :meth:`prune` has changed the architecture of.

        Training parameters can be supplied via :attr:`parameters`, typically read from an
        existing ``nep.in`` file with :func:`read_nepfile <calorine.nep.read_nepfile>`. Any
        keyword in :attr:`parameters` that describes the model is discarded in favor of the
        value of the model, with a warning naming what was dropped, since such a value refers
        to whichever model that file was written for and not to this one.

        For a flexible ZBL potential, the table of :attr:`zbl_parameters` is written to a
        ``zbl.in`` file in the directory of :attr:`filename`, which is where ``nep`` reads it.

        Parameters
        ----------
        filename
            Name of the file to write, conventionally ``nep.in``.
            The parent directory must exist.
        parameters
            Training parameters to include, such as ``generation``, ``batch`` and
            ``lambda_e``. Keywords that describe the model are ignored.

        Raises
        ------
        ValueError
            If :attr:`model_type` is not one of the known model types, or if the table of a
            flexible ZBL potential is incomplete or malformed.

        Example
        -------
        Add a species to a model and write the input files needed to continue training it::

            >>> # xdoctest: +SKIP
            >>> from pathlib import Path
            >>> from calorine.nep import read_model, read_nepfile
            >>> model = read_model('nep.txt', restart_file='nep.restart')
            >>> extended = model.add_species(['Cl'], seed=42)
            >>> parameters = read_nepfile('nep.in')
            >>> Path('new').mkdir()
            >>> extended.write('new/nep.txt', restart_file='new/nep.restart')
            >>> extended.write_nepfile('new/nep.in', parameters)

        """
        zbl_rows = None
        if _is_flexible_zbl(self.zbl):
            zbl_rows = _flexible_zbl_rows(self.types, self.zbl_parameters)
        model_parameters = self.training_parameters
        merged = dict(model_parameters)
        discarded = []
        for key, value in (parameters or {}).items():
            if key not in _MODEL_PARAMETERS:
                merged[key] = value
                continue
            model_value = model_parameters.get(key)
            if key in ('model_type', 'mode'):
                # `nep` accepts the model type only under the keyword `model_type`
                model_value = model_parameters['model_type']
            elif key == 'use_typewise_cutoff_zbl' and _nepfile_tokens(value) == []:
                # the bare keyword requests the default factor
                value = _TYPEWISE_CUTOFF_ZBL_FACTOR_DEFAULT
            elif key == 'l_max':
                # `nep` pads the line with its defaults and compares the four-body flag,
                # written as 2 to `nep.txt`, as a truth value
                supplied_l_max = _l_max_as_read_by_nep(value)
                if supplied_l_max is None \
                        or supplied_l_max != _l_max_as_read_by_nep(model_value):
                    discarded.append((key, value, model_value))
                continue
            elif key == 'charge_mode':
                # `charge_mode <mode> [flip_charge]`, where flip_charge configures the
                # training run rather than the model and is therefore kept
                tokens = _nepfile_tokens(value)
                if len(tokens) > 1 and model_value is not None:
                    merged['charge_mode'] = [model_value] + tokens[1:]
                    value = tokens[:1]
            if not _same_nepfile_value(value, model_value):
                discarded.append((key, value, model_value))
        if discarded:
            lines = []
            for key, value, model_value in discarded:
                supplied = _format_nepfile_value(value)
                if model_value is None:
                    lines.append(f'  {key}: {supplied} -> dropped, this model has no {key}')
                else:
                    lines.append(f'  {key}: {supplied} -> {_format_nepfile_value(model_value)}')
            warn('The following nep.in parameters were overridden by the model:\n'
                 + '\n'.join(lines))
        _write_nepfile(filename, merged)
        if zbl_rows is not None:
            # `nep` reads the table of a flexible ZBL potential from `zbl.in` in its directory
            with open(os.path.join(os.path.dirname(filename), 'zbl.in'), 'w') as f:
                for row in zbl_rows:
                    f.write(' '.join(f'{v:15.7e}' for v in row) + '\n')

    @property
    def n_frozen_parameters(self) -> int | None:
        """Number of frozen restart parameters, i.e. parameters whose SNES sigma is
        exactly zero and which are therefore excluded from the search during a restart.

        Returns
        -------
        int or None
            Number of parameters with a sigma of zero, or ``None`` if
            ``restart_parameters`` is not loaded.

        Example
        -------
        Freeze everything that has already been trained and check the result::

            >>> # xdoctest: +SKIP
            >>> model = read_model('nep4_PbTe.txt', restart_file='nep4_PbTe.restart')
            >>> frozen = model.set_restart_sigma(strategy='constant', value=0.0,
            ...                                  target='set')
            >>> frozen.n_frozen_parameters
            2281
        """
        if self.restart_parameters is None:
            return None
        return _restart_sigma_counts(self)['frozen']

    @property
    def n_unset_parameters(self) -> int | None:
        """Number of restart parameters whose SNES sigma is unset (``NaN``), i.e.
        parameters created by :meth:`augment` or :meth:`add_species` that have not yet
        been given a search width by :meth:`set_restart_sigma`.

        :meth:`write_restart` refuses to write while this count is non-zero.

        Returns
        -------
        int or None
            Number of parameters with an unset sigma, or ``None`` if
            ``restart_parameters`` is not loaded.

        Example
        -------
        Check how many parameters an architecture change created::

            >>> # xdoctest: +SKIP
            >>> model = read_model('nep4_PbTe.txt', restart_file='nep4_PbTe.restart')
            >>> model.n_unset_parameters
            0
            >>> model.augment(n_neuron=40).n_unset_parameters
            640
        """
        if self.restart_parameters is None:
            return None
        return _restart_sigma_counts(self)['unset']

    @property
    def parameter_counts(self) -> dict[str, dict[str, int]]:
        """Number of parameters per category, i.e. per component of
        :attr:`restart_parameters`.

        The categories are the same ones that the ``component`` argument of
        :meth:`set_restart_sigma` accepts, so this shows how many parameters a
        component-restricted call reaches. Only the categories that the model actually
        has are included: ``'charge_head'`` is absent for models without charges.

        With ``restart_parameters`` loaded, the counts describe the entries of the restart
        and are split into frozen and unset ones. Without it, they describe the current
        parameters of the model and only the totals are available, since there are no sigma
        values to split on. The totals exclude the :attr:`q_scaler` entries, which are not
        fit parameters and have no restart counterpart, so they sum to
        :attr:`n_parameters` minus the length of :attr:`q_scaler`.

        Returns
        -------
        dict
            Dictionary keyed by category. Each value holds the number of entries in total
            (``'total'``) and, if ``restart_parameters`` is loaded, the number that are
            frozen (``'frozen'``, sigma of zero) and the number that are unset
            (``'unset'``, sigma of ``NaN``).

        Example
        -------
        For a plain model only the totals are reported::

            >>> # xdoctest: +SKIP
            >>> read_model('nep4_PbTe.txt').parameter_counts
            {'network_weights': {'total': 1921}, 'descriptor': {'total': 360}}

        With a restart loaded, the sigma values split each category further. Freeze the
        descriptor and check which category the frozen parameters are in::

            >>> model = read_model('nep4_PbTe.txt', restart_file='nep4_PbTe.restart')
            >>> frozen = model.set_restart_sigma(strategy='constant', value=0.0,
            ...                                  component='descriptor', target='all')
            >>> frozen.parameter_counts
            {'network_weights': {'total': 1921, 'frozen': 0, 'unset': 0},
             'descriptor': {'total': 360, 'frozen': 360, 'unset': 0}}
        """
        if self.restart_parameters is None:
            return _model_parameter_counts(self)
        counts = {}
        for component in _RESTART_COMPONENTS:
            component_counts = _restart_sigma_counts(self, component)
            if component_counts['total'] > 0:
                counts[component] = component_counts
        return counts

    def _energy_reference_values(self) -> list[float]:
        """Returns the energy references in the order of :attr:`types`, as the files hold them,
        zero for every species if :attr:`energy_reference` is ``None``, and an empty list for a
        dipole or polarizability model.

        Raises
        ------
        ValueError
            If :attr:`energy_reference` does not hold exactly the species of the model.
        """
        if self.model_type in ('dipole', 'polarizability'):
            return []
        if self.energy_reference is None:
            return [0.0] * len(self.types)
        if set(self.energy_reference) != set(self.types):
            raise ValueError(f'energy_reference holds the species '
                             f'{sorted(self.energy_reference)}, and the model has the species '
                             f'{list(self.types)}')
        return [float(self.energy_reference[symbol]) for symbol in self.types]

    def _restart_availability(self) -> str:
        """Return the one-line summary of the restart-parameter state used by
        :meth:`__str__` and :meth:`_repr_html_`."""
        if self.restart_parameters is None:
            return 'not available'
        return (f'available ({self.n_frozen_parameters} frozen, '
                f'{self.n_unset_parameters} unset)')

    def _require_supported_architecture(self, method: str) -> None:
        """Raises a ValueError if *method* does not support the architecture of this model.

        The structural methods handle networks with one hidden layer.
        """
        if self.n_neuron_second_layer > 0:
            raise ValueError(f'This model has two hidden layers, which {method}() does not '
                             'support.')

    def remove_species(self, species: list[str]) -> 'Model':
        """Remove one or more species from the model.

        Returns a new :class:`Model` with the specified species removed.
        The source model is not modified.

        If ``restart_parameters`` are loaded, they are pruned to match (the
        entries for the removed species/pairs are dropped); the surviving
        entries are left exactly as they were. Use :meth:`set_restart_sigma`
        explicitly afterwards if you want to re-open the SNES search width for
        the surviving parameters before continuing training.

        Typewise cutoffs are pruned to the remaining species.
        The cutoffs of a single remaining species are global cutoffs, which is how ``nep.txt``
        holds them.

        Parameters
        ----------
        species
            Species names to remove.

        Returns
        -------
        Model
            New model with the specified species removed.

        Raises
        ------
        ValueError
            If any of the provided species is not found in the model, or if the model has
            two hidden layers.
        """
        self._require_supported_architecture('remove_species')
        for s in species:
            if s not in self.types:
                raise ValueError(f'{s} is not a species supported by the NEP model')

        new = copy.deepcopy(self)
        types_to_keep = [t for t in self.types if t not in species]
        new.types = tuple(types_to_keep)

        # Prune ANN parameters
        new.ann_parameters = {
            key: value for key, value in new.ann_parameters.items()
            if key in types_to_keep or key.startswith('b1')
        }

        # Prune descriptor weights; key is a (species1, species2) tuple
        new.radial_descriptor_weights = {
            key: value for key, value in new.radial_descriptor_weights.items()
            if key[0] in types_to_keep and key[1] in types_to_keep
        }
        new.angular_descriptor_weights = {
            key: value for key, value in new.angular_descriptor_weights.items()
            if key[0] in types_to_keep and key[1] in types_to_keep
        }
        if new.zbl_parameters is not None:
            new.zbl_parameters = {
                key: value for key, value in new.zbl_parameters.items()
                if key[0] in types_to_keep and key[1] in types_to_keep
            }
        if new.energy_reference is not None:
            new.energy_reference = {
                key: value for key, value in new.energy_reference.items() if key in types_to_keep
            }

        # Prune typewise cutoff lists so remaining species map to correct cutoffs
        if isinstance(self.radial_cutoff, list):
            indices = [i for i, t in enumerate(self.types) if t not in species]
            new.radial_cutoff = [self.radial_cutoff[i] for i in indices]
            new.angular_cutoff = [self.angular_cutoff[i] for i in indices]
            # nep.txt holds the cutoffs of a single species as global cutoffs
            if len(indices) == 1:
                new.radial_cutoff, new.angular_cutoff = new.radial_cutoff[0], new.angular_cutoff[0]

        # Prune restart parameters to match; survivors are left untouched
        if new.restart_parameters is not None:
            for param_type in ['mu', 'sigma']:
                ann_key = f'ann_{param_type}'
                # Keep per-species keys for survivors, global bias keys, and
                # sqrt_epsilon_infinity (charge models)
                new.restart_parameters[ann_key] = {
                    key: value for key, value in new.restart_parameters[ann_key].items()
                    if (key in types_to_keep or key.startswith('b1')
                        or key == 'sqrt_epsilon_infinity')
                }

                # Prune descriptor restart parameters
                for desc_type in ['radial', 'angular']:
                    key = f'{desc_type}_descriptor_{param_type}'
                    new.restart_parameters[key] = {
                        k: v for k, v in new.restart_parameters[key].items()
                        if k[0] in types_to_keep and k[1] in types_to_keep
                    }

        # Recalculate parameter counts
        _recalculate_parameter_counts(new)

        return new

    def keep_species(self, species: list[str]) -> 'Model':
        """Retain only the specified species, removing all others.

        Convenience complement to :meth:`remove_species`. Useful when the set
        of species to drop is large (e.g. isolating two elements from a
        foundation model with dozens of species).

        Parameters
        ----------
        species
            Species names to keep. All other species are removed.

        Returns
        -------
        Model
            New model containing only the requested species.

        Raises
        ------
        ValueError
            If any of the requested species is not in the model, or if the model has two
            hidden layers.
        """
        self._require_supported_architecture('keep_species')
        unknown = [s for s in species if s not in self.types]
        if unknown:
            raise ValueError(
                f'Species not in model: {unknown}'
            )
        to_remove = [s for s in self.types if s not in species]
        return self.remove_species(to_remove)

    def reorder(self, order: list[str]) -> 'Model':
        """Reorder the species in the model.

        Returns a new :class:`Model` with species permuted according to
        ``order``. This is useful for aligning the species order of two
        models that must share the same order when used jointly by GPUMD,
        e.g. a NEP potential and a TNEP dipole/polarizability model
        referenced together via two ``potential`` lines in ``run.in`` and
        ``dump_dipole`` or ``dump_polarizability``.

        The source model is not modified. Since ``ann_parameters``,
        ``radial_descriptor_weights``, ``angular_descriptor_weights``, and
        ``restart_parameters`` are keyed by species name (or species-pair)
        rather than position, reordering only requires updating ``types``
        and, if typewise cutoffs are in use, the positional
        ``radial_cutoff`` and ``angular_cutoff`` lists.

        Parameters
        ----------
        order
            New species order. Must be a permutation of ``self.types``.

        Returns
        -------
        Model
            New model with species reordered.

        Raises
        ------
        ValueError
            If ``order`` is not a permutation of the current species, or if the model has
            two hidden layers.
        """
        self._require_supported_architecture('reorder')
        if sorted(order) != sorted(self.types):
            raise ValueError(
                f'order must be a permutation of the current species {self.types}, '
                f'got {list(order)}'
            )

        new = copy.deepcopy(self)
        new.types = tuple(order)

        if isinstance(self.radial_cutoff, list):
            indices = [self.types.index(t) for t in order]
            new.radial_cutoff = [self.radial_cutoff[i] for i in indices]
            new.angular_cutoff = [self.angular_cutoff[i] for i in indices]

        return new

    def add_species(self,
                    species: list[str],
                    radial_cutoff: float | list[float] = None,
                    angular_cutoff: float | list[float] = None,
                    seed: int | None = None) -> 'Model':
        """Add one or more species to the model.

        Returns a new :class:`Model` with the requested species added. New ANN
        sub-networks and descriptor weight pairs are initialized by drawing
        ``mu`` uniformly from [-1, 1] (matching the GPUMD fresh-model
        initialization); the corresponding restart sigma entries are left
        unset (``NaN``). Call :meth:`set_restart_sigma` afterwards to
        initialize them (e.g. ``model.add_species(['X']).set_restart_sigma()``
        fills only the new entries by default). Charge-specific parameters
        (``w1_charge``) are kept at ``mu = 0`` to preserve stability, also
        matching GPUMD. The C6 head (``w1_vdw``) of a van der Waals model is drawn
        like the energy weights, and kept at ``mu = 0`` in a model that also has charges,
        as GPUMD initializes the two. The energy reference of a new species is zero.
        ``nep`` keeps the energy references of a restart fixed in continued training, so set
        :attr:`energy_reference` of a new species before :meth:`write_restart`.
        Existing parameters (``mu`` and ``sigma``) are left
        untouched. Call :meth:`initialize_parameters` to draw the new values from
        a different distribution instead, or to give ``w1_charge`` a non-zero start.

        Parameters
        ----------
        species
            New species names to add. Appended to ``types`` in the order given.
        radial_cutoff
            Radial cutoff(s) for the new species, in Å, as a single float or a list with
            one value per new species.
            Required when the model uses typewise cutoffs.
            Given for a model with global cutoffs, it turns them into typewise cutoffs,
            with the global values for the species already in the model.
        angular_cutoff
            Angular cutoff(s) for the new species, in Å. Given together with
            ``radial_cutoff``.
        seed
            Seed for the random number generator used to draw the initial ``mu``
            values. Pass an integer for reproducible initialization.

        Returns
        -------
        Model
            New model with updated structure, weights, and restart statistics.

        Raises
        ------
        ValueError
            If the model version is not 4, if the model has two hidden layers, if
            ``restart_parameters`` are not loaded, if any species is already in the
            model, if only one of ``radial_cutoff`` and ``angular_cutoff`` is given, if
            typewise cutoffs are used and neither is given, or if the model has a flexible
            ZBL potential, which has no parameters for the pairs the new species form.
        """
        if self.version != 4:
            raise ValueError(
                f'add_species() only supports NEP4 models; got version {self.version}.'
            )
        self._require_supported_architecture('add_species')
        if _is_flexible_zbl(self.zbl):
            raise ValueError(
                'add_species() does not support a model with a flexible ZBL potential, '
                'which has no zbl_parameters for the pairs the new species form.'
            )
        for s in species:
            if s in self.types:
                raise ValueError(f'{s!r} is already in the model.')
        if self.restart_parameters is None:
            raise ValueError(
                'restart_parameters must be loaded before calling add_species(). '
                'Pass restart_file= to read_model() or call model.read_restart() first.'
            )

        if (radial_cutoff is None) != (angular_cutoff is None):
            raise ValueError('Provide both radial_cutoff and angular_cutoff, or neither.')
        if isinstance(self.radial_cutoff, list) and radial_cutoff is None:
            raise ValueError(
                'Model uses typewise cutoffs; provide radial_cutoff and angular_cutoff '
                'for the new species.'
            )
        if radial_cutoff is not None:
            rc_list = ([radial_cutoff] * len(species)
                       if isinstance(radial_cutoff, (int, float)) else list(radial_cutoff))
            ac_list = ([angular_cutoff] * len(species)
                       if isinstance(angular_cutoff, (int, float)) else list(angular_cutoff))
            if len(rc_list) != len(species) or len(ac_list) != len(species):
                raise ValueError(
                    'Length of radial_cutoff/angular_cutoff must match the number of new species.'
                )

        new = copy.deepcopy(self)

        n_input = _number_of_network_inputs(
            self.n_descriptor_radial + self.n_descriptor_angular, self.model_type)
        n_neuron = self.n_neuron
        is_charged = self.model_type == 'potential_with_charges'
        all_types_after = list(self.types) + list(species)
        rng = np.random.default_rng(seed)

        def _rand(shape):
            return rng.uniform(-1.0, 1.0, size=shape)

        # Step 1: New ANN sub-networks
        w1_shape = (n_neuron,) if is_charged or self.vdw else (1, n_neuron)
        for s_new in species:
            w0_vals = _rand((n_neuron, n_input))
            b0_vals = _rand((n_neuron, 1))
            w1_vals = _rand(w1_shape)
            s_params = {'w0': w0_vals.copy(), 'b0': b0_vals.copy(), 'w1': w1_vals.copy()}
            if is_charged:
                s_params['w1_charge'] = np.zeros(n_neuron)
            if self.vdw:
                s_params['w1_vdw'] = np.zeros(n_neuron) if is_charged else _rand(n_neuron)
            new.ann_parameters[s_new] = s_params

            mu_entry = {key: value.copy() for key, value in s_params.items()}
            sigma_entry = {key: np.full(value.shape, np.nan) for key, value in s_params.items()}
            new.restart_parameters['ann_mu'][s_new] = mu_entry
            new.restart_parameters['ann_sigma'][s_new] = sigma_entry

        # Step 2: New descriptor weight pairs
        n_r = (self.n_max_radial + 1, self.n_basis_radial + 1)
        n_a = (self.n_max_angular + 1, self.n_basis_angular + 1)
        existing_pairs = set(self.radial_descriptor_weights)
        new_pairs = {
            (s1, s2)
            for s1 in all_types_after for s2 in all_types_after
            if (s1, s2) not in existing_pairs
        }
        for pair in new_pairs:
            r_vals = _rand(n_r)
            a_vals = _rand(n_a)
            new.radial_descriptor_weights[pair] = r_vals.copy()
            new.angular_descriptor_weights[pair] = a_vals.copy()
            new.restart_parameters['radial_descriptor_mu'][pair] = r_vals
            new.restart_parameters['angular_descriptor_mu'][pair] = a_vals
            new.restart_parameters['radial_descriptor_sigma'][pair] = np.full(n_r, np.nan)
            new.restart_parameters['angular_descriptor_sigma'][pair] = np.full(n_a, np.nan)

        # Step 3: Update types and typewise cutoffs
        new.types = tuple(all_types_after)
        if new.energy_reference is not None:
            new.energy_reference.update({s_new: 0.0 for s_new in species})
        if radial_cutoff is not None:
            if isinstance(self.radial_cutoff, list):
                new.radial_cutoff = list(self.radial_cutoff) + rc_list
                new.angular_cutoff = list(self.angular_cutoff) + ac_list
            else:
                n_types = len(self.types)
                new.radial_cutoff = [self.radial_cutoff] * n_types + rc_list
                new.angular_cutoff = [self.angular_cutoff] * n_types + ac_list

        # Step 4: Recalculate parameter counts
        _recalculate_parameter_counts(new)

        return new

    def write(self, filename: str, restart_file: str = None) -> None:
        """Write NEP model to file in `nep.txt` format.

        The file is in format 1 of GPUMD, as ``nep`` writes it.

        Parameters
        ----------
        filename
            Output file name for the NEP model.
        restart_file
            If provided, also write restart parameters to this file in
            `nep.restart` format. Defaults to None.

        Raises
        ------
        ValueError
            If the network weights or ``q_scaler`` do not match the architecture that
            :attr:`model_type`, :attr:`n_neuron` and :attr:`n_neuron_second_layer` describe,
            if :attr:`model_type`, :attr:`charge_mode` and :attr:`vdw` describe no model of
            format 1, if a model with charges has typewise cutoffs, which format 1 does not
            allow, or if the file would hold a value that GPUMD does not read, such as a
            parameter outside the range of single precision.
            Neither file is written then.
            The restart is refused for the reasons given in :meth:`write_restart`.
        """
        _require_nep4(self.version)
        _check_network_architecture(self, self.ann_parameters)
        model_name = self._format_1_model_name()
        has_typewise_cutoffs = np.ndim(self.radial_cutoff) > 0
        if model_name in ('qnep1', 'qnep2') and has_typewise_cutoffs:
            raise ValueError(f'A {model_name} model cannot have typewise cutoffs.')
        zbl_rows = []
        if _is_flexible_zbl(self.zbl):
            zbl_rows = _flexible_zbl_rows(self.types, self.zbl_parameters)
        cutoffs = (zip(self.radial_cutoff, self.angular_cutoff) if has_typewise_cutoffs
                   else [(self.radial_cutoff, self.angular_cutoff)])
        l_max = [self.l_max_3b, self.l_max_4b, self.l_max_5b, self.has_q_112, self.has_q_123,
                 self.has_q_233, self.has_q_134]
        # the fields in the order of write_nep_header in src/main_nep/common/nep_io.cu of GPUMD
        header = [
            f'nep {len(self.types)} {" ".join(self.types)}',
            'format_version 1',
            f'model {model_name}',
            ' '.join(['cutoff'] + [_format_header_float(rc) for pair in cutoffs for rc in pair]
                     + [str(self.max_neighbors_radial), str(self.max_neighbors_angular)]),
            f'n_max {self.n_max_radial} {self.n_max_angular}',
            f'basis_size {self.n_basis_radial} {self.n_basis_angular}',
            ' '.join(['l_max'] + [str(value) for value in l_max]),
            f'ann {self.n_neuron} {self.n_neuron_second_layer}',
        ]
        if self.model_type not in ('dipole', 'polarizability'):
            header.append(' '.join(['energy_reference']
                                   + [f'{v:.17g}' for v in self._energy_reference_values()]))
        if self.zbl is not None:
            zbl_tokens = list(self.zbl)
            if self.zbl_typewise_cutoff_factor is not None:
                zbl_tokens.append(self.zbl_typewise_cutoff_factor)
            header.append(f'zbl {" ".join(map(_format_header_float, zbl_tokens))}')
        parameters = _network_parameter_values(
            self.ann_parameters, self.types, self.model_type, self.n_neuron_second_layer,
            self.sqrt_epsilon_infinity)
        parameters += _descriptor_parameter_values(
            self.radial_descriptor_weights, self.angular_descriptor_weights, self.types)
        blocks = [('parameters', parameters), ('q_scaler', self.q_scaler)]
        if zbl_rows:
            blocks.append(('zbl_parameters', np.concatenate(zbl_rows)))
        lines = header
        for name, values in blocks:
            lines.append(f'@ {name} {len(values)}')
            lines.extend(_format_header_float(v) for v in values)
        try:
            _get_format_1_contents(filename, lines)
        except ValueError as error:
            raise ValueError(f'{filename} is not written, since it could not be read back: '
                             f'{error}') from error
        restart_lines = None if restart_file is None else self._restart_lines(restart_file)

        _write_lines(filename, lines)
        if restart_lines is not None:
            _write_lines(restart_file, restart_lines)

    def _format_1_model_name(self) -> str:
        """Returns the value of the field ``model`` of format 1 for this model."""
        key = (self.model_type, self.charge_mode, self.vdw)
        if key not in _FORMAT_1_MODEL_NAMES:
            raise ValueError(f'No NEP model has model_type {self.model_type}, charge_mode '
                             f'{self.charge_mode} and vdw {self.vdw}.')
        return _FORMAT_1_MODEL_NAMES[key]

    def read_restart(self, filename: str):
        """Parses a file in `nep.restart` format and saves the
        content in the form of mean and standard deviation for each
        parameter in the corresponding NEP model.

        Parameters
        ----------
        filename
            Input file name.

        Raises
        ------
        ValueError
            If the file does not hold one row per parameter of the model, or if a file in
            format 1 holds energy references that differ from :attr:`energy_reference`.
        """
        mu, sigma, energy_reference = _get_restart_contents(filename)
        restart_parameters = np.array([mu, sigma]).T
        if energy_reference is not None and energy_reference != self._energy_reference_values():
            raise ValueError(f'Invalid restart file; the energy references {energy_reference} '
                             'differ from those of the model, '
                             f'{self._energy_reference_values()}')

        n_network_passes = _number_of_network_passes(self.model_type)
        is_charged_model = self.model_type == 'potential_with_charges'

        n1 = self.n_ann_parameters * n_network_passes
        n2 = n1 + self.n_descriptor_parameters
        if len(restart_parameters) < n2:
            raise ValueError(
                f'Invalid restart file; expected {n2} parameter values, '
                f'found {len(restart_parameters)} -- file may be truncated'
            )
        elif len(restart_parameters) > n2:
            raise ValueError(
                f'Invalid restart file; expected {n2} parameter values, '
                f'found {len(restart_parameters)} -- file may contain extra or corrupted data'
            )
        ann_parameters = restart_parameters[:n1]
        descriptor_parameters = np.array(restart_parameters[n1:n2])

        n_input = _number_of_network_inputs(
            self.n_descriptor_radial + self.n_descriptor_angular, self.model_type)
        restart = {}

        for i, content_type in enumerate(['mu', 'sigma']):
            ann = _sort_ann_parameters(ann_parameters[:, i],
                                       list(self.types),
                                       self.n_neuron,
                                       n_input,
                                       self.model_type,
                                       is_charged_model,
                                       self.n_neuron_second_layer,
                                       self.vdw)
            radial, angular = _sort_descriptor_parameters(descriptor_parameters[:, i],
                                                          self.types,
                                                          self.n_max_radial,
                                                          self.n_basis_radial,
                                                          self.n_max_angular,
                                                          self.n_basis_angular,
                                                          pair_major=energy_reference is not None)

            restart[f'ann_{content_type}'] = ann
            restart[f'radial_descriptor_{content_type}'] = radial
            restart[f'angular_descriptor_{content_type}'] = angular
        self.restart_parameters = restart

    def write_restart(self, filename: str):
        """Write the restart parameters to file in `nep.restart` format.

        The file is in format 1 of GPUMD, as ``nep`` writes it.

        Parameters
        ----------
        filename
            Output file name.

        Raises
        ------
        ValueError
            If ``restart_parameters`` is not loaded, or if any restart sigma
            value is unset (``NaN``), e.g. because :meth:`add_species` or
            :meth:`augment` were called without a follow-up
            :meth:`set_restart_sigma` to initialize the sigma of the newly
            created parameters, if the restart network weights or ``q_scaler`` do not
            match the architecture of the model, or if the file would hold a value that GPUMD
            does not read, such as a mean outside the range of single precision.
            The file is not written then.
        """
        _write_lines(filename, self._restart_lines(filename))

    def _restart_lines(self, filename: str) -> list[str]:
        """Returns the lines of ``nep.restart`` in format 1, refused for the reasons given in
        :meth:`write_restart`.

        Parameters
        ----------
        filename
            Output file name, for the messages.
        """
        if self.restart_parameters is None:
            raise ValueError(
                'restart_parameters is not loaded; nothing to write. Pass restart_file= '
                'to read_model(), call Model.read_restart(), or call '
                'Model.set_restart_sigma() to bootstrap one from the current model '
                'parameters before write_restart().'
            )
        for _, sigma_container, sigma_key in _restart_leaves(self, self.restart_parameters):
            if np.any(np.isnan(np.asarray(sigma_container[sigma_key], dtype=float))):
                raise ValueError(
                    f'restart_parameters contains an unset (NaN) sigma value for '
                    f'{sigma_key!r}. Call Model.set_restart_sigma() to initialize it '
                    'before write_restart().'
                )
        for parameter in ['mu', 'sigma']:
            _check_network_architecture(self, self.restart_parameters[f'ann_{parameter}'])
        columns = []
        for parameter in ['mu', 'sigma']:
            ann_parameters = self.restart_parameters[f'ann_{parameter}']
            column = _network_parameter_values(
                ann_parameters, self.types, self.model_type, self.n_neuron_second_layer,
                ann_parameters.get('sqrt_epsilon_infinity'))
            column += _descriptor_parameter_values(
                self.restart_parameters[f'radial_descriptor_{parameter}'],
                self.restart_parameters[f'angular_descriptor_{parameter}'], self.types)
            columns.append(column)

        energy_reference = self._energy_reference_values()
        # the records in the order of write_nep_restart in src/main_nep/common/nep_io.cu of GPUMD
        lines = ['nep_restart',
                 ' '.join(['energy_reference', str(len(energy_reference))]
                          + [f'{v:.17g}' for v in energy_reference]),
                 f'parameters {len(columns[0])}']
        lines.extend(f'{_format_header_float(mu)} {_format_header_float(sigma)}'
                     for mu, sigma in zip(*columns))
        try:
            _get_format_1_restart_contents(filename, ' '.join(lines).split())
        except IOError as error:
            raise ValueError(f'{filename} is not written, since it could not be read back: '
                             f'{error}') from error
        return lines

    def initialize_parameters(self,
                              strategy: str = 'uniform',
                              *,
                              value: float = None,
                              low: float = None,
                              high: float = None,
                              mean: float = None,
                              std: float = None,
                              species: str | list[str] = None,
                              component: str | list[str] = None,
                              target: str = 'unset',
                              seed: int | None = None) -> 'Model':
        """Initialize parameter values from a distribution.

        Returns a new :class:`Model` in which the parameters selected by
        *target*/*species*/*component* are drawn according to *strategy*. The source model is
        not modified. Every sigma value is left exactly as it was, so
        :meth:`set_restart_sigma` remains the only method that assigns sigma.

        Both the parameter values of the model (:attr:`ann_parameters` and the descriptor
        weights, i.e. what goes into ``nep.txt``) and the corresponding ``mu`` entries of
        :attr:`restart_parameters` (the SNES mean, i.e. what goes into ``nep.restart``) are
        written. Only the selected positions are touched, since for a trained model the two
        are not the same thing: ``nep.txt`` holds the best parameters found so far while
        the restart holds the mean of the search distribution.

        :attr:`sqrt_epsilon_infinity` is the one parameter no strategy reaches, whatever
        *target*/*species*/*component* select. Every other parameter may take any value, but
        ``epsilon_infinity`` is the square of this one, the high-frequency dielectric
        constant, so a drawn value that is negative or close to zero is not a starting point.
        Set it through the ``sqrt_epsilon_infinity`` argument of :meth:`augment` instead,
        which defaults to 1.

        The main use is to give the parameters created by :meth:`augment` a starting point
        other than zero::

            model.augment(n_neuron=40) \\
                 .initialize_parameters(strategy='uniform', low=-1, high=1, seed=42) \\
                 .set_restart_sigma(strategy='constant', value=0.0, target='set') \\
                 .set_restart_sigma(target='unset')

        The order matters. :meth:`initialize_parameters` has to come before the
        :meth:`set_restart_sigma` call that fills the unset sigma values, because an unset
        sigma is what marks a parameter as new. Initializing the values first also makes the
        default sigma strategy meaningful for the new parameters, since
        ``strategy='scale_mu'`` computes ``sigma = max(floor, factor * |mu|)``, which is just
        the floor as long as ``mu`` is zero.

        Parameters
        ----------
        strategy
            How to draw the new values at the selected positions:

            - ``'uniform'`` (default): ``value ~ U(low, high)``. Drawing from
              ``U(-1, 1)`` reproduces what :meth:`add_species` does for a new sub-network.
            - ``'constant'``: every selected parameter is set to ``value``.
            - ``'normal'``: ``value ~ N(mean, std)``.

            The values are used as drawn, including negative ones.
        value
            Value for ``strategy='constant'``.
        low, high
            Bounds for ``strategy='uniform'``.
        mean, std
            Parameters of the normal distribution for ``strategy='normal'``.
        species
            Restrict the update to one or more species (and descriptor pairs involving them).
            ``None`` (default) applies to all species; the global shared bias is only
            included when ``species`` is ``None``.
        component
            Restrict the update to one or more of ``'network_weights'``, ``'descriptor'``,
            ``'charge_head'``. ``None`` (default) applies to all of them. ``'charge_head'``
            reaches ``w1_charge`` only, ``sqrt_epsilon_infinity`` being excluded as described
            above.
        target
            Which parameters to initialize, selected by the state of the corresponding
            *sigma*: ``'unset'`` (default) only the parameters whose sigma is unset (``NaN``),
            i.e. those newly created by :meth:`augment` or :meth:`add_species`; ``'set'`` only
            those that are already part of the search; ``'all'`` every selected parameter.
            A value of zero is not used as the marker, since a trained parameter may be zero.
        seed
            Seed for the random number generator. Pass an integer for reproducibility.

        Returns
        -------
        Model
            New model with the selected parameter values initialized.

        Raises
        ------
        ValueError
            If ``restart_parameters`` is not loaded, if ``strategy``/``target``/``component``
            is not recognized, or if a strategy-specific required argument is missing.

        Example
        -------
        Give the neurons that :meth:`augment` added a random starting point::

            >>> # xdoctest: +SKIP
            >>> model = read_model('nep.txt', restart_file='nep.restart')
            >>> grown = model.augment(n_neuron=40)
            >>> grown.ann_parameters['Pb']['w0'][30:].any()      # new rows are zero
            False
            >>> initialized = grown.initialize_parameters(low=-1, high=1, seed=42)
            >>> initialized.ann_parameters['Pb']['w0'][30:].any()
            True
        """
        valid_strategies = {'constant', 'uniform', 'normal'}
        if strategy not in valid_strategies:
            raise ValueError(
                f'strategy must be one of {sorted(valid_strategies)}; got {strategy!r}'
            )
        if target not in ('unset', 'set', 'all'):
            raise ValueError(f"target must be 'unset', 'set', or 'all'; got {target!r}")
        if strategy == 'constant' and value is None:
            raise ValueError("strategy='constant' requires value.")
        if strategy == 'uniform' and (low is None or high is None):
            raise ValueError("strategy='uniform' requires low and high.")
        if strategy == 'normal' and (mean is None or std is None):
            raise ValueError("strategy='normal' requires mean and std.")
        if self.restart_parameters is None:
            raise ValueError(
                'restart_parameters must be loaded before calling initialize_parameters(), '
                'since the sigma values are what mark a parameter as new. Pass restart_file= '
                'to read_model(), call model.read_restart(), or call '
                'Model.set_restart_sigma() to bootstrap one first.'
            )

        new = copy.deepcopy(self)
        rng = np.random.default_rng(seed)
        kw = dict(value=value, low=low, high=high, mean=mean, std=std)

        for container, key, owner, name in _model_parameter_leaves(new, component, species):
            if name == 'sqrt_epsilon_infinity':
                # Deliberately left out of every strategy. The other parameters may take any
                # value, but epsilon_infinity is the square of this one, the high-frequency
                # dielectric constant, so a drawn value that is negative or close to zero is
                # not a starting point. augment(charge_head=True) sets it, via its
                # sqrt_epsilon_infinity argument, and that value is what training starts from.
                continue
            restart_leaf = _restart_leaf_for(new.restart_parameters, owner, name, key)
            if restart_leaf is None:
                continue
            mu_container, sigma_container, restart_key = restart_leaf
            sigma = sigma_container[restart_key]

            if np.isscalar(sigma) or isinstance(sigma, (float, int)):
                is_unset = np.isnan(float(sigma))
                apply_here = (
                    target == 'all' or (target == 'unset' and is_unset)
                    or (target == 'set' and not is_unset)
                )
                if not apply_here:
                    continue
                new_value = float(_draw_values(strategy, rng, **kw))
                # sqrt_epsilon_infinity is the one leaf whose container is the model, and
                # it is skipped above, so every container reaching this write is a dict.
                container[key] = new_value
                mu_container[restart_key] = new_value
                continue

            values = _leaf_get(container, key)
            mu = mu_container[restart_key]
            if np.shape(values) != np.shape(sigma) or np.shape(mu) != np.shape(sigma):
                raise ValueError(
                    f'Shape mismatch for {name!r}: the model holds {np.shape(values)} while '
                    f'the restart holds {np.shape(mu)}. initialize_parameters() cannot map '
                    'the two onto each other.'
                )
            if target == 'unset':
                mask = np.isnan(sigma)
            elif target == 'set':
                mask = ~np.isnan(sigma)
            else:
                mask = np.ones_like(sigma, dtype=bool)
            if not np.any(mask):
                continue
            drawn = _draw_values(strategy, rng, size=int(np.count_nonzero(mask)), **kw)
            values[mask] = drawn
            mu[mask] = drawn

        return new

    def set_restart_sigma(self,
                          strategy: str = 'scale_mu',
                          *,
                          value: float = None,
                          factor: float = None,
                          floor: float = 1e-6,
                          low: float = None,
                          high: float = None,
                          mean: float = None,
                          std: float = None,
                          species: str | list[str] = None,
                          component: str | list[str] = None,
                          target: str = 'unset',
                          seed: int | None = None) -> 'Model':
        """Assign SNES restart sigma values.

        Returns a new :class:`Model` with sigma values updated according to
        *strategy*, at the positions selected by *target*/*species*/*component*.
        ``mu`` and every other field are left unchanged. This is the only
        method that ever assigns sigma values; the structural methods
        (:meth:`remove_species`, :meth:`keep_species`, :meth:`add_species`,
        :meth:`augment`, :meth:`prune`) leave the sigma of the parameters they keep
        untouched and mark newly created parameters' sigma as unset (``NaN``) rather
        than computing a value inline. Parameter values are assigned by
        :meth:`initialize_parameters` instead, which in turn never touches a sigma.

        If ``restart_parameters`` is not loaded, it is created first: ``mu`` is
        copied from the model's current (trained) parameters, and every sigma
        is initialized as unset (``NaN``). This makes it possible to bootstrap
        a ``nep.restart`` file "from scratch" for a plain ``nep.txt`` model.

        Parameters
        ----------
        strategy
            How to compute new sigma values at the selected positions:

            - ``'constant'``: ``sigma = value``.
            - ``'scale_mu'`` (default): ``sigma = max(floor, factor * |mu|)``,
              re-opening the SNES search width in proportion to each
              parameter's magnitude. ``factor`` defaults to ``0.1`` for this
              strategy.
            - ``'scale_sigma'``: ``sigma = sigma * factor``. Requires the
              selected sigma values to already be set (not ``NaN``).
            - ``'uniform'``: draw ``sigma ~ U(low, high)``.
            - ``'normal'``: draw ``sigma = |N(mean, std)|``.
        value
            Sigma value for ``strategy='constant'``.
        factor
            Scale factor for ``strategy='scale_mu'`` (default ``0.1`` if not
            given) or ``strategy='scale_sigma'`` (required).
        floor
            Minimum sigma for ``strategy='scale_mu'``.
        low, high
            Bounds for ``strategy='uniform'``. Since a sigma is a standard
            deviation, ``low`` must be positive and smaller than ``high``, which
            keeps every drawn value positive. Use ``strategy='constant'`` for a
            single value rather than ``low == high``.
        mean, std
            Parameters of the normal distribution for ``strategy='normal'``.
        species
            Restrict the update to one or more species (and descriptor pairs
            involving them). ``None`` (default) applies to all species; global
            parameters (the shared bias, ``sqrt_epsilon_infinity``) are only
            included when ``species`` is ``None``.
        component
            Restrict the update to one or more of ``'network_weights'``,
            ``'descriptor'``, ``'charge_head'``. ``None`` (default) applies to
            all three.
        target
            Which existing sigma values to update: ``'unset'`` (default) only
            fills in ``NaN`` entries (e.g. those left by :meth:`add_species`/
            :meth:`augment`); ``'set'`` only updates already-set entries;
            ``'all'`` updates every selected entry regardless of its current
            value.
        seed
            Seed for the random number generator used by the ``'uniform'`` and
            ``'normal'`` strategies. Pass an integer for reproducibility.

        Returns
        -------
        Model
            New model with updated restart sigma values.

        Raises
        ------
        ValueError
            If ``strategy``/``target``/``component`` is not recognized, if a
            strategy-specific required argument is missing, if
            ``strategy='uniform'`` is given bounds that would admit a
            non-positive sigma, or if ``strategy='scale_sigma'`` is applied to a
            still-unset (``NaN``) sigma value.
        """
        valid_strategies = {'constant', 'scale_mu', 'scale_sigma', 'uniform', 'normal'}
        if strategy not in valid_strategies:
            raise ValueError(
                f'strategy must be one of {sorted(valid_strategies)}; got {strategy!r}'
            )
        if target not in ('unset', 'set', 'all'):
            raise ValueError(f"target must be 'unset', 'set', or 'all'; got {target!r}")
        if strategy == 'constant' and value is None:
            raise ValueError("strategy='constant' requires value.")
        if strategy == 'scale_mu' and factor is None:
            factor = 0.1
        if strategy == 'scale_sigma' and factor is None:
            raise ValueError("strategy='scale_sigma' requires factor.")
        if strategy == 'uniform' and (low is None or high is None):
            raise ValueError("strategy='uniform' requires low and high.")
        # A sigma is a standard deviation, so the whole interval has to be positive. Both
        # checks are needed: numpy samples between the two bounds whatever their order, so a
        # positive low on its own does not bound the draw from below.
        if strategy == 'uniform' and low <= 0:
            raise ValueError(
                "strategy='uniform' requires a positive low, since sigma is a standard "
                f'deviation; got low={low!r}.'
            )
        if strategy == 'uniform' and low >= high:
            raise ValueError(
                "strategy='uniform' requires low < high, so that every drawn sigma stays "
                f"positive; got low={low!r} and high={high!r}. Use strategy='constant' for a "
                'single value.'
            )
        if strategy == 'normal' and (mean is None or std is None):
            raise ValueError("strategy='normal' requires mean and std.")

        new = copy.deepcopy(self)
        if new.restart_parameters is None:
            new.restart_parameters = _new_restart_parameters_from_model(new)

        rng = np.random.default_rng(seed)
        kw = dict(value=value, factor=factor, floor=floor, low=low, high=high, mean=mean, std=std)
        for mu, sigma_container, sigma_key in _restart_leaves(
            new, new.restart_parameters, component, species
        ):
            _apply_sigma_strategy(mu, sigma_container, sigma_key, strategy, target, rng, **kw)

        return new

    def augment(self,
                n_neuron: int = None,
                l_max_4b: int = None,
                l_max_5b: int = None,
                has_q_112: bool = None,
                has_q_123: bool = None,
                has_q_233: bool = None,
                has_q_134: bool = None,
                charge_head: bool = False,
                charge_mode: int = 1,
                sqrt_epsilon_infinity: float = 1.0) -> 'Model':
        """Augment the model by adding neurons, descriptor terms, or a charge output head.

        Returns a new :class:`Model` with the requested structural changes applied.
        The source model is not modified. Existing parameter values (``mu`` and
        ``sigma``) are preserved exactly; new parameters are initialized to
        ``mu = 0``, with the corresponding restart sigma left unset (``NaN``).
        ``sqrt_epsilon_infinity`` is the one exception: ``epsilon_infinity`` is its square,
        a dielectric constant, so zero is not a value it can take. It starts at the value of
        the ``sqrt_epsilon_infinity`` argument (1 by default) instead.
        Call :meth:`set_restart_sigma` afterwards to initialize the new sigma
        entries (e.g. ``model.augment(n_neuron=40).set_restart_sigma()`` fills
        only the new entries by default). To give the new parameters a starting
        value other than zero, call :meth:`initialize_parameters` before that, since
        an unset sigma is what marks a parameter as new.

        Parameters
        ----------
        n_neuron
            Target neuron count; must be >= current. ``None`` leaves unchanged.
        l_max_4b
            Target 4-body flag, 0 or 2; must be >= current. ``None`` leaves unchanged.
        l_max_5b
            Target 5-body flag. A positive value enables the term and is stored as 1, and
            ``0`` on a model with the term raises. ``None`` leaves unchanged.
        has_q_112
            ``True`` enables the q_112 5-body descriptor; ``None`` or ``False`` leaves
            the current state unchanged (disabling an already-enabled term raises).
        has_q_123
            Same as ``has_q_112`` but for the q_123 term.
        has_q_233
            Same as ``has_q_112`` but for the q_233 term.
        has_q_134
            Same as ``has_q_112`` but for the q_134 term.
        charge_head
            If ``True``, promote a ``potential`` model to ``potential_with_charges`` by
            adding a charge output head (w1_charge per species and sqrt_epsilon_infinity).
        charge_mode
            Charge algorithm variant to record for the new charge head; must be 1 or 2.
            1 corresponds to a qNEP model, including both real- and reciprocal-space
            contributions. 2 corresponds to a qNEP model, including the reciprocal-space
            contribution only. Only meaningful when ``charge_head=True``.
        sqrt_epsilon_infinity
            Starting value for the new ``sqrt_epsilon_infinity`` parameter, used only when
            ``charge_head=True``. Must be positive: ``epsilon_infinity`` is its square, the
            high-frequency dielectric constant. The default of 1 corresponds to no dielectric
            screening, which is the neutral starting point for training. This is the one
            parameter ``augment`` does not leave at zero, and :meth:`initialize_parameters`
            skips it for the same reason, so the value given here is the one that reaches
            training.

        Returns
        -------
        Model
            New model with updated structure, weights, and restart statistics.

        Raises
        ------
        ValueError
            If the model has two hidden layers, if
            ``restart_parameters`` is not loaded, if ``n_neuron`` is smaller than the
            current value, if ``l_max_4b`` is neither 0 nor 2,
            if a higher-body term attempts to
            disable an already-enabled term, if ``charge_head=True`` on a model that
            is not of type ``potential`` or comes with a non-positive
            ``sqrt_epsilon_infinity``, or if the augmented model would have more than 150
            network inputs or more than 135 angular descriptor components, the limits of
            the ``gpumd`` executable of GPUMD and of CPUNEP, or more than 300 neurons, the
            limit of format 1 of ``nep.txt`` and of CPUNEP.
            The ``nep`` executable of GPUMD trains models of at most 103 descriptor
            components, 90 of them angular, and of at most 120 neurons.
        NotImplementedError
            If ``charge_head=True`` on a model with a van der Waals term.
        """
        # Structural checks (independent of restart)
        if self.version != 4:
            raise ValueError(
                f'augment() only supports NEP4 models; got version {self.version}.'
            )
        self._require_supported_architecture('augment')
        if n_neuron is not None and n_neuron < self.n_neuron:
            raise ValueError(
                f'n_neuron ({n_neuron}) must be >= current n_neuron ({self.n_neuron}); '
                'use prune() to reduce.'
            )
        _check_l_max_4b(l_max_4b)
        _check_l_max_5b(l_max_5b)
        new_terms = _resolve_higher_body_terms(
            self, (l_max_4b, l_max_5b, has_q_112, has_q_123, has_q_233, has_q_134))
        for name, new_value in zip(_HIGHER_BODY_TERMS, new_terms):
            if getattr(self, name) and not new_value:
                raise ValueError(
                    f'Cannot disable {name} via augment(); '
                    'use prune() to disable descriptor terms.'
                )
        if charge_head and self.model_type != 'potential':
            raise ValueError(
                f'charge_head=True requires model_type="potential"; '
                f'got "{self.model_type}".'
            )
        if charge_head and self.vdw:
            raise NotImplementedError(
                'charge_head=True is not implemented for a model with a van der Waals term.'
            )
        if charge_head and charge_mode not in (1, 2):
            raise ValueError(f'charge_mode must be 1 or 2; got {charge_mode}.')
        if charge_head and not float(sqrt_epsilon_infinity) > 0:
            raise ValueError(
                'sqrt_epsilon_infinity must be positive; got '
                f'{sqrt_epsilon_infinity}. epsilon_infinity is its square, the '
                'high-frequency dielectric constant.'
            )
        if self.restart_parameters is None:
            raise ValueError(
                'restart_parameters must be loaded before calling augment(). '
                'Pass restart_file= to read_model() or call model.read_restart() first.'
            )

        new = copy.deepcopy(self)

        # Resolve new structural parameters
        new_n_neuron = n_neuron if n_neuron is not None else self.n_neuron

        new_l_max_enh = self.l_max_3b + sum(value > 0 for value in new_terms)
        new_n_desc_angular = (self.n_max_angular + 1) * new_l_max_enh
        new_n_desc = self.n_descriptor_radial + new_n_desc_angular
        new_n_input = _number_of_network_inputs(new_n_desc, self.model_type)
        max_n_desc = _MAX_N_DESCRIPTOR - (new_n_input - new_n_desc)
        if new_n_desc > max_n_desc or new_n_desc_angular > _MAX_N_DESCRIPTOR_ANGULAR:
            raise ValueError(
                f'The augmented model would have {new_n_desc} descriptor components, '
                f'{new_n_desc_angular} of them angular; the gpumd executable of GPUMD and '
                f'CPUNEP support at most {max_n_desc}, {_MAX_N_DESCRIPTOR_ANGULAR} of them '
                'angular.'
            )
        if new_n_neuron > _MAX_NEURON:
            raise ValueError(
                f'The augmented model would have {new_n_neuron} neurons; format 1 of nep.txt '
                f'and CPUNEP support at most {_MAX_NEURON}.'
            )
        delta_neuron = new_n_neuron - self.n_neuron
        _, kept_in_new = _kept_descriptor_columns(self, new_terms)

        keys = self.types

        # Step 1: Expand descriptor dimensions (new columns in w0, new q_scaler entries) and
        # neuron count (new entries of every head along its neuron axis). The temperature of
        # a temperature model stays the last column.
        for s in keys:
            for params, fill in ((new.ann_parameters[s], 0.0),
                                 (new.restart_parameters['ann_mu'][s], 0.0),
                                 (new.restart_parameters['ann_sigma'][s], np.nan)):
                for name, value in params.items():
                    head, _ = _split_network_suffix(name)
                    if head == 'w0':
                        value = _insert_filled_columns(value, kept_in_new, new_n_input, fill)
                    params[name] = _append_filled(value, delta_neuron, _NEURON_AXIS[head], fill)
        new.q_scaler = _insert_filled_columns(
            np.array([new.q_scaler]), kept_in_new, new_n_input, 1.0)[0].tolist()

        # Step 2: Add charge output head
        if charge_head:
            new.model_type = 'potential_with_charges'
            new.charge_mode = charge_mode
            new.sqrt_epsilon_infinity = float(sqrt_epsilon_infinity)
            for s in keys:
                cur_w1 = new.ann_parameters[s]['w1']  # (1, new_n_neuron)
                new.ann_parameters[s]['w1'] = cur_w1[0, :]  # flatten to 1D
                new.ann_parameters[s]['w1_charge'] = np.zeros(new_n_neuron)

                cur_mu_w1 = new.restart_parameters['ann_mu'][s]['w1']
                new.restart_parameters['ann_mu'][s]['w1'] = cur_mu_w1[0, :]
                new.restart_parameters['ann_mu'][s]['w1_charge'] = np.zeros(new_n_neuron)

                cur_sigma_w1 = new.restart_parameters['ann_sigma'][s]['w1']
                new.restart_parameters['ann_sigma'][s]['w1'] = cur_sigma_w1[0, :]
                new.restart_parameters['ann_sigma'][s]['w1_charge'] = np.full(
                    new_n_neuron, np.nan
                )

            new.restart_parameters['ann_mu']['sqrt_epsilon_infinity'] = float(
                sqrt_epsilon_infinity
            )
            new.restart_parameters['ann_sigma']['sqrt_epsilon_infinity'] = float('nan')

        # Step 3: Update header metadata
        for name, value in zip(_HIGHER_BODY_TERMS, new_terms):
            setattr(new, name, value)
        new.n_descriptor_angular = new_n_desc_angular
        new.n_neuron = new_n_neuron

        # Step 4: Recalculate parameter counts
        _recalculate_parameter_counts(new)

        return new

    def prune(self,
              n_neuron: int = None,
              l_max_4b: int = None,
              l_max_5b: int = None,
              has_q_112: bool = None,
              has_q_123: bool = None,
              has_q_233: bool = None,
              has_q_134: bool = None,
              charge_head: bool = False) -> 'Model':
        """Prune the model by removing neurons, disabling descriptor terms, or removing
        the charge output head.

        Returns a new :class:`Model` with the requested structural changes applied.
        The source model is not modified. When reducing ``n_neuron``, neurons are
        selected by importance score averaged over species:
        ``importance[n] = mean_s(||w0_s[n,:]||_2 * |w1_s[n]|)``.
        The two networks of a polarizability model are pruned independently, each by the
        importance of its own neurons.

        Surviving parameters (``mu`` and ``sigma``) are left exactly as they
        were. Use :meth:`set_restart_sigma` explicitly afterwards if you want
        to re-open the SNES search width for the survivors before continuing
        training.

        Parameters
        ----------
        n_neuron
            Target neuron count; must be <= current. ``None`` leaves unchanged.
        l_max_4b
            Target 4-body flag, 0 or 2; must be <= current. Setting to ``0`` removes the
            4-body angular descriptor block. ``None`` leaves unchanged.
        l_max_5b
            Target 5-body flag. ``0`` removes the 5-body angular descriptor block, and a
            positive value on a model with the term keeps it, stored as 1. ``None`` leaves
            unchanged.
        has_q_112
            ``False`` disables and removes the q_112 descriptor block. ``None``
            leaves unchanged. ``True`` is not valid; use :meth:`augment` instead.
        has_q_123
            Same as ``has_q_112`` but for the q_123 term.
        has_q_233
            Same as ``has_q_112`` but for the q_233 term.
        has_q_134
            Same as ``has_q_112`` but for the q_134 term.
        charge_head
            If ``True``, remove the charge output head from a
            ``potential_with_charges`` model, converting it back to ``potential``.
            Removes ``w1_charge`` per species and ``sqrt_epsilon_infinity`` from
            the restart.

        Returns
        -------
        Model
            New model with reduced structure, weights, and restart statistics.

        Raises
        ------
        ValueError
            If the model has two hidden layers, if
            ``restart_parameters`` is not loaded, if any target value would
            expand the model (use :meth:`augment` instead), if ``l_max_4b`` is
            neither 0 nor 2, if a ``has_q_*``
            flag is set to ``True``, or if ``charge_head=True`` on a model
            without charges.
        NotImplementedError
            If ``charge_head=True`` on a model with a van der Waals term.
        """
        # --- Resolve target values ---
        new_n_neuron = n_neuron if n_neuron is not None else self.n_neuron

        # --- Validate ---
        if self.version != 4:
            raise ValueError(
                f'prune() only supports NEP4 models; got version {self.version}.'
            )
        self._require_supported_architecture('prune')
        _check_l_max_4b(l_max_4b)
        _check_l_max_5b(l_max_5b)
        if new_n_neuron > self.n_neuron:
            raise ValueError(
                f'n_neuron ({new_n_neuron}) must be <= current n_neuron ({self.n_neuron}); '
                'use augment() to increase.'
            )
        requested = (l_max_4b, l_max_5b, has_q_112, has_q_123, has_q_233, has_q_134)
        for name, value in zip(_HIGHER_BODY_TERMS, requested):
            # A has_q_* flag of True is invalid even for an enabled term.
            if value and (name.startswith('has_q_') or not getattr(self, name)):
                raise ValueError(
                    f'Cannot enable {name} via prune(); '
                    'use augment() to enable descriptor terms.'
                )
        if charge_head and self.model_type != 'potential_with_charges':
            raise ValueError(
                f'charge_head=True requires model_type="potential_with_charges"; '
                f'got "{self.model_type}".'
            )
        if charge_head and self.vdw:
            raise NotImplementedError(
                'charge_head=True is not implemented for a model with a van der Waals term.'
            )
        if self.restart_parameters is None:
            raise ValueError(
                'restart_parameters must be loaded before calling prune(). '
                'Pass restart_file= to read_model() or call model.read_restart() first.'
            )

        new = copy.deepcopy(self)
        keys = self.types

        # Step 1: Neuron pruning, keeping the most important neurons of each network
        if new_n_neuron < self.n_neuron:
            keep_idx = {}
            networks = {_split_network_suffix(name)[1] for name in self.ann_parameters[keys[0]]}
            for suffix in networks:
                importances = []
                for s in keys:
                    heads = self.ann_parameters[s]
                    output_norm = np.abs(heads[f'w1{suffix}'].ravel())
                    for head in ('w1_charge', 'w1_vdw'):
                        if f'{head}{suffix}' in heads:
                            output_norm = output_norm + np.abs(heads[f'{head}{suffix}'])
                    importances.append(np.linalg.norm(heads[f'w0{suffix}'], axis=1) * output_norm)
                keep_idx[suffix] = np.sort(
                    np.argsort(np.mean(importances, axis=0))[-new_n_neuron:])

            for s in keys:
                for params in (new.ann_parameters[s], new.restart_parameters['ann_mu'][s],
                               new.restart_parameters['ann_sigma'][s]):
                    for name, value in params.items():
                        head, suffix = _split_network_suffix(name)
                        params[name] = np.take(value, keep_idx[suffix], axis=_NEURON_AXIS[head])

        # Step 2: Descriptor column pruning (disabling higher-body terms)
        new_terms = _resolve_higher_body_terms(self, requested)
        keep_cols, _ = _kept_descriptor_columns(self, new_terms)

        old_n_input = _number_of_network_inputs(
            self.n_descriptor_radial + self.n_descriptor_angular, self.model_type)
        if len(keep_cols) < old_n_input:
            keep_cols = np.array(keep_cols, dtype=int)
            for s in keys:
                for params in (new.ann_parameters[s], new.restart_parameters['ann_mu'][s],
                               new.restart_parameters['ann_sigma'][s]):
                    for name, value in params.items():
                        if _split_network_suffix(name)[0] == 'w0':
                            params[name] = value[:, keep_cols]
            new.q_scaler = [new.q_scaler[i] for i in keep_cols]

        # Step 3: Charge head removal
        if charge_head:
            new.model_type = 'potential'
            new.charge_mode = 0
            new.sqrt_epsilon_infinity = None
            for s in keys:
                w1 = new.ann_parameters[s]['w1']        # 1D (n_neuron,)
                new.ann_parameters[s]['w1'] = w1.reshape(1, -1)
                del new.ann_parameters[s]['w1_charge']
                for pk in ['ann_mu', 'ann_sigma']:
                    rp = new.restart_parameters[pk][s]
                    rp['w1'] = rp['w1'].reshape(1, -1)
                    del rp['w1_charge']
            del new.restart_parameters['ann_mu']['sqrt_epsilon_infinity']
            del new.restart_parameters['ann_sigma']['sqrt_epsilon_infinity']

        # Step 4: Update header fields
        new.n_neuron = new_n_neuron
        for name, value in zip(_HIGHER_BODY_TERMS, new_terms):
            setattr(new, name, value)

        new_l_max_enh = self.l_max_3b + sum(value > 0 for value in new_terms)
        new.n_descriptor_angular = (self.n_max_angular + 1) * new_l_max_enh

        # Step 5: Recalculate parameter counts
        _recalculate_parameter_counts(new)

        return new


def read_model(filename: str, restart_file: str = None) -> Model:
    """Parses a file in ``nep.txt`` format and returns the
    content in the form of a :class:`Model <calorine.nep.model.Model>`
    object.

    The file can be in format 1 of GPUMD, whose first line is ``nep <number of species>
    <species>``, or in the legacy format, whose first line starts with a token such as
    ``nep4_zbl``.
    A model in the legacy format has energy references of zero.

    Parameters
    ----------
    filename
        Input file name.
    restart_file
        If provided, also read restart parameters from this file in
        `nep.restart` format and attach them to the returned model.
        Defaults to None.

    Raises
    ------
    ValueError
        If the file is malformed, if it holds a model with charges or a van der Waals term and
        two hidden layers, which ``nep`` does not train, or if it holds a temperature model with
        two hidden layers, which ``nep`` evaluates with one.
    """
    data, parameters = _get_nep_contents(filename)

    # sanity checks
    for fld in ['version', 'types', 'model_type', 'cutoff', 'basis_size', 'n_max', 'l_max', 'ANN']:
        if fld not in data:
            raise ValueError(f'Invalid model file; {fld} line is missing')
    # Model has no field for the token, which the other fields describe
    del data['model_token']
    # the sizes of the blocks of format 1, and None for the legacy format
    block_sizes = data.pop('block_sizes', None)
    if block_sizes is None and data['model_type'] not in ('dipole', 'polarizability'):
        # the legacy format has no energy references, which is the same as references of zero
        data['energy_reference'] = {symbol: 0.0 for symbol in data['types']}

    # split up zbl tuple (optional typewise cutoff factor as a third entry)
    if 'zbl' in data:
        if len(data['zbl']) == 3:
            data['zbl_typewise_cutoff_factor'] = data['zbl'][2]
            data['zbl'] = data['zbl'][:2]
        elif len(data['zbl']) != 2:
            raise ValueError(
                f'Invalid model file; zbl line must have 2 or 3 entries, got {len(data["zbl"])}'
            )

    # split up cutoff tuple
    N_types = len(data['types'])
    # Either global cutoffs + max neighbirs, or typewise cutoffs + max_neighbors
    if len(data['cutoff']) not in [4, 2*N_types+2]:
        raise ValueError(
            'Invalid model file; cutoff line must have 4 entries (global cutoffs) or '
            f'{2*N_types+2} entries (typewise cutoffs for {N_types} types), '
            f'got {len(data["cutoff"])}'
        )
    if not all(np.isfinite(data['cutoff'])):
        raise ValueError('Invalid model file; cutoff values must be finite')
    data['max_neighbors_radial'] = int(data['cutoff'][-2])
    data['max_neighbors_angular'] = int(data['cutoff'][-1])
    # The four values of a model with one species are global cutoffs, as NEP_Model_File of GPUMD
    # reads them.
    if len(data['cutoff']) == 2*N_types+2 and N_types > 1:
        # Typewise cutoffs: radial are even, angular are odd
        data['radial_cutoff'] = [data['cutoff'][i*2] for i in range(N_types)]
        data['angular_cutoff'] = [data['cutoff'][i*2+1] for i in range(N_types)]
    else:
        data['radial_cutoff'] = data['cutoff'][0]
        data['angular_cutoff'] = data['cutoff'][1]
    del data['cutoff']

    # split up basis_size tuple
    if len(data['basis_size']) != 2:
        raise ValueError(
            f'Invalid model file; basis_size line must have 2 entries, '
            f'got {len(data["basis_size"])}'
        )
    data['n_basis_radial'] = data['basis_size'][0]
    data['n_basis_angular'] = data['basis_size'][1]
    del data['basis_size']

    # split up n_max tuple
    if len(data['n_max']) != 2:
        raise ValueError(
            f'Invalid model file; n_max line must have 2 entries, got {len(data["n_max"])}'
        )
    data['n_max_radial'] = data['n_max'][0]
    data['n_max_angular'] = data['n_max'][1]
    del data['n_max']

    # split up nl_max tuple
    len_l = len(data['l_max'])
    if len_l not in [1, 2, 3, 4, 5, 6, 7]:
        raise ValueError(
            f'Invalid model file; l_max line must have between 1 and 7 entries, got {len_l}'
        )
    data['l_max_3b'] = data['l_max'][0]
    # the four-body field is a flag that GPUMD has written as 1 as well as 2
    data['l_max_4b'] = 2 if len_l > 1 and data['l_max'][1] else 0
    data['l_max_5b'] = data['l_max'][2] if len_l > 2 else 0
    data['has_q_112'] = data['l_max'][3] if len_l > 3 else 0
    data['has_q_123'] = data['l_max'][4] if len_l > 4 else 0
    data['has_q_233'] = data['l_max'][5] if len_l > 5 else 0
    data['has_q_134'] = data['l_max'][6] if len_l > 6 else 0
    del data['l_max']

    # compute dimensions of descriptor components
    data['n_descriptor_radial'] = data['n_max_radial'] + 1
    l_max_enh = (data['l_max_3b']
                 + (data['l_max_4b'] > 0)
                 + (data['l_max_5b'] > 0)
                 + (data['has_q_112'] > 0)
                 + (data['has_q_123'] > 0)
                 + (data['has_q_233'] > 0)
                 + (data['has_q_134'] > 0))
    data['n_descriptor_angular'] = (data['n_max_angular'] + 1) * l_max_enh
    n_input = _number_of_network_inputs(
        data['n_descriptor_radial'] + data['n_descriptor_angular'], data['model_type'])

    is_charged_model = data['model_type'] == 'potential_with_charges'
    # compute number of parameters
    data['n_neuron'] = data['ANN'][0]
    data['n_neuron_second_layer'] = data['ANN'][1] if len(data['ANN']) > 1 else 0
    del data['ANN']
    if (is_charged_model or data['vdw']) and data['n_neuron_second_layer'] > 0:
        raise ValueError('Invalid model file; nep supports two hidden layers only for models '
                         'without charges or a van der Waals term')
    if data['model_type'] == 'temperature' and data['n_neuron_second_layer'] > 0:
        raise ValueError('Invalid model file; calorine does not support a temperature model with '
                         'two hidden layers. nep evaluates a temperature model with one hidden '
                         'layer whatever the ANN line holds (apply_ann_temperature and '
                         'ann_temperature_jit in src/main_nep/nep/ of GPUMD).')
    n_types = len(data['types'])
    # one network per atomic species
    n_ann_parameters = (
        _number_of_network_parameters(
            n_input, data['n_neuron'], data['n_neuron_second_layer'], is_charged_model,
            data['vdw']) * n_types
        + _number_of_output_biases(is_charged_model)
    )

    n_descriptor_weights = n_types**2 * (
        (data['n_max_radial'] + 1) * (data['n_basis_radial'] + 1)
        + (data['n_max_angular'] + 1) * (data['n_basis_angular'] + 1)
    )
    n_network_passes = _number_of_network_passes(data['model_type'])
    data['n_parameters'] = (
        n_ann_parameters * n_network_passes + n_descriptor_weights + n_input
    )
    # a flexible ZBL potential appends its table after q_scaler, which is not a trained parameter
    is_flexible_zbl = _is_flexible_zbl(data.get('zbl'))
    n_zbl_parameters = 0
    if is_flexible_zbl:
        n_zbl_parameters = _N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR * n_types * (n_types + 1) // 2
    n_values = len(parameters) - n_zbl_parameters
    if block_sizes is not None:
        for name, expected in [('parameters', data['n_parameters'] - n_input),
                               ('q_scaler', n_input), ('zbl_parameters', n_zbl_parameters)]:
            if block_sizes[name] != expected:
                raise ValueError(f'Invalid model file; expected {expected} values in block '
                                 f'{name}, found {block_sizes[name]}')
    if (data['model_type'] != 'polarizability'
            and data['n_parameters'] + n_ann_parameters == n_values):
        raise ValueError(
            'Model is not labeled as a polarizability model, but the number of '
            'parameters matches a polarizability model.\n'
            'If this is a polarizability model trained with GPUMD <=v3.8, please '
            'modify the header in the nep.txt file to enable parsing '
            f'`nep{data["version"]}_polarizability`.\n'
        )
    if n_values < data['n_parameters']:
        raise ValueError(
            'Invalid model file; expected '
            f'{data["n_parameters"] + n_zbl_parameters} parameter values, found {len(parameters)} '
            '-- file may be truncated'
        )
    elif n_values > data['n_parameters']:
        raise ValueError(
            'Invalid model file; expected '
            f'{data["n_parameters"] + n_zbl_parameters} parameter values, found {len(parameters)} '
            '-- file may contain extra or corrupted data'
        )
    data['n_ann_parameters'] = n_ann_parameters

    # split up parameters into the ANN weights, descriptor weights, and scaling parameters
    n1 = n_ann_parameters * n_network_passes
    n2 = n1 + n_descriptor_weights
    data['ann_parameters'] = parameters[:n1]
    descriptor_weights = np.array(parameters[n1:n2])
    data['q_scaler'] = parameters[n2:n_values]
    if is_flexible_zbl:
        table = np.reshape(parameters[n_values:], (-1, _N_FLEXIBLE_ZBL_PARAMETERS_PER_PAIR))
        data['zbl_parameters'] = dict(zip(_flexible_zbl_pairs(data['types']), table))

    # add ann parameters to data dict
    ann_groups = data['types']
    sorted_ann_parameters = _sort_ann_parameters(data['ann_parameters'],
                                                 ann_groups,
                                                 data['n_neuron'],
                                                 n_input,
                                                 data['model_type'],
                                                 is_charged_model,
                                                 data['n_neuron_second_layer'],
                                                 data['vdw'])

    data['ann_parameters'] = sorted_ann_parameters
    if 'sqrt_epsilon_infinity' in sorted_ann_parameters.keys():
        data['sqrt_epsilon_infinity'] = sorted_ann_parameters['sqrt_epsilon_infinity']
        sorted_ann_parameters.pop('sqrt_epsilon_infinity')
        data['ann_parameters'] = sorted_ann_parameters

    # add descriptors to data dict
    data['n_descriptor_parameters'] = len(descriptor_weights)
    radial, angular = _sort_descriptor_parameters(descriptor_weights,
                                                  data['types'],
                                                  data['n_max_radial'],
                                                  data['n_basis_radial'],
                                                  data['n_max_angular'],
                                                  data['n_basis_angular'],
                                                  pair_major=block_sizes is not None)
    data['radial_descriptor_weights'] = radial
    data['angular_descriptor_weights'] = angular

    model = Model(**data)
    if restart_file is not None:
        model.read_restart(restart_file)
    return model
