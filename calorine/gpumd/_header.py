"""Parsing of the comment header GPUMD writes on its output files.

GPUMD opens these files in append mode and writes one header per ``run``, so
a single file can hold several blocks, each with its own ``dt_output`` and
``num_atoms``. The readers in :mod:`calorine.gpumd.io` either lay the blocks
end to end or refuse to combine them, and the helpers here all take the blocks
that :func:`_read_gpumd_header_blocks` returns.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from pandas import DataFrame, concat


_DT_OUTPUT_UNIT_TO_FS = {'fs': 1.0, 'ps': 1e3}

# The line names a GPUMD output header uses. A leading `#` block that
# carries none of them is a comment of some other origin, and the file is
# read through the historical column-count parsing.
_GPUMD_HEADER_KEYS = frozenset((
    'format_version', 'num_atoms', 'cell', 'dt_output', 'columns',
    'columns_correlation', 'columns_shc',
    'num_correlation_rows', 'num_frequency_rows', 'num_output_groups',
))


@dataclass
class _HeaderBlock:
    """One header block and the data rows that follow it."""

    lines: dict
    n_rows: int = 0
    tags: list[str] | None = None
    num_atoms: int | None = None
    dt_output_fs: float | None = None


@dataclass
class _GpumdHeader:
    """The header of a GPUMD output file, with ``n_rows`` the number of data
    rows that follow it. ``tags`` holds the column names of the blocks
    followed by rows when they agree and otherwise each name once in the
    order of first appearance. A file written without a header has ``tags``
    of ``None`` and no blocks, and its rows are still counted."""

    tags: list[str] | None = None
    blocks: list[_HeaderBlock] = field(default_factory=list)
    n_rows: int = 0


def _header_block(lines: dict, n_rows: int, filename: str) -> _HeaderBlock:
    """Builds a block from its raw tokens, reading ``num_atoms`` as an ``int``
    and ``dt_output`` in femtoseconds, its unit in the file being ``fs`` for
    some outputs and ``ps`` for others.
    """
    block = _HeaderBlock(lines=lines, n_rows=n_rows)
    if 'num_atoms' in lines:
        block.num_atoms = int(lines['num_atoms'][0])
    if 'dt_output' in lines:
        tokens = lines['dt_output']
        if len(tokens) != 2:
            raise ValueError(
                f'Malformed `dt_output` line in the header of `{filename}`:'
                f' expected a value and a unit, got {" ".join(tokens) or "nothing"}.'
            )
        value, unit = tokens
        if unit not in _DT_OUTPUT_UNIT_TO_FS:
            raise ValueError(
                f'Unrecognized `dt_output` unit `{unit}` in the header of'
                f' `{filename}`. Known units are:'
                f' {", ".join(sorted(_DT_OUTPUT_UNIT_TO_FS))}.'
            )
        block.dt_output_fs = float(value) * _DT_OUTPUT_UNIT_TO_FS[unit]
    return block


def _read_gpumd_header_blocks(filename: str) -> tuple[list[_HeaderBlock], int]:
    """Returns one block per header of ``filename``, in order, together with
    the number of data rows the file holds. The block list is empty for a
    file with no GPUMD header, while the row count is reported either way.
    """
    blocks = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('#'):
                tokens = line[1:].split()
                if not tokens:
                    continue
                # A repeated line name is the only marker of the next header
                # when the block before it carries no data rows, which is what
                # a `run` that produced no output leaves behind.
                if not blocks or blocks[-1][1] > 0 or tokens[0] in blocks[-1][0]:
                    blocks.append([{}, 0])
                blocks[-1][0][tokens[0]] = tokens[1:]
            else:
                if not blocks:
                    blocks.append([{}, 0])
                blocks[-1][1] += 1
    n_rows = sum(rows for _, rows in blocks)
    if not blocks or not _GPUMD_HEADER_KEYS.intersection(blocks[0][0]):
        return [], n_rows
    return ([_header_block(lines, rows, filename) for lines, rows in blocks], n_rows)


def _require_single_block(blocks: list[_HeaderBlock], filename: str, keyword: str):
    """Raises when ``filename`` holds more than one header block, the
    output of ``keyword`` being one correlation function per ``run``.
    """
    if len(blocks) > 1:
        raise ValueError(
            f'`{filename}` holds {len(blocks)} header blocks, one per `run`'
            f' keyword. The output of `{keyword}` is a separate correlation'
            ' function per run, and the blocks cannot be combined into one'
            ' data frame. Write one file per run and read them one at a time.'
        )


def _require_header_key(lines: dict, key: str, filename: str):
    """Returns ``lines[key]``, raising when the header of ``filename`` does
    not carry that line.
    """
    if key not in lines:
        raise ValueError(
            f'Header in `{filename}` is missing the required `{key}` line.'
        )
    return lines[key]


def _translate_header_columns(tokens: list[str], tag_map: dict,
                              group_suffixes: bool = False) -> list[str]:
    """Translates each column token via ``tag_map``, carrying an absent token
    through unchanged. With ``group_suffixes``, for output that GPUMD writes
    per group, a trailing ``_<group index>`` is split off before the lookup
    and reattached after it.
    """
    tags = []
    for token in tokens:
        if token in tag_map:
            tags.append(tag_map[token])
            continue
        base, separator, index = token.rpartition('_')
        if group_suffixes and separator and index.isdigit() and base in tag_map:
            tags.append(f'{tag_map[base]}_{index}')
            continue
        tags.append(token)
    return tags


def _read_gpumd_header(filename: str, tag_map: dict, required: Iterable[str] = (),
                       group_suffixes: bool = False) -> _GpumdHeader:
    """Returns the header blocks of ``filename`` with the column names of
    each translated. ``required`` names the lines every block has to carry
    besides ``columns``, and ``group_suffixes`` is passed on to
    :func:`_translate_header_columns`.
    """
    blocks, n_rows = _read_gpumd_header_blocks(filename)
    if not blocks:
        return _GpumdHeader(n_rows=n_rows)
    for block in blocks:
        for key in (*required, 'columns'):
            _require_header_key(block.lines, key, filename)
        block.tags = _translate_header_columns(block.lines['columns'], tag_map, group_suffixes)
    # a run stopped before its first output leaves a block without rows behind
    block_tags = [block.tags for block in blocks if block.n_rows] or [blocks[0].tags]
    if all(tags == block_tags[0] for tags in block_tags):
        tags = block_tags[0]
    else:
        tags = list(dict.fromkeys(tag for tags in block_tags for tag in tags))
    return _GpumdHeader(tags=tags, blocks=blocks, n_rows=n_rows)


def _read_gpumd_table(filename: str, header: _GpumdHeader,
                      legacy_tags=None) -> DataFrame:
    """Reads the data rows of a GPUMD output file into a data frame whose
    columns come from the header, or from ``legacy_tags(ncols)`` for
    header-less output. The rows of a block take the columns of that block,
    and a column the block does not name is NaN there.
    """
    different_columns = any(block.tags != header.tags for block in header.blocks
                            if block.n_rows)
    if header.n_rows == 0:
        # `np.loadtxt` warns on a file that holds no data rows, which is what
        # a `run` interrupted before its first dump leaves behind.
        return DataFrame(columns=header.tags or [], dtype=float)
    if different_columns:
        return _read_gpumd_table_by_block(filename, header)
    data = np.loadtxt(filename, ndmin=2)
    if header.blocks and header.n_rows != data.shape[0]:
        raise ValueError(
            f'The headers of `{filename}` are followed by {header.n_rows} data'
            f' rows, of which {data.shape[0]} could be parsed.'
        )
    ncols = data.shape[1]
    if header.tags is not None:
        tags = header.tags
        if ncols != len(tags):
            raise ValueError(
                f'Input file contains {ncols} data columns, but its'
                f' header declares {len(tags)} columns ({filename}).'
            )
    else:
        tags = legacy_tags(ncols)
    return DataFrame(data=data, columns=tags)


def _read_gpumd_table_by_block(filename: str, header: _GpumdHeader) -> DataFrame:
    """Reads the rows of each block under the columns of that block."""
    with open(filename, 'r') as f:
        rows = [line for line in f if line.strip() and not line.lstrip().startswith('#')]
    frames = []
    start = 0
    for block in header.blocks:
        if not block.n_rows:
            continue
        duplicates = sorted({tag for tag in block.tags if block.tags.count(tag) > 1})
        if duplicates:
            raise ValueError(
                f'A block of `{filename}` names the columns {", ".join(duplicates)} more than'
                ' once, and its rows cannot be combined with those of the other blocks.'
            )
        data = np.loadtxt(rows[start:start + block.n_rows], ndmin=2)
        start += block.n_rows
        if data.shape[1] != len(block.tags):
            raise ValueError(
                f'A block of {filename} contains {data.shape[1]} data columns, but'
                f' its header declares {len(block.tags)} columns.'
            )
        frames.append(DataFrame(data=data, columns=block.tags))
    return concat(frames, ignore_index=True).reindex(columns=header.tags)


def _resolve_normalization(normalize: bool, value, blocks: list[_HeaderBlock],
                           n_rows: int, filename: str, name: str):
    """Returns the divisor of each row, or ``None`` for none. An explicit
    ``value`` turns normalization on, an unstated ``normalize`` is ``None``
    and lets ``value`` speak for itself, and ``False`` contradicts it.
    """
    if value is not None:
        if normalize is False:
            raise ValueError(
                f'`normalize=False` and `{name}={value}` ask for opposite'
                f' things. Pass `{name}` on its own to divide by it, and'
                ' neither of them to leave the data as written.'
            )
        if value <= 0:
            raise ValueError(f'{name} must be positive, got {value}.')
        return np.full(n_rows, value, dtype=float)
    if not normalize:
        return None
    if not blocks:
        raise ValueError(
            f'`{filename}` has no header to take the atom count from.'
            f' Pass `{name}` to normalize it.'
        )
    return np.concatenate(
        [np.full(block.n_rows, block.num_atoms, dtype=float) for block in blocks])


def _block_spans(blocks: list[_HeaderBlock]):
    """Yields each block with the row it starts at and the time in
    femtoseconds elapsed before it.
    """
    start = 0
    elapsed = 0.0
    for block in blocks:
        yield block, start, elapsed
        start += block.n_rows
        elapsed += block.n_rows * block.dt_output_fs


def _insert_time_column(df: DataFrame, blocks: list[_HeaderBlock]) -> DataFrame:
    """Inserts a ``time`` (ps) column, in place, synthesized from the
    ``dt_output`` of each block, the first row of a block sitting one
    ``dt_output`` after the last row of the block before it.
    """
    if not blocks:
        return df
    times = [elapsed + (np.arange(block.n_rows) + 1) * block.dt_output_fs
             for block, _, elapsed in _block_spans(blocks)]
    df.insert(0, 'time', np.concatenate(times) * 1e-3)  # fs -> ps
    return df


def _offset_time_column(df: DataFrame, blocks: list[_HeaderBlock]) -> DataFrame:
    """Lays the ``time`` column GPUMD restarts at every ``run`` end to end,
    in place.
    """
    if len(blocks) < 2:
        return df
    offsets = np.zeros(len(df))
    for block, start, elapsed in _block_spans(blocks):
        offsets[start:start + block.n_rows] = elapsed
    df['time'] = df['time'].to_numpy() + offsets * 1e-3  # fs -> ps
    return df
