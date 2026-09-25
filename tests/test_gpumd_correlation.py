"""Tests of the GPUMD readers whose output is one correlation function per
``run``, and of the header parser they share with the other readers."""

import warnings

import numpy as np
import pytest

from calorine.gpumd import read_msd, read_sdc, read_shc, read_viscosity


# --- shared header parser ---
def test_read_msd_header_with_blank_line(tmpdir):
    """A blank line inside the header block is skipped rather than treated
    as ending the header."""
    p = tmpdir.join('msd.out')
    header = (
        '# num_atoms 4\n'
        '\n'
        '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)

    msd = read_msd(str(p))
    assert list(msd.columns) == [
        'time', 'msd_x', 'msd_y', 'msd_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]
    assert len(msd) == 1


def test_read_msd_header_with_bare_hash_line(tmpdir):
    """A bare `#` line with no tokens is skipped rather than crashing."""
    p = tmpdir.join('msd.out')
    header = (
        '# num_atoms 4\n'
        '#\n'
        '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)

    msd = read_msd(str(p))
    assert list(msd.columns) == [
        'time', 'msd_x', 'msd_y', 'msd_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]
    assert len(msd) == 1


def test_read_msd_header_unrecognized_dt_output_unit(tmpdir):
    """An unrecognized `dt_output` unit fails loudly."""
    p = tmpdir.join('msd.out')
    header = (
        '# dt_output 1.0 ns\n'
        '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    with pytest.raises(ValueError) as e:
        read_msd(str(p))
    assert 'Unrecognized `dt_output` unit' in str(e)


# --- read_msd ---
@pytest.mark.parametrize('file, ngroups', [
    ('tests/example_files/msd.out', 1),
    ('tests/example_files/msd_15groups.out', 15)
])
def test_read_msd(file, ngroups):
    """Reads a msd.out file"""
    msd = read_msd(file)
    print(msd.columns)
    if ngroups > 1:
        columns = ['time']
        for group in range(ngroups):
            columns.extend([
                f'msd_x_{group}',
                f'msd_y_{group}',
                f'msd_z_{group}',
                f'sdc_x_{group}',
                f'sdc_y_{group}',
                f'sdc_z_{group}',
            ])
    else:
        columns = [
            'time',
            'msd_x',
            'msd_y',
            'msd_z',
            'sdc_x',
            'sdc_y',
            'sdc_z',
        ]
    columns_check = msd.columns == columns
    assert columns_check.all()
    assert isinstance(msd.index[0], int)
    assert isinstance(msd[columns[1]][0], np.float64)
    assert msd.index[0] == 0


def test_read_msd_single_row(tmpdir):
    """Reads a single row msd.out file"""
    p = tmpdir.join('msd.out')
    p.write('0 1 2 3 4 5 6\n')
    msd = read_msd(str(p))
    columns_check = msd.columns == [
        'time',
        'msd_x',
        'msd_y',
        'msd_z',
        'sdc_x',
        'sdc_y',
        'sdc_z',
    ]
    assert columns_check.all()
    assert isinstance(msd.index[0], int)
    assert isinstance(msd['msd_x'][0], np.float64)
    assert msd.index[0] == 0


def test_read_msd_nan():
    """Reads a msd.out file filed with nans. Should this raise a warning?"""
    msd = read_msd('tests/example_files/msd_nan.out')
    columns_check = msd.columns == [
        'time',
        'msd_x',
        'msd_y',
        'msd_z',
        'sdc_x',
        'sdc_y',
        'sdc_z',
    ]
    assert columns_check.all()
    assert isinstance(msd.index[0], int)
    assert isinstance(msd['msd_x'][0], np.float64)
    assert msd.index[0] == 0


def test_read_msd_malformed_file(tmpdir):
    """Tries to read a malformed msd.out file"""
    p = tmpdir.join('msd_invalid.out')
    p.write('0 0 0 0 0 0 0 0 0 0 \n')
    with pytest.raises(ValueError) as e:
        read_msd(str(p))
    assert 'Input file contains 10 data columns. Expected 7 columns (1+6*ngroups).' in str(e)


def test_read_msd_with_header(tmpdir):
    """Header-driven parsing: column names come from the header's
    `# columns` line."""
    p = tmpdir.join('msd.out')
    header = (
        '# compute_msd 10 1000\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# num_groups 1\n'
        '# num_atoms_per_group 4\n'
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        '# dt_output 1.0000000000e-02 ps\n'
        '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
        f.write(row)

    msd = read_msd(str(p))
    assert list(msd.columns) == [
        'time', 'msd_x', 'msd_y', 'msd_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]
    assert len(msd) == 2


def test_read_msd_with_header_multiple_groups(tmpdir):
    """Suffixed columns in the header map to the existing `_<group>` naming
    convention."""
    p = tmpdir.join('msd.out')
    header = (
        '# num_groups 2\n'
        '# columns time_ps'
        ' msdx_0 msdy_0 msdz_0 sdcx_0 sdcy_0 sdcz_0'
        ' msdx_1 msdy_1 msdz_1 sdcx_1 sdcy_1 sdcz_1\n'
    )
    row = ' '.join(str(v) for v in range(13)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)

    msd = read_msd(str(p))
    expected = ['time']
    for group in range(2):
        expected.extend([
            f'msd_x_{group}', f'msd_y_{group}', f'msd_z_{group}',
            f'sdc_x_{group}', f'sdc_y_{group}', f'sdc_z_{group}',
        ])
    assert list(msd.columns) == expected


def test_read_msd_with_header_single_group_suffixed(tmpdir):
    """A header can suffix columns with `_0` even for a single group (e.g.
    `all_groups` mode with one group); the header's naming wins over the
    old count-based heuristic, which would otherwise drop the suffix."""
    p = tmpdir.join('msd.out')
    header = (
        '# num_groups 1\n'
        '# columns time_ps msdx_0 msdy_0 msdz_0 sdcx_0 sdcy_0 sdcz_0\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)

    msd = read_msd(str(p))
    assert list(msd.columns) == [
        'time', 'msd_x_0', 'msd_y_0', 'msd_z_0', 'sdc_x_0', 'sdc_y_0', 'sdc_z_0',
    ]


def test_read_msd_header_unrecognized_column(tmpdir):
    """An unrecognized column token is carried through under its own name."""
    p = tmpdir.join('msd.out')
    header = '# columns time_ps msdx msdy msdz sdcx sdcy bogus_column\n'
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    msd = read_msd(str(p))
    assert list(msd.columns) == [
        'time', 'msd_x', 'msd_y', 'msd_z', 'sdc_x', 'sdc_y', 'bogus_column',
    ]


def test_read_msd_header_missing_columns_line(tmpdir):
    p = tmpdir.join('msd.out')
    header = '# num_atoms 4\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(7)) + '\n')
    with pytest.raises(ValueError) as e:
        read_msd(str(p))
    assert 'columns' in str(e)


def test_read_msd_no_header_empty_file(tmpdir):
    """A legacy, header-less, empty msd.out returns an empty frame."""
    p = tmpdir.join('msd.out')
    p.write('')
    msd = read_msd(str(p))
    assert len(msd) == 0


def test_read_msd_with_header_row_count_mismatch(tmpdir):
    """Header declares N columns but a data row has a different count."""
    p = tmpdir.join('msd.out')
    header = '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n'
    row = ' '.join(str(v) for v in range(6)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    with pytest.raises(ValueError) as e:
        read_msd(str(p))
    assert 'header declares 7 columns' in str(e)


def test_read_msd_header_only_no_rows(tmpdir):
    """A msd.out containing only the header (dump created but not yet
    populated) should not crash and should return an empty, named frame."""
    p = tmpdir.join('msd.out')
    header = '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n'
    p.write(header)
    msd = read_msd(str(p))
    assert len(msd) == 0
    assert list(msd.columns) == [
        'time', 'msd_x', 'msd_y', 'msd_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]


# --- read_sdc ---
def test_read_sdc_no_header(tmpdir):
    """Reads a legacy, header-less sdc.out file."""
    p = tmpdir.join('sdc.out')
    with open(p, 'w') as f:
        for _ in range(10):
            f.write(' '.join(str(v) for v in range(7)) + '\n')
    sdc = read_sdc(str(p))
    assert list(sdc.columns) == [
        'time', 'vac_x', 'vac_y', 'vac_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]
    assert len(sdc) == 10


def test_read_sdc_single_row(tmpdir):
    """Reads a single row sdc.out file"""
    p = tmpdir.join('sdc.out')
    p.write('0 1 2 3 4 5 6\n')
    sdc = read_sdc(str(p))
    assert list(sdc.columns) == [
        'time', 'vac_x', 'vac_y', 'vac_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]
    assert isinstance(sdc.index[0], int)
    assert isinstance(sdc['vac_x'][0], np.float64)


def test_read_sdc_malformed_file(tmpdir):
    """Tries to read a malformed sdc.out file"""
    p = tmpdir.join('sdc_invalid.out')
    p.write('0 0 0 0 0 0 0 0 0 0 \n')
    with pytest.raises(ValueError) as e:
        read_sdc(str(p))
    assert 'Input file contains 10 data columns. Expected 7 columns.' in str(e)


def test_read_sdc_with_header(tmpdir):
    """Header-driven parsing: column names come from the header's
    `# columns` line."""
    p = tmpdir.join('sdc.out')
    header = (
        '# compute_sdc 10 1000\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        '# dt_output 1.0000000000e-02 ps\n'
        '# columns time_ps vacx vacy vacz sdcx sdcy sdcz\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
        f.write(row)

    sdc = read_sdc(str(p))
    assert list(sdc.columns) == [
        'time', 'vac_x', 'vac_y', 'vac_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]
    assert len(sdc) == 2


def test_read_sdc_header_unrecognized_column(tmpdir):
    """An unrecognized column token is carried through under its own name."""
    p = tmpdir.join('sdc.out')
    header = '# columns time_ps vacx vacy vacz sdcx sdcy bogus_column\n'
    row = ' '.join(str(v) for v in range(7)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    sdc = read_sdc(str(p))
    assert list(sdc.columns) == [
        'time', 'vac_x', 'vac_y', 'vac_z', 'sdc_x', 'sdc_y', 'bogus_column',
    ]


def test_read_sdc_header_missing_columns_line(tmpdir):
    p = tmpdir.join('sdc.out')
    header = '# num_atoms 4\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(7)) + '\n')
    with pytest.raises(ValueError) as e:
        read_sdc(str(p))
    assert 'columns' in str(e)


def test_read_sdc_no_header_empty_file(tmpdir):
    """A legacy, header-less, empty sdc.out returns an empty frame."""
    p = tmpdir.join('sdc.out')
    p.write('')
    sdc = read_sdc(str(p))
    assert len(sdc) == 0


def test_read_sdc_with_header_row_count_mismatch(tmpdir):
    """Header declares N columns but a data row has a different count."""
    p = tmpdir.join('sdc.out')
    header = '# columns time_ps vacx vacy vacz sdcx sdcy sdcz\n'
    row = ' '.join(str(v) for v in range(6)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    with pytest.raises(ValueError) as e:
        read_sdc(str(p))
    assert 'header declares 7 columns' in str(e)


def test_read_sdc_header_only_no_rows(tmpdir):
    """A sdc.out containing only the header (dump created but not yet
    populated) should not crash and should return an empty, named frame."""
    p = tmpdir.join('sdc.out')
    header = '# columns time_ps vacx vacy vacz sdcx sdcy sdcz\n'
    p.write(header)
    sdc = read_sdc(str(p))
    assert len(sdc) == 0
    assert list(sdc.columns) == [
        'time', 'vac_x', 'vac_y', 'vac_z', 'sdc_x', 'sdc_y', 'sdc_z',
    ]


# --- read_viscosity ---
_viscosity_columns = ['time'] + [
    f'sacf_{c}' for c in ['xx', 'yy', 'zz', 'xy', 'xz', 'yz', 'yx', 'zx', 'zy']
] + [
    f'visc_{c}' for c in ['xx', 'yy', 'zz', 'xy', 'xz', 'yz', 'yx', 'zx', 'zy']
]
_viscosity_header_columns_line = (
    '# columns time_ps'
    ' sacf_xx sacf_yy sacf_zz sacf_xy sacf_xz sacf_yz sacf_yx sacf_zx sacf_zy'
    ' visc_xx visc_yy visc_zz visc_xy visc_xz visc_yz visc_yx visc_zx visc_zy\n'
)


def test_read_viscosity_no_header(tmpdir):
    """Reads a legacy, header-less viscosity.out file."""
    p = tmpdir.join('viscosity.out')
    with open(p, 'w') as f:
        for _ in range(10):
            f.write(' '.join(str(v) for v in range(19)) + '\n')
    viscosity = read_viscosity(str(p))
    assert list(viscosity.columns) == _viscosity_columns
    assert len(viscosity) == 10


def test_read_viscosity_single_row(tmpdir):
    """Reads a single row viscosity.out file"""
    p = tmpdir.join('viscosity.out')
    p.write(' '.join(str(v) for v in range(19)) + '\n')
    viscosity = read_viscosity(str(p))
    assert list(viscosity.columns) == _viscosity_columns
    assert isinstance(viscosity.index[0], int)
    assert isinstance(viscosity['sacf_xx'][0], np.float64)


def test_read_viscosity_malformed_file(tmpdir):
    """Tries to read a malformed viscosity.out file"""
    p = tmpdir.join('viscosity_invalid.out')
    p.write(' '.join(str(v) for v in range(10)) + '\n')
    with pytest.raises(ValueError) as e:
        read_viscosity(str(p))
    assert 'Input file contains 10 data columns. Expected 19 columns.' in str(e)


def test_read_viscosity_with_header(tmpdir):
    """Header-driven parsing: column names come from the header's
    `# columns` line."""
    p = tmpdir.join('viscosity.out')
    header = (
        '# compute_viscosity 10 1000\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        '# dt_output 1.0000000000e-02 ps\n'
        + _viscosity_header_columns_line
    )
    row = ' '.join(str(v) for v in range(19)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
        f.write(row)

    viscosity = read_viscosity(str(p))
    assert list(viscosity.columns) == _viscosity_columns
    assert len(viscosity) == 2


def test_read_viscosity_header_unrecognized_column(tmpdir):
    """An unrecognized column token is carried through under its own name."""
    p = tmpdir.join('viscosity.out')
    header = '# columns time_ps sacf_xx sacf_yy bogus_column\n'
    row = ' '.join(str(v) for v in range(4)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    viscosity = read_viscosity(str(p))
    assert list(viscosity.columns) == ['time', 'sacf_xx', 'sacf_yy', 'bogus_column']


def test_read_viscosity_header_missing_columns_line(tmpdir):
    p = tmpdir.join('viscosity.out')
    header = '# num_atoms 4\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(19)) + '\n')
    with pytest.raises(ValueError) as e:
        read_viscosity(str(p))
    assert 'columns' in str(e)


def test_read_viscosity_no_header_empty_file(tmpdir):
    """A legacy, header-less, empty viscosity.out returns an empty frame."""
    p = tmpdir.join('viscosity.out')
    p.write('')
    viscosity = read_viscosity(str(p))
    assert len(viscosity) == 0


def test_read_viscosity_with_header_row_count_mismatch(tmpdir):
    """Header declares N columns but a data row has a different count."""
    p = tmpdir.join('viscosity.out')
    header = (
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        + _viscosity_header_columns_line
    )
    row = ' '.join(str(v) for v in range(18)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    with pytest.raises(ValueError) as e:
        read_viscosity(str(p))
    assert 'header declares 19 columns' in str(e)


def test_read_viscosity_header_only_no_rows(tmpdir):
    """A viscosity.out containing only the header (dump created but not yet
    populated) should not crash and should return an empty, named frame."""
    p = tmpdir.join('viscosity.out')
    p.write(_viscosity_header_columns_line)
    viscosity = read_viscosity(str(p))
    assert len(viscosity) == 0
    assert list(viscosity.columns) == _viscosity_columns


# --- read_shc ---
def _write_shc_file(p, num_correlation_rows, num_frequency_rows, num_groups=None,
                    correlation_columns='time_ps ki ko',
                    shc_columns='omega_THz shc_i shc_o'):
    header = (
        '# compute_shc 1 5 1 5 50\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        '# dt_output 1.0000000000e-02 ps\n'
        f'# num_correlation_rows {num_correlation_rows}\n'
        f'# num_frequency_rows {num_frequency_rows}\n'
    )
    if num_groups is not None:
        header += f'# num_output_groups {num_groups}\n'
    header += f'# columns_correlation {correlation_columns}\n'
    header += f'# columns_shc {shc_columns}\n'

    total_groups = num_groups if num_groups is not None else 1
    lines = []
    for g in range(total_groups):
        for i in range(num_correlation_rows):
            lines.append(f'{i} {10 * g + i} {20 * g + i}')
        for i in range(num_frequency_rows):
            lines.append(f'{i} {30 * g + i} {40 * g + i}')
    p.write(header + '\n'.join(lines) + '\n')


def test_read_shc_single_group(tmpdir):
    """A single-group shc.out is split into unsuffixed correlation/shc frames."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=3, num_frequency_rows=2)

    correlation, shc = read_shc(str(p))
    assert list(correlation.columns) == ['time', 'ki', 'ko']
    assert list(shc.columns) == ['omega', 'shc_i', 'shc_o']
    assert len(correlation) == 3
    assert len(shc) == 2
    # the split point: row 3 (index 2) is the last correlation row, row 4
    # (index 0 of the shc block) starts the spectral block, not a 4th
    # correlation row.
    assert correlation['ki'].iloc[-1] == 2
    assert shc['shc_i'].iloc[0] == 0


def test_read_shc_multiple_groups(tmpdir):
    """Multi-group output gets ki/ko/shc_i/shc_o columns suffixed with the
    group index GPUMD assigns, which runs from 1, and a single shared
    time/omega grid."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=3, num_frequency_rows=2, num_groups=2)

    correlation, shc = read_shc(str(p))
    assert list(correlation.columns) == ['time', 'ki_1', 'ko_1', 'ki_2', 'ko_2']
    assert list(shc.columns) == ['omega', 'shc_i_1', 'shc_o_1', 'shc_i_2', 'shc_o_2']
    assert len(correlation) == 3
    assert len(shc) == 2
    # the first block in the file is GPUMD group 1
    assert correlation['ki_1'].iloc[0] == 0
    assert correlation['ki_2'].iloc[0] == 10
    assert shc['shc_i_1'].iloc[0] == 0
    assert shc['shc_i_2'].iloc[0] == 30


def test_read_shc_single_total_row(tmpdir):
    """A file with exactly one data row total loads as a 1-D array
    internally and must still be reshaped into a 2-D row."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=1, num_frequency_rows=0)

    correlation, shc = read_shc(str(p))
    assert list(correlation.columns) == ['time', 'ki', 'ko']
    assert list(shc.columns) == ['omega', 'shc_i', 'shc_o']
    assert len(correlation) == 1
    assert len(shc) == 0


def test_read_shc_no_header(tmpdir):
    """A header-less shc.out cannot be parsed unambiguously."""
    p = tmpdir.join('shc.out')
    p.write('0 1 2\n1 3 4\n')
    with pytest.raises(ValueError) as e:
        read_shc(str(p))
    assert 'no header' in str(e)


def test_read_shc_header_missing_required_field(tmpdir):
    p = tmpdir.join('shc.out')
    p.write(
        '# num_correlation_rows 3\n'
        '# columns_correlation time_ps ki ko\n'
        '# columns_shc omega_THz shc_i shc_o\n'
        '0 1 2\n'
    )
    with pytest.raises(ValueError) as e:
        read_shc(str(p))
    assert 'num_frequency_rows' in str(e)


def test_read_shc_header_unrecognized_correlation_column(tmpdir):
    """An unrecognized column token is carried through under its own name."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=1, num_frequency_rows=1,
                    correlation_columns='time_ps ki bogus_column')
    correlation, _ = read_shc(str(p))
    assert list(correlation.columns) == ['time', 'ki', 'bogus_column']


def test_read_shc_header_unrecognized_shc_column(tmpdir):
    """An unrecognized column token is carried through under its own name."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=1, num_frequency_rows=1,
                    shc_columns='omega_THz shc_i bogus_column')
    _, shc = read_shc(str(p))
    assert list(shc.columns) == ['omega', 'shc_i', 'bogus_column']


def test_read_shc_row_count_mismatch(tmpdir):
    """Declares 2 groups but only provides data for 1."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=3, num_frequency_rows=2, num_groups=2)
    # Overwrite with only one group's worth of rows, header still says 2.
    content = p.read()
    lines = content.splitlines()
    header_lines = [line for line in lines if line.startswith('#')]
    data_lines = [line for line in lines if not line.startswith('#')][:5]
    p.write('\n'.join(header_lines) + '\n' + '\n'.join(data_lines) + '\n')
    with pytest.raises(ValueError) as e:
        read_shc(str(p))
    assert 'rows' in str(e)


def test_read_shc_header_only_no_rows(tmpdir):
    """A shc.out containing only the header (dump created but not yet
    populated) should not crash and should return empty, named frames."""
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=0, num_frequency_rows=0)

    correlation, shc = read_shc(str(p))
    assert list(correlation.columns) == ['time', 'ki', 'ko']
    assert list(shc.columns) == ['omega', 'shc_i', 'shc_o']
    assert len(correlation) == 0
    assert len(shc) == 0


def test_read_shc_wrong_column_count(tmpdir):
    p = tmpdir.join('shc.out')
    header = (
        '# num_correlation_rows 1\n'
        '# num_frequency_rows 1\n'
        '# columns_correlation time_ps ki ko\n'
        '# columns_shc omega_THz shc_i shc_o\n'
    )
    p.write(header + '0 1 2 3\n0 1 2 3\n')
    with pytest.raises(ValueError) as e:
        read_shc(str(p))
    assert 'Input file contains 4 data columns. Expected 3 columns.' in str(e)


# --- several run blocks ---
@pytest.mark.parametrize('name,keyword,first,second', [
    ('msd.out', 'compute_msd', 'time_ps msdx msdy msdz sdcx sdcy sdcz',
     'time_ps msdx msdy msdz sdcx sdcy sdcz'),
    ('sdc.out', 'compute_sdc', 'time_ps vacx vacy vacz sdcx sdcy sdcz',
     'time_ps vacx vacy vacz sdcx sdcy sdcz'),
    ('msd.out', 'compute_msd', 'time_ps msdx msdy msdz sdcx sdcy sdcz',
     'time_ps msdx_0 msdy_0 msdz_0 sdcx_0 sdcy_0 sdcz_0'
     ' msdx_1 msdy_1 msdz_1 sdcx_1 sdcy_1 sdcz_1'),
    ('sdc.out', 'compute_sdc', 'time_ps vacx vacy vacz sdcx sdcy sdcz',
     'time_ps vacx vacy vacz sdcx sdcy'),
])
def test_correlation_readers_reject_several_run_blocks(tmpdir, name, keyword, first, second):
    """One correlation function per `run` cannot be combined into one frame,
    and blocks that also differ in their columns are rejected for the same
    reason."""
    p = tmpdir.join(name)
    with open(p, 'w') as f:
        for columns in (first, second):
            f.write(f'# format_version 1\n# dt_output 1.0e+00 ps\n# columns {columns}\n'
                    + ' '.join(str(v) for v in range(len(columns.split()))) + '\n')
    reader = dict(msd=read_msd, sdc=read_sdc)[name.split('.')[0]]
    with pytest.raises(ValueError) as e:
        reader(str(p))
    assert '2 header blocks' in str(e.value)
    assert keyword in str(e.value)


def test_a_run_that_wrote_no_rows_still_counts_as_a_block(tmpdir):
    """A `run` that produced no output leaves a header with no data rows
    behind, and the header that follows it is a block of its own."""
    p = tmpdir.join('sdc.out')
    header = ('# format_version 1\n# dt_output 1.0e+00 ps\n'
              '# columns time_ps vacx vacy vacz sdcx sdcy sdcz\n')
    with open(p, 'w') as f:
        f.write(header)
        f.write(header)
        f.write(' '.join(str(v) for v in range(7)) + '\n')
    with pytest.raises(ValueError) as e:
        read_sdc(str(p))
    assert '2 header blocks' in str(e.value)


@pytest.mark.parametrize('name,contents,reader', [
    ('sdc.out', '# columns time_ps vacx vacy vacz sdcx sdcy sdcz\n', read_sdc),
    ('sdc.out', '', read_sdc),
    ('msd.out', '# columns time_ps msdx msdy msdz sdcx sdcy sdcz\n', read_msd),
])
def test_a_reader_is_silent_on_a_file_with_no_data_rows(tmpdir, name, contents, reader):
    """The row count comes from the header pass, so `np.loadtxt`, which warns
    on a file that holds no data rows, is never reached for one."""
    p = tmpdir.join(name)
    p.write(contents)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert len(reader(str(p))) == 0


def test_read_shc_is_silent_on_a_file_with_no_data_rows(tmpdir):
    p = tmpdir.join('shc.out')
    _write_shc_file(p, num_correlation_rows=0, num_frequency_rows=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        correlation, shc = read_shc(str(p))
    assert len(correlation) == 0
    assert len(shc) == 0
