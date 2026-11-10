"""Tests of the GPUMD readers for ``dipole.out`` and ``polarizability.out``."""

import os

import numpy as np
import pytest

from calorine.gpumd import read_dipole, read_polarizability

cwd = os.path.dirname(os.path.abspath(__file__))
dipole_file = os.path.join(cwd, 'example_files', 'dipole.out')
polarizability_file = os.path.join(cwd, 'example_files', 'polarizability.out')


# ── IO: read_dipole ───────────────────────────────────────────────────────────

@pytest.fixture
def dipole_df():
    return read_dipole(dipole_file)


def test_read_dipole_columns(dipole_df):
    assert list(dipole_df.columns) == ['step', 'dipole_x', 'dipole_y', 'dipole_z']


def test_read_dipole_step_dtype(dipole_df):
    assert dipole_df['step'].dtype in (np.int32, np.int64)


def test_read_dipole_shape(dipole_df):
    assert dipole_df.shape == (5, 4)


def test_read_dipole_values(dipole_df):
    assert np.isclose(dipole_df['dipole_x'].iloc[0], -9.10887, rtol=0, atol=1e-5)
    assert np.isclose(dipole_df['dipole_z'].iloc[0], -4.08236, rtol=0, atol=1e-5)
    assert dipole_df['step'].iloc[0] == 1


def test_read_dipole_dtypes(dipole_df):
    for col in ['dipole_x', 'dipole_y', 'dipole_z']:
        assert dipole_df[col].dtype == np.float64


def test_read_dipole_file_not_found():
    with pytest.raises(Exception):
        read_dipole('nonexistent_dipole.out')


def test_read_dipole_with_header(tmp_path):
    """Header-driven parsing: column names come from the header's
    `# columns` line, as written."""
    p = tmp_path / 'dipole.out'
    header = (
        '# dump_dipole 4\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        '# dt_output 2.0000000000e+01 fs\n'
        '# columns step dipole_x dipole_y dipole_z\n'
    )
    row = ' '.join(str(v) for v in range(4)) + '\n'
    p.write_text(header + row + row)

    df = read_dipole(str(p))
    assert list(df.columns) == ['time_ps', 'step', 'dipole_x', 'dipole_y', 'dipole_z']
    assert len(df) == 2
    assert df['step'].iloc[0] == 0
    assert np.isclose(df['dipole_x'].iloc[0], 1.0)


def test_read_dipole_with_header_single_row(tmp_path):
    """A single data row with a header loads a 1-D array internally and
    must still be reshaped into a 2-D row."""
    p = tmp_path / 'dipole.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step dipole_x dipole_y dipole_z\n'
    )
    row = ' '.join(str(v) for v in range(4)) + '\n'
    p.write_text(header + row)

    df = read_dipole(str(p))
    assert list(df.columns) == ['time_ps', 'step', 'dipole_x', 'dipole_y', 'dipole_z']
    assert len(df) == 1


def test_read_dipole_header_only_no_rows(tmp_path):
    """A header-bearing file that has not been written to yet gives an empty
    frame carrying the columns the header names."""
    p = tmp_path / 'dipole.out'
    p.write_text(
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step dipole_x dipole_y dipole_z\n'
    )
    dipole = read_dipole(str(p))
    assert list(dipole.columns) == ['time_ps', 'step', 'dipole_x', 'dipole_y', 'dipole_z']
    assert len(dipole) == 0


def test_read_dipole_single_row(tmp_path):
    """A single data row without a header (legacy GPUMD output) also loads
    a 1-D array internally and must still be reshaped into a 2-D row."""
    p = tmp_path / 'dipole.out'
    p.write_text('1 -9.10887 6.6864 -4.08236\n')

    df = read_dipole(str(p))
    assert list(df.columns) == ['step', 'dipole_x', 'dipole_y', 'dipole_z']
    assert len(df) == 1
    assert df['step'].iloc[0] == 1
    assert np.isclose(df['dipole_x'].iloc[0], -9.10887)


def test_read_dipole_with_header_row_count_mismatch(tmp_path):
    """Header declares N columns but a data row has a different count."""
    p = tmp_path / 'dipole.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step dipole_x dipole_y dipole_z\n'
    )
    row = ' '.join(str(v) for v in range(3)) + '\n'
    p.write_text(header + row)
    with pytest.raises(ValueError) as e:
        read_dipole(str(p))
    assert 'header declares 4 columns' in str(e)


def test_read_dipole_header_unrecognized_column(tmp_path):
    """An unrecognized column token is carried through under its own name."""
    p = tmp_path / 'dipole.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step dipole_x dipole_y dipole_z bogus_column\n'
    )
    row = ' '.join(str(v) for v in range(5)) + '\n'
    p.write_text(header + row)
    dipole = read_dipole(str(p))
    assert list(dipole.columns) == [
        'time_ps',
        'step',
        'dipole_x',
        'dipole_y',
        'dipole_z',
        'bogus_column',
    ]


@pytest.mark.parametrize('reader, columns', [
    (read_dipole, 'step dipole_x dipole_y dipole_z time_ps'),
    (read_polarizability, 'step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx time_ps'),
])
def test_header_naming_the_time_column_raises(tmp_path, reader, columns):
    """A header may not name the time_ps column that the reader builds itself."""
    p = tmp_path / 'output.out'
    header = f'# num_atoms 4\n# dt_output 4 fs\n# columns {columns}\n'
    p.write_text(header + ' '.join('1' for _ in columns.split()) + '\n')
    with pytest.raises(ValueError, match='names the column time_ps'):
        reader(str(p))


def test_read_dipole_header_missing_columns_line(tmp_path):
    p = tmp_path / 'dipole.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
    )
    p.write_text(header + ' '.join(str(v) for v in range(4)) + '\n')
    with pytest.raises(ValueError) as e:
        read_dipole(str(p))
    assert 'columns' in str(e)


def test_read_dipole_header_missing_num_atoms_line(tmp_path):
    p = tmp_path / 'dipole.out'
    header = (
        '# dt_output 4 fs\n'
        '# columns step dipole_x dipole_y dipole_z\n'
    )
    p.write_text(header + ' '.join(str(v) for v in range(4)) + '\n')
    with pytest.raises(ValueError) as e:
        read_dipole(str(p))
    assert 'num_atoms' in str(e)


def test_read_dipole_header_missing_dt_output_line(tmp_path):
    p = tmp_path / 'dipole.out'
    header = (
        '# num_atoms 4\n'
        '# columns step dipole_x dipole_y dipole_z\n'
    )
    p.write_text(header + ' '.join(str(v) for v in range(4)) + '\n')
    with pytest.raises(ValueError) as e:
        read_dipole(str(p))
    assert 'dt_output' in str(e)


# ── IO: read_polarizability ───────────────────────────────────────────────────

@pytest.fixture
def polarizability_df():
    return read_polarizability(polarizability_file)


def test_read_polarizability_columns(polarizability_df):
    assert list(polarizability_df.columns) == [
        'step',
        'pol_xx',
        'pol_yy',
        'pol_zz',
        'pol_xy',
        'pol_yz',
        'pol_zx',
    ]


def test_read_polarizability_step_dtype(polarizability_df):
    assert polarizability_df['step'].dtype in (np.int32, np.int64)


def test_read_polarizability_shape(polarizability_df):
    assert polarizability_df.shape == (5, 7)


def test_read_polarizability_values(polarizability_df):
    assert np.isclose(polarizability_df['pol_xx'].iloc[0], 1.23456789e+01, rtol=1e-6)
    assert np.isclose(polarizability_df['pol_xy'].iloc[0], 2.34567890e-01, rtol=1e-6)
    assert polarizability_df['step'].iloc[4] == 5


def test_read_polarizability_dtypes(polarizability_df):
    for col in ['pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx']:
        assert polarizability_df[col].dtype == np.float64


def test_read_polarizability_file_not_found():
    with pytest.raises(Exception):
        read_polarizability('nonexistent_polarizability.out')


def test_read_polarizability_scale():
    """scale divides signal columns by the given factor; step is unaffected."""
    df_raw = read_polarizability(polarizability_file)
    df_scaled = read_polarizability(polarizability_file, scale=2.0)
    assert df_scaled['step'].equals(df_raw['step'])
    for col in ['pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx']:
        np.testing.assert_allclose(df_scaled[col].to_numpy(),
                                   df_raw[col].to_numpy() / 2.0, rtol=1e-12)


def test_read_polarizability_scale_leaves_other_columns_alone(tmp_path):
    """`scale` applies to the susceptibility components and leaves any other
    column alone."""
    p = tmp_path / 'polarizability.out'
    p.write_text(
        '# format_version 1\n# num_atoms 4\n# dt_output 1.0e+01 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx time_fs\n'
        '10 4.0 8.0 12.0 0.0 0.0 0.0 10.0\n20 4.0 8.0 12.0 0.0 0.0 0.0 20.0\n')
    df = read_polarizability(str(p), normalize=True)
    assert df.pol_xx.iloc[0] == 1.0
    assert df.time_fs.iloc[0] == 10.0


def test_read_polarizability_rejects_a_non_positive_scale(tmp_path):
    p = tmp_path / 'polarizability.out'
    p.write_text(
        '# format_version 1\n# num_atoms 4\n# dt_output 1.0e+01 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
        '10 4.0 8.0 12.0 0.0 0.0 0.0\n')
    with pytest.raises(ValueError) as e:
        read_polarizability(str(p), scale=0)
    assert 'positive' in str(e.value)


def test_read_polarizability_rejects_normalize_false_with_scale(tmp_path):
    """The two arguments ask for opposite things, so neither of them can
    silently take precedence."""
    p = tmp_path / 'polarizability.out'
    p.write_text(
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
        '0 1 1 1 1 1 1\n'
    )
    with pytest.raises(ValueError) as e:
        read_polarizability(str(p), normalize=False, scale=2)
    assert 'normalize=False' in str(e.value)
    assert 'scale=2' in str(e.value)


def test_read_dipole_lays_the_run_blocks_end_to_end(tmp_path):
    """GPUMD appends a header per `run` and restarts the step counter; the
    time axis runs across the blocks."""
    p = tmp_path / 'dipole.out'
    block1 = ('# format_version 1\n# num_atoms 4\n# dt_output 2.0e+00 fs\n'
              '# columns step dipole_x dipole_y dipole_z\n'
              '1 0 0 0\n3 0 0 0\n')
    block2 = ('# format_version 1\n# num_atoms 4\n# dt_output 8.0e+00 fs\n'
              '# columns step dipole_x dipole_y dipole_z\n'
              '1 0 0 0\n2 0 0 0\n')
    p.write_text(block1 + block2)
    df = read_dipole(str(p))
    np.testing.assert_allclose(df.time_ps.to_numpy(), [0.002, 0.004, 0.012, 0.020])
    np.testing.assert_array_equal(df.step.to_numpy(), [1, 3, 1, 2])


def test_read_polarizability_header_only_no_rows(tmp_path):
    """A header-bearing file that has not been written to yet gives an empty
    frame carrying the columns the header names."""
    p = tmp_path / 'polarizability.out'
    p.write_text(
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    polarizability = read_polarizability(str(p))
    assert list(polarizability.columns) == [
        'time_ps', 'step', 'pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx',
    ]
    assert len(polarizability) == 0


def test_read_polarizability_single_row(tmp_path):
    """A single data row without a header (legacy GPUMD output) also loads
    a 1-D array internally and must still be reshaped into a 2-D row."""
    p = tmp_path / 'polarizability.out'
    p.write_text('1 2.0 3.0 4.0 5.0 6.0 7.0\n')

    df = read_polarizability(str(p))
    assert list(df.columns) == ['step', 'pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx']
    assert len(df) == 1
    assert df['step'].iloc[0] == 1
    assert np.isclose(df['pol_xx'].iloc[0], 2.0)


def test_read_polarizability_with_header(tmp_path):
    """Header-driven parsing: column names come from the `# columns` line of
    the header, as written.
    The `num_atoms` line of the header supplies the divisor when `scale` is
    not passed explicitly."""
    p = tmp_path / 'polarizability.out'
    header = (
        '# dump_polarizability 4\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# cell 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n'
        '# dt_output 2.0000000000e+01 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    p.write_text(header + row + row)

    df = read_polarizability(str(p), normalize=True)
    assert list(df.columns) == [
        'time_ps',
        'step',
        'pol_xx',
        'pol_yy',
        'pol_zz',
        'pol_xy',
        'pol_yz',
        'pol_zx',
    ]
    assert len(df) == 2
    assert df['step'].iloc[0] == 0
    # 7th raw column (pol_zx), auto-scaled by num_atoms=4: 6.0 / 4
    assert np.isclose(df['pol_zx'].iloc[0], 1.5)


def test_read_polarizability_with_header_single_row(tmp_path):
    """A single data row with a header loads a 1-D array internally and
    must still be reshaped into a 2-D row."""
    p = tmp_path / 'polarizability.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    p.write_text(header + row)

    df = read_polarizability(str(p), scale=1)
    assert list(df.columns) == [
        'time_ps',
        'step',
        'pol_xx',
        'pol_yy',
        'pol_zz',
        'pol_xy',
        'pol_yz',
        'pol_zx',
    ]
    assert len(df) == 1
    assert df['step'].iloc[0] == 0


def test_read_polarizability_with_header_scale(tmp_path):
    """`scale` takes precedence over the `num_atoms` line of the header."""
    p = tmp_path / 'polarizability.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    p.write_text(header + row)

    df_raw = read_polarizability(str(p), normalize=True)  # divided by 4.0
    df_scaled = read_polarizability(str(p), scale=2.0)  # divided by 2.0
    assert df_scaled['step'].equals(df_raw['step'])
    for col in ['pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'pol_zx']:
        np.testing.assert_allclose(df_scaled[col].to_numpy(),
                                   df_raw[col].to_numpy() * 2.0, rtol=1e-12)


def test_read_polarizability_with_header_row_count_mismatch(tmp_path):
    """Header declares N columns but a data row has a different count."""
    p = tmp_path / 'polarizability.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    row = ' '.join(str(v) for v in range(6)) + '\n'
    p.write_text(header + row)
    with pytest.raises(ValueError) as e:
        read_polarizability(str(p))
    assert 'header declares 7 columns' in str(e)


def test_read_polarizability_header_unrecognized_column(tmp_path):
    """An unrecognized column token is carried through under its own name."""
    p = tmp_path / 'polarizability.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz bogus_column\n'
    )
    row = ' '.join(str(v) for v in range(7)) + '\n'
    p.write_text(header + row)
    polarizability = read_polarizability(str(p))
    assert list(polarizability.columns) == [
        'time_ps', 'step', 'pol_xx', 'pol_yy', 'pol_zz', 'pol_xy', 'pol_yz', 'bogus_column',
    ]


def test_read_polarizability_header_missing_columns_line(tmp_path):
    p = tmp_path / 'polarizability.out'
    header = (
        '# num_atoms 4\n'
        '# dt_output 4 fs\n'
    )
    p.write_text(header + ' '.join(str(v) for v in range(4)) + '\n')
    with pytest.raises(ValueError) as e:
        read_polarizability(str(p))
    assert 'columns' in str(e)


def test_read_polarizability_header_missing_num_atoms_line(tmp_path):
    p = tmp_path / 'polarizability.out'
    header = (
        '# dt_output 4 fs\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    p.write_text(header + ' '.join(str(v) for v in range(4)) + '\n')
    with pytest.raises(ValueError) as e:
        read_polarizability(str(p))
    assert 'num_atoms' in str(e)


def test_read_polarizability_header_missing_dt_output_line(tmp_path):
    p = tmp_path / 'polarizability.out'
    header = (
        '# num_atoms 4\n'
        '# columns step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx\n'
    )
    p.write_text(header + ' '.join(str(v) for v in range(4)) + '\n')
    with pytest.raises(ValueError) as e:
        read_polarizability(str(p))
    assert 'dt_output' in str(e)
