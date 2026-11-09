import tempfile

import numpy as np
import pytest

from calorine.gpumd import read_thermo


# 9 columns --> orthorhombic cell pre GPUMD v3.3.1
orthorombic_pre_gpumd_v331 = [
                'temperature',
                'kinetic_energy',
                'potential_energy',
                'stress_xx',
                'stress_yy',
                'stress_zz',
                'cell_xx',
                'cell_yy',
                'cell_zz',
]

# 15 columns --> triclinc cell pre GPUMD v3.3.1
triclinic_pre_gpumd_v331 = [
                'temperature',
                'kinetic_energy',
                'potential_energy',
                'stress_xx',
                'stress_yy',
                'stress_zz',
                'cell_xx',
                'cell_xy',
                'cell_xz',
                'cell_yx',
                'cell_yy',
                'cell_yz',
                'cell_zx',
                'cell_zy',
                'cell_zz',
            ]

# 12 columns --> orthorhombic cell GPUMD v3.3.1 forward
orthorombic_post_gpumd_v331 = [
                'temperature',
                'kinetic_energy',
                'potential_energy',
                'stress_xx',
                'stress_yy',
                'stress_zz',
                'stress_yz',
                'stress_xz',
                'stress_xy',
                'cell_xx',
                'cell_yy',
                'cell_zz',
            ]

# 18 columns --> triclinic cell GPUMD v3.3.1 forward
triclinic_post_gpumd_v331 = [
                'temperature',
                'kinetic_energy',
                'potential_energy',
                'stress_xx',
                'stress_yy',
                'stress_zz',
                'stress_yz',
                'stress_xz',
                'stress_xy',
                'cell_xx',
                'cell_xy',
                'cell_xz',
                'cell_yx',
                'cell_yy',
                'cell_yz',
                'cell_zx',
                'cell_zy',
                'cell_zz',
            ]


@pytest.mark.parametrize('file,columns', [
    ('thermo_ortho_v3.2.out', orthorombic_pre_gpumd_v331),
    ('thermo_tri_v3.2.out', triclinic_pre_gpumd_v331),
    ('thermo_ortho_v3.9.out', orthorombic_post_gpumd_v331),
    ('thermo_tri_v3.9.out', triclinic_post_gpumd_v331)
])
def test_read_thermo_file_types(file, columns):
    """Reads a thermo.out file with orthorombic and triclinic structures"""
    thermo = read_thermo(f'tests/example_files/{file}')
    assert list(thermo.columns) == columns + [
        'volume', 'pressure',
        'cell_length_1', 'cell_length_2', 'cell_length_3',
        'cell_angle_12', 'cell_angle_13', 'cell_angle_23']


def test_read_thermo_committed_header_example_file():
    """Reads a committed, header-bearing thermo.out fixture (as opposed to
    the inline-string fixtures used elsewhere), representative of real
    GPUMD >= 5.6 output."""
    thermo = read_thermo('tests/example_files/thermo_header_v5.7.out', normalize=True)
    assert list(thermo.columns) == ['time'] + triclinic_post_gpumd_v331 + [
        'volume', 'pressure',
        'cell_length_1', 'cell_length_2', 'cell_length_3',
        'cell_angle_12', 'cell_angle_13', 'cell_angle_23',
    ]
    assert len(thermo) == 5
    assert np.isclose(thermo.kinetic_energy.iloc[0], 3.0987 / 8)
    assert np.allclose(thermo.time.to_numpy(), (np.arange(5) + 1) * 1.0)
    assert np.isclose(thermo.cell_length_1.iloc[0], 5.43)
    assert np.isclose(thermo.cell_angle_12.iloc[0], 90)


@pytest.mark.parametrize(
    'thermo_test_input',
    [
        (orthorombic_pre_gpumd_v331),
        (triclinic_pre_gpumd_v331),
        (orthorombic_post_gpumd_v331),
        (triclinic_post_gpumd_v331)
    ],
)
def test_read_thermo_pass(thermo_test_input):
    """Reads dummy thermo.out files and checks that the correct columns are being returned"""
    s = ' '.join(map(str, range(len(thermo_test_input)))) + '\n'
    tmpfile = tempfile.NamedTemporaryFile()
    with open(tmpfile.name, 'w') as f:
        for _ in range(10):
            f.write(s)
    with open(tmpfile.name, 'r') as f:
        thermo = read_thermo(f.name)
    tmpfile.close()
    assert list(thermo.columns) == \
           thermo_test_input + ['volume', 'pressure',
                                'cell_length_1', 'cell_length_2', 'cell_length_3',
                                'cell_angle_12', 'cell_angle_13', 'cell_angle_23']


def test_read_thermo_fail():
    """Checks that ValueError is raised if the number of columns is incorrect"""
    for n in range(1, 21):
        s = ' '.join(map(str, range(n))) + '\n'
        tmpfile = tempfile.NamedTemporaryFile()
        with open(tmpfile.name, 'w') as f:
            for _ in range(10):
                f.write(s)
        with open(tmpfile.name, 'r') as f:
            if n in [9, 15, 12, 18]:
                _ = read_thermo(f.name)
            else:
                with pytest.raises(ValueError) as e:
                    read_thermo(f.name)
                assert 'Expected 9, 12, 15 or 18 columns.' in str(e)
        tmpfile.close()


def test_read_thermo_malformed_file(tmpdir):
    """Tries to read a malformed thermo.out file"""
    p = tmpdir.join('thermo_invalid.out')
    p.write('NaN NaN NaN NaN NaN NaN\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert (
        'Input file contains 6 data columns. Expected 9, 12, 15 or 18 columns.'
        in str(e)
    )


def test_read_thermo_with_header(tmpdir):
    """Header-driven parsing: the column names and, when `natoms` is left
    unset, the atom count come from the header."""
    p = tmpdir.join('thermo.out')
    header = (
        '# dump_thermo 1000\n'
        '# format_version 1\n'
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    row = ' '.join(str(v) for v in range(18)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
        f.write(row)

    df = read_thermo(str(p), normalize=True)
    assert list(df.columns) == ['time'] + triclinic_post_gpumd_v331 + [
        'volume', 'pressure',
        'cell_length_1', 'cell_length_2', 'cell_length_3',
        'cell_angle_12', 'cell_angle_13', 'cell_angle_23',
    ]
    assert len(df) == 2
    assert np.isclose(df.kinetic_energy.iloc[0], 1 / 4)
    assert np.isclose(df.potential_energy.iloc[0], 2 / 4)
    # row values 0..17 map onto T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz
    assert np.isclose(df.pressure.iloc[0], (3 + 4 + 5) / 3)
    assert np.isclose(df.cell_length_1.iloc[0], np.sqrt(9 ** 2 + 10 ** 2 + 11 ** 2))
    assert np.isclose(df.cell_length_2.iloc[0], np.sqrt(12 ** 2 + 13 ** 2 + 14 ** 2))
    assert np.isclose(df.cell_length_3.iloc[0], np.sqrt(15 ** 2 + 16 ** 2 + 17 ** 2))
    # dt_output is 1.0 fs -> ps, and the first row sits one interval in
    assert np.allclose(df.time.to_numpy(), (np.arange(2) + 1) * 1e-3)


_TWO_BLOCK_THERMO = (
    '# dump_thermo 10\n'
    '# format_version 1\n'
    '# num_atoms 4\n'
    '# dt_output 1.0000000000e+01 fs\n'
    '# columns T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n'
    + ' '.join(str(v) for v in range(18)) + '\n'
    + ' '.join(str(v) for v in range(18)) + '\n'
    '# dump_thermo 10\n'
    '# format_version 1\n'
    '# num_atoms 8\n'
    '# dt_output 5.0000000000e+01 fs\n'
    '# columns T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n'
    + ' '.join(str(v) for v in range(18)) + '\n'
    + ' '.join(str(v) for v in range(18)) + '\n'
)


def test_read_thermo_lays_the_run_blocks_end_to_end(tmpdir):
    """GPUMD appends a header per `run`, each with its own `dt_output`, and
    the time axis runs across them."""
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write(_TWO_BLOCK_THERMO)
    thermo = read_thermo(str(p))
    np.testing.assert_allclose(thermo.time.to_numpy(), [0.01, 0.02, 0.07, 0.12])


def test_read_thermo_normalizes_each_run_block_by_its_own_num_atoms(tmpdir):
    """A second `gpumd` invocation in the same directory can run a different
    cell, and each block carries its own `num_atoms`."""
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write(_TWO_BLOCK_THERMO)
    thermo = read_thermo(str(p), normalize=True)
    np.testing.assert_allclose(thermo.kinetic_energy.to_numpy(),
                               [1 / 4, 1 / 4, 1 / 8, 1 / 8])


def test_read_thermo_normalizes_the_volume(tmpdir):
    """The volume is divided by the atom count of its block, as the energies are, while the
    cell lengths are left as they are."""
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write('# num_atoms 2\n# dt_output 1 fs\n'
                '# columns T KE PE sxx syy szz ax by cz\n')
        f.write('300 1 2 0 0 0 3 4 5\n')
        f.write('# num_atoms 4\n# dt_output 1 fs\n'
                '# columns T KE PE sxx syy szz ax by cz\n')
        f.write('300 1 2 0 0 0 3 4 10\n')
    assert read_thermo(str(p)).volume.tolist() == pytest.approx([60, 120])
    assert read_thermo(str(p), normalize=True).volume.tolist() == pytest.approx([30, 30])
    assert read_thermo(str(p), natoms=6).volume.tolist() == pytest.approx([10, 20])
    assert read_thermo(str(p), normalize=True).cell_length_3.tolist() == pytest.approx([5, 10])


def test_read_thermo_ignores_a_comment_that_is_not_a_gpumd_header(tmpdir):
    """A leading `#` line of another origin leaves the column-count parsing
    in place."""
    p = tmpdir.join('thermo.out')
    row = ' '.join(str(v) for v in range(18)) + '\n'
    with open(p, 'w') as f:
        f.write('# produced by a post-processing script\n')
        f.write(row)
    thermo = read_thermo(str(p))
    assert list(thermo.columns) == triclinic_post_gpumd_v331 + [
        'volume', 'pressure',
        'cell_length_1', 'cell_length_2', 'cell_length_3',
        'cell_angle_12', 'cell_angle_13', 'cell_angle_23',
    ]
    assert 'time' not in thermo


def test_read_thermo_header_column_clashing_with_a_derived_column(tmpdir):
    """A carried-through column may not take the name of one read_thermo
    derives."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz volume\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(19)) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'volume' in str(e.value)


def test_read_thermo_header_naming_a_column_twice(tmpdir):
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz Q Q\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(20)) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'more than once' in str(e.value)


def test_read_thermo_rejects_normalize_false_with_natoms(tmpdir):
    """The two arguments ask for opposite things, so neither of them can
    silently take precedence."""
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write(_TWO_BLOCK_THERMO)
    with pytest.raises(ValueError) as e:
        read_thermo(str(p), normalize=False, natoms=2)
    assert 'normalize=False' in str(e.value)
    assert 'natoms=2' in str(e.value)


def test_read_thermo_does_not_normalize_by_default(tmpdir):
    """The energies come back as written unless normalization is asked for."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(18)) + '\n')
    assert np.isclose(read_thermo(str(p)).kinetic_energy.iloc[0], 1)
    assert np.isclose(read_thermo(str(p), normalize=True).kinetic_energy.iloc[0], 1 / 4)


def test_read_thermo_normalize_without_a_header(tmpdir):
    """A header-less file carries no atom count, and `natoms` supplies it."""
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write(' '.join(str(v) for v in range(18)) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p), normalize=True)
    assert 'no header' in str(e.value)
    assert np.isclose(read_thermo(str(p), natoms=2).kinetic_energy.iloc[0], 1 / 2)


def test_read_thermo_natoms_argument_takes_precedence(tmpdir):
    """An explicit `natoms` takes precedence over the `num_atoms` line of the
    header."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    row = ' '.join(str(v) for v in range(18)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)

    df = read_thermo(str(p), natoms=2)
    assert np.isclose(df.kinetic_energy.iloc[0], 1 / 2)
    assert np.isclose(df.potential_energy.iloc[0], 2 / 2)


def test_read_thermo_header_without_stress_or_cell_columns(tmpdir):
    """A header that names neither the stresses nor the cell cannot yield the
    derived columns, and says so."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write('0 1 2\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'stress_xx' in str(e.value)
    assert 'cell_xx' in str(e.value)


def test_read_thermo_with_header_quantum_thermostat(tmpdir):
    """T_target/KE_quantum (integrate.type >= 31) map onto the same
    friendly temperature/kinetic_energy tags as T/KE."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 10\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T_target KE_quantum PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    row = ' '.join(str(v) for v in range(18)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)

    df = read_thermo(str(p), normalize=True)
    assert list(df.columns) == ['time'] + triclinic_post_gpumd_v331 + [
        'volume', 'pressure',
        'cell_length_1', 'cell_length_2', 'cell_length_3',
        'cell_angle_12', 'cell_angle_13', 'cell_angle_23',
    ]
    assert np.isclose(df.kinetic_energy.iloc[0], 1 / 10)


def test_read_thermo_header_unrecognized_column(tmpdir):
    """Column names absent from the map are carried through unchanged, as for
    the two columns a muNEP run appends."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz mu_e Q\n'
    )
    row = ' '.join(str(v) for v in range(20)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    thermo = read_thermo(str(p))
    assert list(thermo.columns) == (
        ['time'] + triclinic_post_gpumd_v331 + ['mu_e', 'Q']
        + ['volume', 'pressure',
           'cell_length_1', 'cell_length_2', 'cell_length_3',
           'cell_angle_12', 'cell_angle_13', 'cell_angle_23']
    )


def test_read_thermo_takes_the_columns_of_each_block(tmpdir):
    """A block names its own columns, and a column absent from a block is NaN in its rows.

    A run of a NEP model followed by a run of a muNEP model in the same directory writes `mu_e`
    and `Q` in the second header only.
    """
    p = tmpdir.join('thermo.out')
    base = 'T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz'
    with open(p, 'w') as f:
        for extra, values in (('', []), (' mu_e Q', ['0.3', '0.5'])):
            f.write('# num_atoms 4\n'
                    '# dt_output 1.0000000000e+00 fs\n'
                    f'# columns {base}{extra}\n')
            for _ in range(2):
                f.write(' '.join(['1'] * 18 + values) + '\n')
    thermo = read_thermo(str(p))
    assert np.all(np.isnan(thermo.mu_e.to_numpy()[:2]))
    assert thermo.mu_e.tolist()[2:] == [0.3, 0.3]
    assert np.all(np.isnan(thermo.Q.to_numpy()[:2]))
    assert thermo.Q.tolist()[2:] == [0.5, 0.5]


def test_read_thermo_derives_the_cell_of_an_orthogonal_block(tmpdir):
    """The rows of a block with an orthogonal cell take its off-diagonal components as zero in
    the derived columns, while another block of the file names a full cell."""
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write('# num_atoms 2\n# dt_output 1 fs\n'
                '# columns T KE PE sxx syy szz ax ay az bx by bz cx cy cz\n')
        f.write('300 1 2 0 0 0 3 0 0 0 4 0 0 0 5\n')
        f.write('# num_atoms 2\n# dt_output 1 fs\n'
                '# columns T KE PE sxx syy szz ax by cz\n')
        f.write('300 1 2 0 0 0 3 4 5\n')
    thermo = read_thermo(str(p))
    assert np.isnan(thermo.cell_xy[1])
    assert thermo.volume.tolist() == pytest.approx([60, 60])
    for i, length in enumerate((3, 4, 5), start=1):
        assert thermo[f'cell_length_{i}'].tolist() == pytest.approx([length, length])
    assert thermo.cell_angle_12.tolist() == pytest.approx([90, 90])


def test_read_thermo_block_names_a_column_twice(tmpdir):
    """A block that names a column twice is rejected also when the other blocks name other
    columns."""
    columns = 'T KE PE sxx syy szz ax by cz'
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        for block_columns in (columns.replace('PE', 'PE PE'), f'{columns} extra'):
            f.write(f'# num_atoms 4\n# dt_output 1 fs\n# columns {block_columns}\n')
            f.write(' '.join(['1.0'] * len(block_columns.split())) + '\n')
    with pytest.raises(ValueError, match='names the columns potential_energy more than once'):
        read_thermo(str(p))


def test_read_thermo_header_missing_columns_line(tmpdir):
    """A header with num_atoms but no columns line fails loudly."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(18)) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'columns' in str(e)


def test_read_thermo_with_header_row_count_mismatch(tmpdir):
    """Header declares N columns but a data row has a different count."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    row = ' '.join(str(v) for v in range(17)) + '\n'
    with open(p, 'w') as f:
        f.write(header)
        f.write(row)
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'header declares 18 columns' in str(e)


def test_read_thermo_header_missing_num_atoms(tmpdir):
    """A header missing the required num_atoms line fails loudly."""
    p = tmpdir.join('thermo.out')
    header = (
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(18)) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'num_atoms' in str(e)


def test_read_thermo_header_missing_dt_output(tmpdir):
    """A header missing the required dt_output line fails loudly."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(18)) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'dt_output' in str(e)


@pytest.mark.parametrize('rows_per_block', [(0, 1), (1, 0)])
def test_read_thermo_ignores_the_columns_of_a_block_without_rows(tmpdir, rows_per_block):
    """A run stopped before its first output leaves a header without rows
    behind, and its columns take no part in the comparison of the blocks."""
    columns = 'T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz'
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        for block_columns, n_rows in zip((f'{columns} extra', columns), rows_per_block):
            f.write(f'# num_atoms 4\n# dt_output 1 fs\n# columns {block_columns}\n')
            f.write((' '.join(['1.0'] * len(block_columns.split())) + '\n') * n_rows)
    thermo = read_thermo(str(p))
    assert len(thermo) == 1
    assert ('extra' in thermo.columns) == (rows_per_block == (1, 0))


def test_read_thermo_blocks_with_different_columns_after_a_block_without_rows(tmpdir):
    """The blocks followed by rows are combined, and the block without rows is skipped."""
    columns = 'T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz'
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        for block_columns, n_rows in ((columns, 0), (columns, 1), (f'{columns} extra', 1)):
            f.write(f'# num_atoms 4\n# dt_output 1 fs\n# columns {block_columns}\n')
            f.write((' '.join(['1.0'] * len(block_columns.split())) + '\n') * n_rows)
    thermo = read_thermo(str(p))
    assert len(thermo) == 2
    assert np.isnan(thermo.extra[0])
    assert thermo.extra[1] == 1.0


def test_read_thermo_second_block_missing_columns(tmpdir):
    """A block without a columns line is rejected as the first block is."""
    columns = 'T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz'
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        f.write(f'# num_atoms 4\n# dt_output 1 fs\n# columns {columns}\n')
        f.write(' '.join(['1.0'] * 18) + '\n')
        f.write('# num_atoms 4\n# dt_output 1 fs\n')
        f.write(' '.join(['1.0'] * 18) + '\n')
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'missing the required `columns` line' in str(e.value)


def test_read_thermo_classical_run_followed_by_a_path_integral_run(tmpdir):
    """GPUMD names the first two columns differently for a path-integral run,
    and read_thermo gives both spellings the same names, so the blocks agree."""
    rest = 'PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz'
    p = tmpdir.join('thermo.out')
    with open(p, 'w') as f:
        for first in ('T KE', 'T_target KE_quantum'):
            f.write(f'# num_atoms 4\n# dt_output 1 fs\n# columns {first} {rest}\n')
            f.write(' '.join(['8.0'] * 18) + '\n')
    thermo = read_thermo(str(p), normalize=True)
    assert len(thermo) == 2
    assert np.allclose(thermo.time, [1e-3, 2e-3])
    assert np.allclose(thermo.kinetic_energy, [2.0, 2.0])


def test_read_thermo_keeps_a_column_name_with_a_numeric_suffix(tmpdir):
    """thermo.out has no per-group columns, so a name such as PE_1 is carried
    through as written."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz PE_1\n'
    )
    with open(p, 'w') as f:
        f.write(header)
        f.write(' '.join(str(v) for v in range(19)) + '\n')
    thermo = read_thermo(str(p))
    assert thermo.PE_1.iloc[0] == 18


def test_read_thermo_header_only_no_rows(tmpdir):
    """A thermo.out containing only the header (dump created but not yet
    populated) should not crash and should return an empty, named frame."""
    p = tmpdir.join('thermo.out')
    header = (
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T KE PE sxx syy szz syz sxz sxy'
        ' ax ay az bx by bz cx cy cz\n'
    )
    p.write(header)
    df = read_thermo(str(p))
    assert len(df) == 0
    assert list(df.columns) == ['time'] + triclinic_post_gpumd_v331 + [
        'volume', 'pressure',
        'cell_length_1', 'cell_length_2', 'cell_length_3',
        'cell_angle_12', 'cell_angle_13', 'cell_angle_23',
    ]


def test_read_thermo_header_only_missing_required_column(tmpdir):
    """A header naming no kinetic energy column is rejected even when the file
    carries no data rows yet."""
    p = tmpdir.join('thermo.out')
    p.write(
        '# num_atoms 4\n'
        '# dt_output 1.0000000000e+00 fs\n'
        '# columns T PE sxx syy szz ax by cz\n'
    )
    with pytest.raises(ValueError) as e:
        read_thermo(str(p))
    assert 'kinetic_energy' in str(e)


def test_read_thermo_triclinic_volume_sign(tmpdir):
    """A strongly sheared triclinic cell yields a positive volume matching the
    determinant of the cell matrix."""
    row = [
        7.0974353353e+03, 1.9816175244e+02, -2.5708662348e+03,
        6.4815046372e-01, 4.1590591967e+00, 5.8263089212e+00,
        -6.1448989231e-01, -9.8504931530e-01, -3.4654221164e-01,
        -3.0588696631e+00, 8.9328272686e+00, -9.9956971716e+00,
        -9.6720959749e+00, -3.3457770304e+01, 6.9364934782e+01,
        1.0471480360e+01, 2.1054054822e+01, -2.7791964932e+01,
    ]
    thermo = tmpdir.join('thermo.out')
    with open(thermo, 'w') as w:
        w.write(' '.join(str(v) for v in row) + '\n')

    df = read_thermo(str(thermo))

    cell = np.array(row[9:]).reshape(3, 3)
    expected_volume = np.linalg.det(cell)
    assert expected_volume > 0
    assert np.isclose(df.volume.iloc[0], expected_volume)
