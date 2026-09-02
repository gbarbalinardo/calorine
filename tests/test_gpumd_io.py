import tempfile

import numpy as np
import pytest
from ase import Atoms
from ase.units import fs
from ase.build import bulk
from ase.io import read, write

from calorine.gpumd import (
    read_hac,
    read_kappa,
    read_msd,
    read_mcmd,
    read_runfile,
    read_thermo,
    read_thermodynamic_data,
    read_xyz,
    write_runfile,
    write_xyz,
)

from warning_utils import get_warning_messages


# --- read_kappa ---
def test_read_kappa():
    """Reads a kappa.out file"""
    kappa = read_kappa('tests/example_files/kappa.out')
    columns_check = kappa.columns == [
        'kx_in',
        'kx_out',
        'ky_in',
        'ky_out',
        'kz_tot',
        'kx_tot',
        'ky_tot',
    ]
    assert columns_check.all()
    assert isinstance(kappa.index[0], int)
    assert isinstance(kappa['kx_in'][0], np.float64)
    assert kappa.index[0] == 0


def test_read_kappa_single_row(tmpdir):
    """Reads a single row kappa.out file"""
    p = tmpdir.join('kappa.out')
    p.write('0 1 2 3 4\n')
    kappa = read_kappa(str(p))
    columns_check = kappa.columns == [
        'kx_in',
        'kx_out',
        'ky_in',
        'ky_out',
        'kz_tot',
        'kx_tot',
        'ky_tot',
    ]
    assert columns_check.all()
    assert isinstance(kappa.index[0], int)
    assert isinstance(kappa['kx_in'][0], np.float64)
    assert kappa.index[0] == 0


def test_read_kappa_nan():
    """Reads a kappa.out file filed with nans. Should this raise a warning?"""
    kappa = read_kappa('tests/example_files/kappa_nan.out')
    columns_check = kappa.columns == [
        'kx_in',
        'kx_out',
        'ky_in',
        'ky_out',
        'kz_tot',
        'kx_tot',
        'ky_tot',
    ]
    assert columns_check.all()
    assert isinstance(kappa.index[0], int)
    assert isinstance(kappa['kx_in'][0], np.float64)
    assert kappa.index[0] == 0


def test_read_kappa_malformed_file(tmpdir):
    """Tries to read a malformed kappa.out file"""
    p = tmpdir.join('kappa_invalid.out')
    p.write('0 0 0 0 0 0 0 0 0 0 \n')
    with pytest.raises(ValueError) as e:
        read_kappa(str(p))
    assert 'Input file contains 10 data columns. Expected 5 columns.' in str(e)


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


# --- read_hac ---
@pytest.mark.parametrize('columns,exclude_currents,exclude_in_out', [
    (['time', 'kz_tot', 'kx_tot', 'ky_tot'], True, True),
    (['time', 'kx_in', 'kx_out', 'ky_in', 'ky_out', 'kz_tot', 'kx_tot', 'ky_tot'], True, False),
    (['time',
      'jin_jtot_x',
      'jout_jtot_x',
      'jin_jtot_y',
      'jout_jtot_y',
      'kx_in',
      'kx_out',
      'ky_in',
      'ky_out',
      'kz_tot',
      'kx_tot',
      'ky_tot',
      'jjx_tot',
      'jjy_tot',
      'jjz_tot'], False, False)
    ])
def test_read_hac(columns, exclude_currents, exclude_in_out):
    """Reads a hac.out file"""
    hac = read_hac('tests/example_files/hac.out', exclude_currents, exclude_in_out)
    print(hac.columns)
    columns_check = hac.columns == columns
    assert columns_check.all()
    assert isinstance(hac.index[0], int)
    assert isinstance(hac['time'][0], np.float64)
    assert hac.index[0] == 0


def test_read_hac_single_row(tmpdir):
    """Reads a single row hac.out file"""
    p = tmpdir.join('hac.out')
    p.write('0 1 2 3 4 5 6 7 8 9 10\n')
    hac = read_hac(str(p))
    columns_check = hac.columns == [
        'time',
        'kz_tot',
        'kx_tot',
        'ky_tot',
    ]
    assert columns_check.all()
    assert isinstance(hac.index[0], int)
    assert isinstance(hac['time'][0], np.float64)
    assert hac.index[0] == 0


def test_read_hac_nan():
    """Reads a hac.out file filed with nans. Should this raise a warning?"""
    hac = read_hac('tests/example_files/hac_nan.out')
    columns_check = hac.columns == [
        'time',
        'kz_tot',
        'kx_tot',
        'ky_tot',
    ]
    assert columns_check.all()
    assert isinstance(hac.index[0], int)
    assert isinstance(hac['time'][0], np.float64)
    assert hac.index[0] == 0


def test_read_hac_malformed_file(tmpdir):
    """Tries to read a malformed hac.out file"""
    p = tmpdir.join('hac_invalid.out')
    p.write('0 0 0 \n')
    with pytest.raises(ValueError) as e:
        read_hac(str(p))
    assert 'Input file contains 3 data columns. Expected 11 columns.' in str(e)


# --- read_mcmd ---
def test_read_mcmd():
    """Reads a mcmd.out file"""
    df = read_mcmd('tests/example_files/mixed_mcmd.out')
    columns_check = df.columns == [
        'step', 'mc_type', 'md_steps', 'mc_trials',
        'temperature_initial', 'temperature_final', 'acceptance_ratio',
        'phi_Br', 'phi_Cl', 'kappa', 'conc_Br', 'conc_Cl', 'phi_I', 'conc_I',
        'phi_Cs', 'phi_Rb', 'conc_Cs', 'conc_Rb',
    ]

    assert columns_check.all()
    assert len(df) == 18
    assert isinstance(df.index[0], int)
    assert df.index[0] == 0
    assert df.step.iloc[-1] == 1400
    assert df.mc_type.iloc[6] == 'sgc'
    assert df.mc_type.iloc[9] == 'vcsgc'
    assert df.mc_type.iloc[11] == 'canonical'
    assert np.isclose(df.conc_Cs.iloc[15], 0.167095)
    assert np.isclose(df.acceptance_ratio.iloc[6], 0.480952)
    assert df.temperature_initial.iloc[4] == 150.0
    assert df.temperature_initial.iloc[15] == 150.0
    assert df.temperature_final.iloc[15] == 250.0
    assert df.mc_trials.iloc[10] == 240
    assert df.mc_trials.iloc[12] == 2100

    df = read_mcmd('tests/example_files/mixed_mcmd.out', False)
    assert df.step.iloc[-1] == 250


# --- read_thermo ---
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
    columns_check = thermo.columns == columns
    assert columns_check.all()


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
    columns_check = thermo.columns == thermo_test_input
    assert columns_check.all()


def test_read_thermo_fail():
    """Checks that ValueError is raised if the number of columns is incorrect"""
    for n in range(1, 20):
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


# --- read_xyz and write_xyz ---
def test_write_read_xyz(tmpdir):
    """Writes and reads xyz files"""

    f = str(tmpdir.join('atoms.xyz'))
    structure_orig = bulk('C').repeat(3)
    write_xyz(f, structure_orig)
    structure_read = read_xyz(f)
    assert len(structure_orig) == len(structure_read)
    assert np.allclose(structure_orig.cell, structure_read.cell)
    assert np.allclose(structure_orig.positions, structure_read.positions)

    write_xyz(f, structure_orig)
    structure_read = read_xyz(f)
    velocities = structure_read.get_velocities()
    assert np.max(np.abs(velocities)) < 1e-6


def test_write_read_xyz_has_velocity(tmpdir):
    """Writes and reads an orthorhombic structure with velocity."""
    f = str(tmpdir.join('atoms.xyz'))
    structure = Atoms(
        'CCC', positions=[(0, 0, 0), (0, 0, 1.1), (0, 0, 2.2)], cell=[1, 2, 3]
    )
    vel = [[0, 0, 100], [0, 0, 150], [0, 0, 200]]
    structure.set_velocities(vel)
    write_xyz(f, structure)

    # Check the written velocities to be in GPUMD units
    gpumd_structure = read(f)  # Using the ASE reader that does not perform unit conversion.
    ase_to_gpumd_velocity = fs
    assert np.allclose(np.array(vel) * ase_to_gpumd_velocity, gpumd_structure.get_array('vel'))
    structure_read = read_xyz(f)
    velocities = structure_read.get_velocities()
    assert np.allclose(velocities, vel)  # Ensure that units are converted back


def test_write_read_xyz_has_masses(tmpdir):
    """
    Writes and reads an orthorhombic structure with array 'mass'.
    Note that this is different from the ASE array of masses, which
    is called 'masses'.
    This case can occur if an existing xyz file is read with ASE
    and then written to xyz again.
    """
    f = str(tmpdir.join('atoms.xyz'))
    structure = Atoms(
        'CCC', positions=[(0, 0, 0), (0, 0, 1.1), (0, 0, 2.2)], cell=[1, 2, 3]
    )
    masses = np.array([1, 2, 3])
    structure.new_array('mass', masses)
    with pytest.warns(UserWarning) as record:
        write_xyz(f, structure)
    assert get_warning_messages(record) == [
        'Structure already has array "mass"; will use existing values.'
    ]
    structure_read = read_xyz(f)
    read_masses = structure_read.get_array('mass')
    assert np.allclose(read_masses, masses)


def test_write_read_xyz_groupings(tmpdir):
    """Writes and reads a structure with groups"""
    f = str(tmpdir.join('atoms.xyz'))
    structure = Atoms(
        'CCCC',
        positions=[(0, 0, 0), (0, 0, 1.1), (0, 0, 2.2), (0, 0, 3.3)],
        cell=[1, 2, 3],
    )
    write_xyz(f, structure, groupings=[[[0, 1], [2, 3]], [[0], [1, 2, 3]]])
    structure_read = read_xyz(f)
    assert len(structure_read.get_array('group')[0]) == 2


def test_write_xyz_invalid_groupings(tmpdir):
    """Tries to write with invalid groups"""
    f = tmpdir.join('atoms.xyz')
    structure = Atoms(
        'CCC', positions=[(0, 0, 0), (0, 0, 1.1), (0, 0, 2.2)], cell=[1, 2, 3]
    )
    with pytest.raises(ValueError) as e:
        # Too many groupings
        write_xyz(
            f,
            structure,
            groupings=[[[0, 1], [2]], [[0, 1], [2]], [[0, 1], [2]], [[0, 1], [2]]],
        )
    assert 'There can be no more than 3 grouping methods!' in str(e)
    with pytest.raises(ValueError) as e:
        # Number of atoms do not add up to the total
        write_xyz(f, structure, groupings=[[[0, 1], [1, 2]]])
    assert 'method 0 are not compatible with the input structure!' in str(e)


# --- Check dump.xyz ---
# Not a unit test, but a good FYI test for our sake
def test_ase_correctly_parses_dump(tmpdir):
    """Check that ASE can correctly read dump files"""
    dump_file = 'tests/example_files/md_no_velocities_or_forces/dump.xyz'
    snapshots = read(dump_file, index=':')
    traj = tmpdir.join('lmao.traj')
    write(f'{traj}', snapshots)  # Make sure that writing works without crashing
    assert all(snapshots[-1][-1].position == [3.10105816, 2.94360168, 2.68268773])


def test_ase_correctly_parses_dump_forces_and_velocities(tmpdir):
    """Check that ASE can correctly read dump files with forces and velocities"""
    dump_file = 'tests/example_files/md_velocities_and_forces/dump.xyz'
    snapshots = read(dump_file, index=':')
    traj = tmpdir.join('lmao.traj')
    write(f'{traj}', snapshots)  # Make sure that writing works without crashing
    assert all(snapshots[-1][-1].position == [3.24197501, 2.84584855, 2.89100032])
    assert all(
        snapshots[-1].get_array('vel')[-1] == [-0.00033243, 0.00061451, 0.00044743]
    )
    assert all(
        snapshots[-1].get_forces()[-1] == [-0.96089202, -0.01649800, -0.11494368]
    )


# --- Test read_runfile ---
def test_write_read_runfile(tmpdir):
    # Writes and reads a simple runfile
    run = tmpdir.join('run.in')
    keywords = [
        ('time_step', 1.3),
        ('velocity', 1.5),
        ('dump_thermo', 2),
        ('dump_xyz', (3, 'movie.xyz')),
        ('dump_xyz', (5, 'traj.xyz', 'precision', 'double', 'force')),
        ('run', 4),
        ('ensemble', ('nvt_ber', '10.0', '10.3', '100.1337')),
        (
            'fix_velocity',
            '10',
        ),  # Some keywords are not manually typecast; the fallback is string.
        ('plumed', ('plumed.dat', '1000', '0')),
    ]

    write_runfile(str(run), keywords)
    result = read_runfile(str(run))

    for orig_entry, read_entry in zip(keywords, result):
        assert len(orig_entry) == len(read_entry)
        for o, r in zip(orig_entry, read_entry):
            assert o == r
            assert isinstance(o, type(r))


def test_read_runfile_skips_blanks(tmpdir):
    # Should fail to read a malformed runfile
    run = tmpdir.join('run.in')
    run.write('time_step 1\n\n')
    res = read_runfile(str(run))
    assert res[0] == ('time_step', 1.0)


def test_read_runfile_malformed(tmpdir):
    # Should fail to read a malformed runfile
    run = tmpdir.join('run.in')
    run.write('time_step')

    with pytest.raises(ValueError) as e:
        read_runfile(str(run))
    assert 'Line 0 contains only one field:' in str(e)


# --- Test read_thermodynamic_data ---
@pytest.mark.parametrize('file,columns', [
    ('thermo_ortho_v3.2.out', orthorombic_pre_gpumd_v331),
    ('thermo_tri_v3.2.out', triclinic_pre_gpumd_v331),
    ('thermo_ortho_v3.9.out', orthorombic_post_gpumd_v331),
    ('thermo_tri_v3.9.out', triclinic_post_gpumd_v331)
])
@pytest.mark.filterwarnings(r'ignore:Number of rows in .thermo\.out. file')
def test_read_thermodynamic_data(tmpdir, file, columns):
    thermo = tmpdir.join('thermo.out')
    with open(f'tests/example_files/{file}', 'r') as r:
        with open(thermo, 'w') as w:
            lines = r.readlines()
            w.writelines(lines)
    # Write runfile
    run = tmpdir.join('run.in')
    keywords = [
        ('time_step', 1.3),
        ('velocity', 1.5),
        ('dump_thermo', 2),
        ('dump_xyz', (3, 'movie.xyz')),
        ('run', 100),
        ('ensemble', ('nvt_ber', '10.0', '10.3', '100.1337')),
        (
            'fix_velocity',
            '10',
        ),  # Some keywords are not manually typecast; the fallback is string.
        ('plumed', ('plumed.dat', '1000', '0')),
    ]
    write_runfile(str(run), keywords)

    # Read
    df = read_thermodynamic_data(str(tmpdir))
    extra_columns = ['time', 'pressure', 'alat', 'blat', 'clat', 'volume']
    columns.extend(extra_columns)
    columns_check = df.columns == columns
    assert columns_check.all()


@pytest.mark.parametrize('keywords,rows_in_thermo,max_time', [
    ([
        ('time_step', 1),
        ('dump_thermo', 1),
        ('run', 100),
        ('dump_thermo', 1),
        ('run', 100)
    ], 200, 0.2),  # Time step propagates
    ([
        ('time_step', 1),
        ('dump_thermo', 1),
        ('run', 100),
        ('time_step', 0.2),
        ('dump_thermo', 5),
        ('run', 100)
    ], 120, 0.12),
    ([
        ('time_step', 1),
        ('dump_thermo', 1),
        ('run', 100),
        ('time_step', 0.2),
        ('dump_thermo', 5),
        ('run', 100),
        ('time_step', 0.4),
        ('dump_thermo', 20),
        ('run', 100)
    ], 125, 0.16),
    ([
        ('time_step', 1),
        ('dump_thermo', 1),
        ('run', 100),
        ('time_step', 0.2),  # remove the run with dump thermo
        ('run', 100),
        ('time_step', 0.4),
        ('dump_thermo', 20),
        ('run', 100)
    ], 105, 0.14),
])
def test_read_thermodynamic_data_multiple_run_blocks(tmpdir, keywords, rows_in_thermo, max_time):
    run = tmpdir.join('run.in')
    write_runfile(str(run), keywords)
    thermo = tmpdir.join('thermo.out')
    with open(thermo, 'w') as w:
        for i in range(rows_in_thermo):
            # Generate random thermo data in the style
            # of GPUMDv3.9+
            data = np.random.uniform(size=12)
            row = ' '.join([str(d) for d in data]) + '\n'
            w.write(row)

    df = read_thermodynamic_data(str(tmpdir))
    assert len(df) == rows_in_thermo
    assert np.isclose(df.time.iloc[-1], max_time)


@pytest.mark.parametrize('keywords, rows_in_thermo', [
    ([
        ('time_step', 1),
        ('dump_thermo', 1),
        ('run', 100),
    ], 100)
])
def test_read_thermodynamic_data_normalize_per_atom(tmpdir, keywords, rows_in_thermo):
    run = tmpdir.join('run.in')
    write_runfile(str(run), keywords)
    thermo = tmpdir.join('thermo.out')
    with open(thermo, 'w') as w:
        for i in range(rows_in_thermo):
            # Generate random thermo data in the style
            # of GPUMDv3.9+
            data = np.random.uniform(size=12)
            row = ' '.join([str(d) for d in data]) + '\n'
            w.write(row)

    # Write model.xyz file
    structure = bulk('C').repeat(3)
    Natoms = len(structure)
    model = tmpdir.join('model.xyz')
    write(str(model), structure)

    df_normalized = read_thermodynamic_data(str(tmpdir), normalize=True)
    df_non_normalized = read_thermodynamic_data(str(tmpdir), normalize=False)
    for col in ['volume', 'kinetic_energy', 'potential_energy']:
        ratio = df_non_normalized[col] / df_normalized[col]
        assert np.allclose(ratio, Natoms, atol=1e-6, rtol=0)


def test_read_thermodynamic_data_triclinic_volume_sign(tmpdir):
    """A strongly sheared triclinic cell should still yield a positive volume
    that matches the determinant of the cell matrix; regression test for a bug
    where the volume formula's cross term used the wrong cell component,
    which could flip the sign of the volume for large off-diagonal terms."""
    run = tmpdir.join('run.in')
    write_runfile(str(run), [
        ('time_step', 1),
        ('dump_thermo', 1),
        ('run', 1),
    ])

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

    df = read_thermodynamic_data(str(tmpdir))

    cell = np.array(row[9:]).reshape(3, 3)
    expected_volume = np.linalg.det(cell)
    assert expected_volume > 0
    assert np.isclose(df.volume.iloc[0], expected_volume)


@pytest.mark.parametrize('keywords,normalize,error,message', [
    ([
        ('dump_thermo', 1),
        ('run', 1)
    ], False, ValueError, 'Too many rows in `thermo.out` file (12) compared to'
        ' expectation based on `run.in` file (1).'),
    ([
        ('dump_thermo', 1),
        ('run', 1)
    ], True, FileNotFoundError, 'No `model.xyz` file found in '),
])
def test_read_thermodynamic_data_run_in_errors(tmpdir, keywords, normalize, error, message):
    run = tmpdir.join('run.in')
    write_runfile(str(run), keywords)

    # Create a thermo.out file with two rows.
    thermo = tmpdir.join('thermo.out')
    file = 'thermo_ortho_v3.9.out'
    with open(f'tests/example_files/{file}', 'r') as r:
        with open(thermo, 'w') as w:
            lines = r.readlines()
            w.writelines(lines)

    # Read
    if error is ValueError:
        with pytest.warns(UserWarning), pytest.raises(error) as e:
            read_thermodynamic_data(str(tmpdir), normalize=normalize)
    else:
        with pytest.raises(error) as e:
            read_thermodynamic_data(str(tmpdir), normalize=normalize)
    assert message in str(e)


@pytest.mark.parametrize('keywords,message', [
    ([
        ('dump_thermo', 1),
        ('run', 100)
    ], 'Number of rows in `thermo.out` file (12) does not match'
        ' expectation based on `run.in` file (100).'),
    ([
        ('dump_thermo', 1),
        ('run', 6),
        ('dump_thermo', 3),
        ('run', 100),
    ], 'Number of rows in `thermo.out` file (12) does not match'
        ' expectation based on `run.in` file (39).')
])
def test_read_thermodynamic_data_run_in_warnings(tmpdir, keywords, message):
    run = tmpdir.join('run.in')
    write_runfile(str(run), keywords)

    # Create a thermo.out file with two rows.
    thermo = tmpdir.join('thermo.out')
    file = 'thermo_ortho_v3.9.out'
    with open(f'tests/example_files/{file}', 'r') as r:
        with open(thermo, 'w') as w:
            lines = r.readlines()
            w.writelines(lines)

    # Read
    with pytest.warns(UserWarning) as record:
        read_thermodynamic_data(str(tmpdir))
    assert get_warning_messages(record) == [message]


def test_read_thermodynamic_data_no_run_in(tmpdir):
    """Error out in case run.in or thermo.out is not defined"""
    with pytest.raises(FileNotFoundError) as e:
        read_thermodynamic_data(str(tmpdir))
    assert 'No `run.in` file found in' in str(e)


def test_read_thermodynamic_data_no_thermo_out(tmpdir):
    """Error out in case thermo.out is undefined"""
    run = tmpdir.join('run.in')
    keywords = [
        ('time_step', 1.3),
        ('velocity', 1.5),
        ('dump_thermo', 2),
        ('dump_xyz', (3, 'movie.xyz')),
        ('run', 4),
        ('ensemble', ('nvt_ber', '10.0', '10.3', '100.1337')),
        (
            'fix_velocity',
            '10',
        ),  # Some keywords are not manually typecast; the fallback is string.
        ('plumed', ('plumed.dat', '1000', '0')),
    ]
    write_runfile(str(run), keywords)
    with pytest.raises(FileNotFoundError) as e:
        read_thermodynamic_data(str(tmpdir))
    assert 'No `thermo.out` file found in' in str(e)


@pytest.mark.parametrize('keywords,message', [
    ([
        ('run', 100)
    ], '`thermo.out` is empty')
])
def test_read_thermodynamic_data_no_dump_thermo_keyword(tmpdir, keywords, message):
    """Test that the thermodynamic reader will skip creating blocks
    in case of no dump_thermo keyword being present at all in the file.
    Actually this run would not produce a thermo.out file, but we
    create one for the purpose of this test to ensure that the
    function works even when the thermo.out file is empty.
    """
    run = tmpdir.join('run.in')
    write_runfile(str(run), keywords)

    # Create a thermo.out file with two rows.
    thermo = tmpdir.join('thermo.out')
    with open(thermo, 'w'):
        pass

    # Read
    with pytest.warns(UserWarning) as record:
        df = read_thermodynamic_data(str(tmpdir))
    assert len(df) == 0
    messages = get_warning_messages(record)
    assert len(messages) == 2  # np.loadtxt also raises a warning when a .txt is empty
    assert message == messages[1]
