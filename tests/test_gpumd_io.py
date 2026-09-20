import numpy as np
import pytest
from ase import Atoms
from ase.units import fs
from ase.build import bulk
from ase.io import read, write

from calorine.gpumd import (
    read_hac,
    read_kappa,
    read_mcmd,
    read_runfile,
    read_xyz,
    write_runfile,
    write_xyz,
)

from warning_utils import get_warning_messages


# --- read_kappa ---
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
