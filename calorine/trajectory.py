import os
import numpy as np
from ase.io.trajectory import Trajectory
from ase.io.extxyz import iread_xyz
from ase.calculators.singlepoint import SinglePointCalculator


def _generator_vf(fname, n_atoms):
    """
    Generator for velocity and force data from GPUMD
    """
    with open(fname) as f:
        while True:
            velocity = np.loadtxt(f, max_rows=n_atoms, dtype=float)
            if len(velocity) == 0:
                break
            yield velocity


def convert_gpumd_run_to_traj(dirname, traj_fname, include_velocities=False, include_forces=False):
    """
    Convert a gpumd trajectory (movie.xyz, velocity.out, force.out) to an ASE Trajectory file

    * dirname is gpumd run directory
    * traj_fname is output trajectory filename

    Example:

    dirname = '/home/erik/Dropbox/cubic_size6_T100'
    traj_fname = 'ase_trajs/traj_T100.traj'
    convert_gpumd_run_to_traj(dirname, traj_fname, include_velocities=True)
    """

    # setup trajectory file
    traj = Trajectory(traj_fname, mode='w')

    # filenames
    fname_xyz = os.path.join(dirname, 'movie.xyz')
    fname_v = os.path.join(dirname, 'velocity.out')
    fname_f = os.path.join(dirname, 'force.out')
    if not os.path.isfile(fname_xyz):
        raise ValueError(f'{fname_xyz} does not exists')


    # read first line to get number of atoms
    fobj = open(fname_xyz, 'r')
    n_atoms = int(fobj.readline())
    print('natoms', n_atoms)
    fobj.seek(0)

    # setup generators
    indices = slice(None, None, 1)
    gen_xyz = iread_xyz(fobj, indices=indices)
    gen_v = _generator_vf(fname_v, n_atoms)
    gen_f = _generator_vf(fname_f, n_atoms)

    # loop over all snapshots
    snapshot_index = 0
    while True:
        if snapshot_index % 100 == 0:
            print('  snapshot', snapshot_index)

        # get xyz
        try:
            atoms = next(gen_xyz)
        except Exception as e:
            #print(e)
            break
        assert len(atoms) == n_atoms

        # get velocities
        if include_velocities:
            v = next(gen_v)
            assert v.shape == (n_atoms, 3)
            atoms.set_velocities(v)

        # get forces
        if include_forces:
            f = next(gen_f)
            assert f.shape == (n_atoms, 3)
            calc = SinglePointCalculator(atoms, forces=f)
            atoms.calc = calc
            

        # finalize and write
        snapshot_index += 1
        traj.write(atoms)

    fobj.close()
    print(f'Converted trajectory of length {snapshot_index}')


dirname = '/home/erik/Dropbox/cubic_size6_T100'
traj_fname = 'test.traj'
convert_gpumd_run_to_traj(dirname, traj_fname, include_velocities=True, include_forces=True)
