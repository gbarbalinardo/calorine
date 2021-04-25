from ase.io.trajectory import Trajectory
from matplotlib import pyplot as plt
import shutil
import subprocess
import numpy as np
from ase import Atoms, Atom
from ase.db import connect
from ase.io import read
from ase.build import make_supercell as ase_make_supercell
from ase.neighborlist import NeighborList
import itertools
import os
from ase.data import atomic_names, atomic_masses


submitfile_template = """#!/usr/bin/env bash
#SBATCH -A SNIC2019-3-479 -p hebbe
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 0-{hours}:00:00
#SBATCH -J {job_name}
#SBATCH -o /cephyr/users/freeriks/Hebbe/gpumd/mos2/{job_name}/logfile.out
#SBATCH -D /cephyr/users/freeriks/Hebbe/gpumd/mos2/{job_name}

module load intelcuda/2019a

/cephyr/users/freeriks/Hebbe/gpumd/GPUMD/src/gpumd < driver_input_file"""


def fill_in_submitfile_template(job_name, hours=7*24, **kwargs):
    assert hours <= 7*24, 'job time too long'
    submitfile = submitfile_template.format(hours=hours, job_name=job_name)
    return submitfile


def write_lines(lines, fname):
    with open(fname, 'w') as f:
        for l in lines:
            f.write(l + '\n')

def write_str(str, fname):
    with open(fname, 'w') as f:
        f.write(str)

runfile_template = """potential_definition type
potential /cephyr/users/freeriks/Hebbe/gpumd/GPUMD/potentials/rebo/MoS_Liang_2009.txt 0 1
neighbor        1
velocity        {temp}
time_step       {time_step}
dump_thermo     {dump_thermo}
dump_position   {dump_position}
# equilibration
ensemble        {equilibration_ensamble} {equilibration_ensamble_args}
run             {equilibration_steps}
# production
dump_thermo     {dump_thermo}
dump_position   {dump_position}
ensemble        {production_ensamble} {production_ensamble_args}
{method}        {method_args}
run             {production_steps}"""

def fill_in_runfile_template(temp=300, time_step=1, dump_thermo=10_000, dump_position=100_000,
                             equilibration_ensamble='npt_ber', equilibration_ensamble_args=None,
                             equilibration_steps=100_000,
                             production_ensamble='nvt_nhc', production_ensamble_args=None,
                             method='compute_hnemd', method_args=None,
                             production_steps=1_000_000, **kwargs):

    if equilibration_ensamble == 'npt_ber':
#        default_equilibraion_ensemble_args_dict = 
        if equilibration_ensamble_args is None:
            T_coup = 0.01
            P_coup = 0.001
            Px, Py, Pz = 0, 0, 0
        else:
            raise ValueError('Custom ensemble args not supported')

        equilibration_ensamble_args = f'{temp} {temp} {T_coup} {Px} {Py} {Pz} {P_coup}'
    elif equilibration_ensamble == 'nve':
        if not equilibration_ensamble_args is None:
            raise ValueError('nve must not have any args')
        equilibration_ensamble_args = ''
    elif equilibration_ensamble == 'nvt_nhc':
        if equilibration_ensamble_args is None:
            T_coup = 500
        else:
            raise ValueError('Custom ensemble args not supported')

        equilibration_ensamble_args = f'{temp} {temp} {T_coup}'
    else:
        raise ValueError('Custom ensemble not supported')


    if production_ensamble == 'nvt_nhc':
        if production_ensamble_args is None:
            T_coup = 500
        else:
            raise ValueError('Custom ensemble args not supported')

        production_ensamble_args = f'{temp} {temp} {T_coup}'
    else:
        raise ValueError('Custom ensemble not supported')

    if method == 'compute_hnemd':
        default_method_args = dict(output_interval=1000, Fe_x=0, Fe_y=0, Fe_z=0)
        if method_args is None:
            raise ValueError('Must provide driving force!')
        
        for k in default_method_args:
            if k in method_args:
                default_method_args[k] = method_args[k]
        method_args=''
        for k, v in default_method_args.items():
            method_args += str(v) + ' '

            
        method = method.ljust(15)

    else:
        raise ValueError('Custom method not supported')


    runfile = runfile_template.format(**locals())

    return runfile


def setup_xyz(dim, layer=6.1, prim=None, **kwargs):

    sc = make_cubic_supercell(dim, layer, prim)
    lines = create_xyz_lines(sc, triclinic=False)
    return lines

def write_xyz(fname, atoms):
    with open(fname, 'w') as xyzin:
        for l in create_xyz_lines(atoms):
            xyzin.writelines(l + '\n')


def setup_gpumd(jobname, atoms, njobs=10, **kwargs):
    print(f'Current dir: {os.path.abspath(os.curdir)}')
    if os.path.isdir(jobname):
        raise ValueError(f'Directory {jobname} exist!')
    os.mkdir(jobname)
    os.chdir(jobname)

    with open('driver_input_file', 'w') as driver_file:
        driver_file.writelines([str(njobs) + '\n'])
        print('Creating xyz.in', flush=True)
        with open('xyz.in', 'w') as xyzin:
            for l in create_xyz_lines(atoms):
                xyzin.writelines(l + '\n')
        print('Creating run.in', flush=True)
        with open('run.in', 'w') as runin:
            runin.write(fill_in_runfile_template(**kwargs))
        print('Writing simulation directories', flush=True)
        for i in range(1, njobs + 1):
            subdirname = f'sim_{i}'
            driver_file.writelines(['./' + subdirname + '\n'])
            os.mkdir(subdirname)
            os.chdir(subdirname)
            shutil.copyfile('../xyz.in', 'xyz.in')
            shutil.copyfile('../run.in', 'run.in')
            os.chdir('..')

    print('Creating submitfile')
    with open('submitfile', 'w') as f:
        f.write(fill_in_submitfile_template(jobname, **kwargs))

    os.chdir('..')
    print(f'Current dir: {os.path.abspath(os.curdir)}')
    print('Copying files', flush=True)
    subprocess.run(f'scp -r /home/fredrik/tmds-hetero-structures/gpumd/{jobname} hebbe:/cephyr/users/freeriks/Hebbe/gpumd/mos2/', shell=True)
    print('Submitting job', flush=True)
    subprocess.run(['ssh','hebbe','sbatch',f'/cephyr/users/freeriks/Hebbe/gpumd/mos2/{jobname}/submitfile'])



def get_kappa(path):
    kappas = []
    for d in [d for d in os.scandir(path) if d.is_dir()]:
        try:
            print(f'Reading dir {d}')
            p = os.path.join(d, 'kappa.out')
            print(f' Reading {p}...')
            k = np.loadtxt(p)
            print('  Success!')
            if kappas and k.shape[0] < kappas[-1].shape[0]:
                print('    Skipping partial kappa!')
            elif kappas and k.shape[0] > kappas[-1].shape[0]:
                assert len(kappas) == 1
                print(f'    Removing partial kappa and adding full! {k.shape} {kappas[-1].shape}')
                kappas[0] = k
            else:
                print('    Adding kappa!')
                kappas.append(k)

        except OSError:
            print('  Fail! No kappa.out found!')
            continue

    kappas = np.array(kappas)
    print(k.shape, kappas.shape)

    kx = kappas[:, :, 0] + kappas[:, :, 1]
    kx_mean = np.mean(kx, axis=0)
    kx_std = np.std(kx, axis=0)
    
    ky = kappas[:, :, 2] + kappas[:, :, 3]
    ky_mean = np.mean(ky, axis=0)
    ky_std = np.std(ky, axis=0)

    kz = kappas[:, :, 4]
    kz_mean = np.mean(kz, axis=0)
    kz_std = np.std(kz, axis=0)

    mean = np.array([kx_mean, ky_mean, kz_mean])
    std = np.array([kx_std, ky_std, kz_std]) / np.sqrt(len(kappas))

    return kx, ky, kz, mean, std


def make_cubic_supercell(dim, prim):
    P = np.array([[1, 0, 0], [1, 2, 0], [0, 0, 1]])
    P = np.array(dim)[:, None] * P
    return make_supercell(P, prim)



def make_supercell(dim, prim):
    if type(dim) is int:
        P = np.eye(3) * dim
    else:
        dim = np.array(dim)
        if len(dim.shape) == 1:
            P = np.diag(dim)
        elif len(dim.shape) == 2:
            P = dim
    supercell = ase_make_supercell(prim, P)
    return supercell


def _read_movie_raw(fname): 
    
    print(f'Reading {fname}')

    with open(fname, 'r') as f: 
        N = int(f.readline()) 
    
    print(f'Number of atoms: {N}')


    i = 0
    with open(fname, 'r') as f: 
        while True:
            n = f.readline()
            if n == '':
                break
            n = int(n)
            assert n == N
            raw = np.loadtxt(f, skiprows=1, max_rows=N)
            yield raw
            i += 1
#            print(f'\rNumber of snapshots read: {i}', end='', flush=True)


def read_movie(fname='movie.xyz'):
    raw = _read_movie_raw(fname)
    atoms = Atoms(cell=np.eye(3), pbc=False)
    traj = []
    int_to_sym = {0:'Mo', 1:'S'}
    print('Constructing traj. This might take a while...', flush=True)
    for i, snap in enumerate(raw):
        #print(f'{i}', end='\r', flush=True)
        atoms_tmp = atoms.copy()
        for atom in snap:
            atoms_tmp.append(Atom(int_to_sym[int(atom[0])], position=atom[1:]))
        traj.append(atoms_tmp)
    return traj

def create_xyz_lines(atoms, nlistsize=None, cutoff=12, type_dict={'Mo':0, 'S':1}):
    if nlistsize is None:
        nl = NeighborList([cutoff/2]*len(atoms), skin=2, bothways=True)
        nl.update(atoms)
        nlistsize = 0
        for atom in atoms:
            nlistsize = max(nlistsize, len(nl.get_neighbors(atom.index)[0]))
        nlistsize *= 2
        nlistsize = min(1024, nlistsize)

    triclinic = not atoms.cell.orthorhombic

    xyz = []
    xyz.append(f'{len(atoms)} {nlistsize} {cutoff} {int(triclinic)} 0 0')
    l = ""
    l += '{} {} {}'.format(*atoms.pbc.astype(int))
    if triclinic:
        l += (' {}'*9).format(*atoms.cell.array.flatten())
    else:
        l += (' {}'*3).format(*atoms.cell.array.diagonal())
    xyz.append(l)
    for symbol, t in type_dict.items(): 
        for atom in atoms: 
            if atom.symbol == symbol: 
                xyz.append('{} {} {} {} {}'.format(t, *atom.position, atom.mass)) 
    return xyz


def read_thermo(fname='thermo.out'):
    """T K U Px Py Pz ax ay az bx by bz cx cy cz"""
    raw = np.loadtxt(fname)
    return raw

def read_kappa(fname='kappa.out'):
    """Kxin Kxout Kyin Kyout Kztot"""
    raw = np.loadtxt(fname)
    return raw

def plot_kappa(path, cutoff=0):
    kappa = get_kappa(path)
    fig, axes = plt.subplots(2, 3)
    for i, direction in enumerate('xyz'):
        tmp = kappa[i][:, cutoff:].flatten()
        m, s = tmp.mean(), tmp.std()/len(tmp)**0.5
        axes[0, i].plot(kappa[i].T, 'grey')
        axes[0, i].plot(kappa[3][i].T, 'red')
        axes[0, i].axhline(m, c='k')
        axes[0, i].axhline(m + s, c='k')
        axes[0, i].axhline(m - s, c='k')
        axes[0, i].set_ylabel(f'Kappa {direction}')
        axes[1, i].hist(tmp, bins=100, histtype='step')
    fig.tight_layout()
    return fig

def plot_thermo(thermo):

    fig, axes = plt.subplots(3,3)
    labels = ['Temperature', 'Kinetic energy', 'Potential energy', 'Px', 'Py', 'Pz', 'Lx', 'Ly', 'Lz']
    for data, ax, label in zip(thermo.T, axes.flat, labels):
        ax.plot(data)
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.show()
    return fig, axes


def get_dos(fname):
    raw = np.loadtxt(fname)
    freq = raw[:, 0]
    dos = raw[:, 1:].T

    return freq, dos

def plot_dos(freq, dos):
    fig, ax = plt.subplots(1)
    for d, label in zip(dos, 'xyz'):
        ax.plot(freq / (2 * np.pi), d, label=label)
    ax.set_ylabel('Density of states')
    ax.set_xlabel('Frequency (THz)')
    ax.legend()
    fig.tight_layout()
    fig.show()
    return fig


def read_velocity(fname, N):
    """Kxin Kxout Kyin Kyout Kztot"""
    with open(fname) as f:
        while True:
            velocity = np.loadtxt(f, max_rows=N)
            if len(velocity) == 0:
                break
            yield velocity



def guess_atom(mass, return_type='symbol'):
    number = np.argmin(np.abs(atomic_masses - mass))
    if return_type == 'symbol':
        symbol = atomic_names[i]
        return symbol
    elif return_type == 'number':
        return number
    elif return_type == 'atom':
        atom = Atom(number, mass)
        return atom
    raise ValueError("return_type kw must be 'symbol', 'number' or 'atom'")


def read_xyz(fname, element_map='guess'):
    if element_map == 'guess':
        get_atom = lambda n, m: guess_atom(m, return_type='atom')
    elif element_map is None:
        get_atom = lambda n, m: Atom(symbol=n, mass=m)
    else:
        get_atom = lambda n, m: Atom(symbol=element_map[n], mass=m)

    atoms = Atoms()
    velocities = []
    with open(fname) as f:
        N = int(np.fromstring(f.readline(), dtype=float, sep=' ')[0])
        cell = np.fromstring(f.readline(), dtype=float, sep=' ')
        atoms.pbc = cell[:3].astype(int)
        if len(cell) == 6:
            cell = cell[3:]
        elif len(cell) == 12:
            cell = cell[3:].reshape((3,3))
        atoms.cell = cell
        for i in range(N):
            line = np.fromstring(f.readline(), dtype=float, sep=' ')
            number = int(line[0])
            position = line[1:4]
            mass = line[4]
            if len(line) == 7:
                velocity = line[5:]
                velocities.append(velocity)
            atom = get_atom(number, mass)
            atom.position = position
            atoms.append(atom)
    if velocities:
        atoms.set_velocities(velocities)
    return atoms


def write_gpumd_traj(fname, path):
    print(f'Reading in {path}')
    ideal = read_xyz(os.path.join(path, 'xyz.in'), element_map='guess')
    print(ideal)
    traj = Trajectory(fname, mode='w')
    pos_iter = _read_movie_raw(os.path.join(path, 'movie.xyz'))
    vel_iter = read_velocity(os.path.join(path, 'velocity.out'), len(ideal))

    for n, (pos, vel) in enumerate(zip(pos_iter, vel_iter), start=1):
        atoms = Atoms(cell=ideal.cell, pbc=True,
                      positions=pos[:, 1:],
                      numbers=pos[:, 0])
        atoms.set_velocities(vel)
        traj.write(atoms)
        print(f'{n} snapshots converted', end='\r', flush=True)
    print('Done!')



def analyze_single_simulation(path):
    data = {}
    try:
        kappa = read_kappa(os.path.join(path, 'kappa.out'))
        data['Kx'] = kappa[:, 0] + kappa[:, 1]
        data['Ky'] = kappa[:, 2] + kappa[:, 3]
        data['Kz'] = kappa[:, 4]
    except OSError:
        print('Could not find kappa.out')
        pass
    
    thermo = read_thermo(os.path.join(path, 'thermo.out'))
    if thermo.shape[1] == 9:
        properties = "T K U Px Py Pz ax by cz"
    elif thermo.shape[1] == 15:
        properties = "T K U Px Py Pz ax xy xz bx by bz cx cy cz"
    else:
        raise Exception('thermo.out has too many columns')
    for p, t in zip(properties.split(), thermo.T):
        data[p] = t
    return data


def analyze_multiple_simulations(path):
    import pandas
    with open(os.path.join(path, 'driver_input_file')) as f:
        n_runs = int(f.readline())
    simulations = []
    for i in range(n_runs):
        try:
            d = analyze_single_simulation(os.path.join(path, f'sim_{i}'))
        except OSError:
            print('Could not find simulation')
            continue
        simulations.append(d)
    
    data = {}
    for k in simulations[0].keys():
        data[k] = np.stack([sim[k] for sim in simulations if sim[k].shape == simulations[0][k].shape])
    return data

def plot_mutiple_simulations(path):
    data = analyze_multiple_simulations(path)
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(15,10))
    propmap = {'T':'Temperature', 'K':'Kinetic Energy', 'U':'Potential Energy', 'Px':'Pressure X',
               'Py':'Pressure Y', 'Pz':'Pressure Z', 'ax':'Cell X', 'by':'Cell Y', 'cz':'Cell Z',
               'Kx':'Thermal conductivity X', 'Ky':'Thermal conductivity Y',
               'Kz':'Thermal Conductivity Z'}
    for ax, prop in zip(axes.flat, [prop for prop in data.keys() if prop in propmap]):
        #ax.set_title(prop)
        ax.plot(data[prop].T, c='grey')
        ax.plot(data[prop].mean(axis=0), label=prop)
        ax.set_ylabel(propmap[prop])
        ax.legend()
    fig.tight_layout()
    fig.show()
    return fig


def get_ideal_structure(temperature: float) -> Atoms:
    """Returns the ideal primitive structure rescaled to the lattice
    parameters at the specified temperature."""

    path = os.path.join(os.path.dirname(__file__),
                        '../../structure_generation/structures')

    # temperature dependence of lattice constants
    # coefficients from lammps_simulations/bulk/thermal_expansion/analyze_thermal_expansion.ipynb
    T_ref = 300
    a_ref = 3.1773479202
    c_ref = 12.252776133
    a_coeffs = np.array([1.0, 4.28231236e-06, 3.19668283e-09])
    c_coeffs = np.array([1.0, 1.83991187e-05, -6.70841481e-09])
    a_fit = np.poly1d(list(reversed(a_ref * a_coeffs)))
    c_fit = np.poly1d(list(reversed(c_ref * c_coeffs)))

    # rescale primitive structure
    prim = read(os.path.join(path, 'bulk_prim_hex_relaxed.extxyz'))
    a0 = np.linalg.norm(prim.cell[0])
    c0 = np.linalg.norm(prim.cell[2])
    scale_a = a_fit(temperature - T_ref) / a0
    scale_c = c_fit(temperature - T_ref) / c0
    cell = prim.get_cell()
    cell[0] *= scale_a
    cell[1] *= scale_a
    cell[2] *= scale_c
    prim.set_cell(cell, scale_atoms=True)

    return prim


def get_stack_structure(temperature: float, model: str) -> Atoms:
    """Returns the ideal primitive structure rescaled to the lattice
    parameters at the specified temperature."""

    # temperature dependence of lattice constants
    if model == 'stack-1':
        # coefficients from lammps_simulations/stack-1/thermal_expansion/analyze_thermal_expansion.ipynb
        T_ref = 300
        Lx_ref = 58.483439542730295
        Ly_ref = 50.64774953052164
        Lz_ref = 63.29268547391787
        Lx_coeffs = np.array([1.0, 5.30703904e-06, 4.17382252e-09])
        Ly_coeffs = np.array([1.0, 5.26878063e-06, 4.07848510e-09])
        Lz_coeffs = np.array([1.0, 1.90775845e-05, 3.48599040e-09])
        Lx_fit = np.poly1d(list(reversed(Lx_ref * Lx_coeffs)))
        Ly_fit = np.poly1d(list(reversed(Ly_ref * Ly_coeffs)))
        Lz_fit = np.poly1d(list(reversed(Lz_ref * Lz_coeffs)))
        path = os.path.join(os.path.dirname(__file__), '../../structure_generation/structures')
        conf = read(os.path.join(path, 'stack_prim_hex_relaxed.extxyz'))
    elif model.startswith('magic-angle-prlindex'):
        prl_index = int(model.split('prlindex-')[-1])
        # coefficients from lammps_simulations/magic-angle-prlindex-<prlindex>/analyze_thermal_expansion.ipynb
        T_ref = 300
        if prl_index == 0:
            Lx_ref = 38.12732683716284
            Ly_ref = 33.01960601198801
            Lz_ref = 49.08720549050949
            Lx_coeffs = np.array([1.0, 4.23933809e-06, 3.70658753e-09])
            Ly_coeffs = np.array([1.0, 4.19167451e-06, 3.58601508e-09])
            Lz_coeffs = np.array([1.0, 1.84674735e-05, -1.26396159e-08])
        elif prl_index == 1:
            Lx_ref = 42.02186823676323
            Ly_ref = 36.392366753246755
            Lz_ref = 50.6984535054945
            Lx_coeffs = np.array([1.0, 4.36490164e-06, 3.91870009e-09])
            Ly_coeffs = np.array([1.0, 4.28616155e-06, 4.02432035e-09])
            Lz_coeffs = np.array([1.0, 2.00317452e-05, -9.80069261e-10])
        elif prl_index == 2:
            Lx_ref = 41.53873522777223
            Ly_ref = 35.97408993006993
            Lz_ref = 50.62606905194805
            Lx_coeffs = np.array([1.0, 4.36833456e-06, 3.72508831e-09])
            Ly_coeffs = np.array([1.0, 4.25526457e-06, 4.55145987e-09])
            Lz_coeffs = np.array([1.0, 1.92423054e-05, 8.58211034e-09])
        elif prl_index == 3:
            Lx_ref = 38.646175909090914
            Ly_ref = 33.46666546153847
            Lz_ref = 50.56102284815185
            Lx_coeffs = np.array([1.0, 4.30178328e-06, 3.43130392e-09])
            Ly_coeffs = np.array([1.0, 4.24836604e-06, 4.33106302e-09])
            Lz_coeffs = np.array([1.0, 1.79634802e-05, 6.98148682e-10])
        elif prl_index == 4:
            Lx_ref = 49.62180437485971
            Ly_ref = 42.97117242199776
            Lz_ref = 50.489526881032546
            Lx_coeffs = np.array([1.0, 4.2124930e-06, 3.5757363e-09])
            Ly_coeffs = np.array([1.0, 4.41378761e-06, 4.85467608e-09])
            Lz_coeffs = np.array([1.0, 1.67297036e-05, 3.49000881e-09])
        elif prl_index == 5:
            Lx_ref = 60.607891756756764
            Ly_ref = 52.48631566554054
            Lz_ref = 50.43150226013513
            Lx_coeffs = np.array([1.0, 4.37881436e-06, 3.15157476e-09])
            Ly_coeffs = np.array([1.0, 4.30653123e-06, 4.66898807e-09])
            Lz_coeffs = np.array([1.0, 1.69619903e-05, 1.27867813e-08])
        elif prl_index == 6:
            Lx_ref = 71.59792212287712
            Ly_ref = 62.00571906693307
            Lz_ref = 50.39713477922078
            Lx_coeffs = np.array([1.0, 4.36185301e-06, 4.06006242e-09])
            Ly_coeffs = np.array([1.0, 4.35493347e-06, 4.14834211e-09])
            Lz_coeffs = np.array([1.0, 1.60855837e-05, 2.86151012e-09])
        elif prl_index == 7:
            Lx_ref = 41.29612127872129
            Ly_ref = 35.76430935564435
            Lz_ref = 50.363296228771226
            Lx_coeffs = np.array([1.0, 4.33653284e-06, 4.38747485e-09])
            Ly_coeffs = np.array([1.0, 4.32234949e-06, 3.69979926e-09])
            Lz_coeffs = np.array([1.0, 1.60497737e-05, 8.50738586e-09])
        elif prl_index == 8:
            Lx_ref = 46.795267391608384
            Ly_ref = 40.52635997602397
            Lz_ref = 50.31975506293706
            Lx_coeffs = np.array([1.0, 4.32442346e-06, 3.87421429e-09])
            Ly_coeffs = np.array([1.0, 4.35774306e-06, 3.98564558e-09])
            Lz_coeffs = np.array([1.0, 1.61877229e-05, 9.52482173e-09])
        elif prl_index == 9:
            Lx_ref = 52.294775668331674
            Ly_ref = 45.28863673126873
            Lz_ref = 50.26065363036963
            Lx_coeffs = np.array([1.0, 4.33227557e-06, 3.86272603e-09])
            Ly_coeffs = np.array([1.0, 4.33488124e-06, 3.82523039e-09])
            Lz_coeffs = np.array([1.0, 1.53089133e-05, 1.02397493e-08])
        elif prl_index == 10:
            Lx_ref = 57.795099151696604
            Ly_ref = 50.0529693013972
            Lz_ref = 50.26944067065869
            Lx_coeffs = np.array([1.0, 4.38697229e-06, 3.70055130e-09])
            Ly_coeffs = np.array([1.0, 4.44071929e-06, 3.58648381e-09])
            Lz_coeffs = np.array([1.0, 1.43979799e-05, 1.31470186e-09])
        elif prl_index == 11:
            Lx_ref = 63.29602135880398
            Ly_ref = 54.81630247840531
            Lz_ref = 50.22658564784053
            Lx_coeffs = np.array([1.0, 4.41548695e-06, 3.65758325e-09])
            Ly_coeffs = np.array([1.0, 4.40935247e-06, 3.86636752e-09])
            Lz_coeffs = np.array([1.0, 1.42436876e-05, -1.16859826e-08])
        elif prl_index == 12:
            Lx_ref = 68.7976365116279
            Ly_ref = 59.58014569767441
            Lz_ref = 50.14339807973421
            Lx_coeffs = np.array([1.0, 4.39919183e-06, 3.58571335e-09])
            Ly_coeffs = np.array([1.0, 4.44384061e-06, 3.86642701e-09])
            Lz_coeffs = np.array([1.0, 1.38302400e-05, -2.46622214e-09])
        elif prl_index == 13:
            Lx_ref = 74.29588543521595
            Ly_ref = 64.34392613953489
            Lz_ref = 50.09253188372093
            Lx_coeffs = np.array([1.0, 4.42973405e-06, 4.81175427e-09])
            Ly_coeffs = np.array([1.0, 4.41981791e-06, 4.26526664e-09])
            Lz_coeffs = np.array([1.0, 1.63435645e-05, 2.67210780e-10])
        elif prl_index == 14:
            Lx_ref = 79.80049388372093
            Ly_ref = 69.10895937873755
            Lz_ref = 50.02582824916943
            Lx_coeffs = np.array([1.0, 4.40291727e-06, 3.60071060e-09])
            Ly_coeffs = np.array([1.0, 4.45674576e-06, 3.56082322e-09])
            Lz_coeffs = np.array([1.0, 1.60898572e-05, -6.94393581e-09])
        elif prl_index == 15:
            Lx_ref = 85.29977613289037
            Ly_ref = 73.8720703089701
            Lz_ref = 50.00000905315615
            Lx_coeffs = np.array([1.0, 4.39764484e-06, 4.93409617e-09])
            Ly_coeffs = np.array([1.0, 4.38629060e-06, 4.69699399e-09])
            Lz_coeffs = np.array([1.0, 1.71178204e-05, -2.97426542e-08])
        elif prl_index == 16:
            Lx_ref = 90.80194974086378
            Ly_ref = 78.6382610398671
            Lz_ref = 49.90306195681063
            Lx_coeffs = np.array([1.0, 4.38426747e-06, 4.41275284e-09])
            Ly_coeffs = np.array([1.0, 4.39594536e-06, 4.09039867e-09])
            Lz_coeffs = np.array([1.0, 1.86380005e-05, -1.00125406e-08])
        elif prl_index == 17:
            Lx_ref = 96.30832633222592
            Ly_ref = 83.4041478870432
            Lz_ref = 49.8366047807309
            Lx_coeffs = np.array([1.0, 4.3279241e-06, 3.2455475e-09])
            Ly_coeffs = np.array([1.0, 4.33701788e-06, 3.69227047e-09])
            Lz_coeffs = np.array([1.0, 1.95186194e-05, -1.90302417e-11])
        elif prl_index == 18:
            Lx_ref = 101.8105393034826
            Ly_ref = 88.17064709452737
            Lz_ref = 49.79092207960199
            Lx_coeffs = np.array([1.0, 4.35252677e-06, 3.63314454e-09])
            Ly_coeffs = np.array([1.0, 4.36524816e-06, 3.56562169e-09])
            Lz_coeffs = np.array([1.0, 1.51765195e-05, -2.45166858e-08])
        elif prl_index == 19:
            Lx_ref = 107.31319569430569
            Ly_ref = 92.93473266933066
            Lz_ref = 49.66277407292708
            Lx_coeffs = np.array([1.0, 4.30830637e-06, 3.66851322e-09])
            Ly_coeffs = np.array([1.0, 4.29471727e-06, 4.09593760e-09])
            Lz_coeffs = np.array([1.0, 1.73336549e-05, 6.33757042e-09])
        elif prl_index == 20:
            Lx_ref = 112.81692884115886
            Ly_ref = 97.70222747752248
            Lz_ref = 49.61208894105894
            Lx_coeffs = np.array([1.0, 4.29338357e-06, 3.32215197e-09])
            Ly_coeffs = np.array([1.0, 4.28459958e-06, 3.37205486e-09])
            Lz_coeffs = np.array([1.0, 1.73254153e-05, 1.15597839e-08])
        elif prl_index == 25:
            Lx_ref = 140.33050426786608
            Ly_ref = 121.52981623688156
            Lz_ref = 49.47784651324338
            Lx_coeffs = np.array([1.0, 4.38763337e-06, 4.03966550e-09])
            Ly_coeffs = np.array([1.0, 4.38417781e-06, 3.98317330e-09])
            Lz_coeffs = np.array([1.0, 1.64591982e-05, 5.94928003e-09])
        elif prl_index == 30:
            Lx_ref = 167.84383020489753
            Ly_ref = 145.35745659670167
            Lz_ref = 49.39985273213394
            Lx_coeffs = np.array([1.0, 4.29742345e-06, 3.61710941e-09])
            Ly_coeffs = np.array([1.0, 4.31081069e-06, 3.56918275e-09])
            Lz_coeffs = np.array([1.0, 1.60453651e-05, 8.53837614e-09])
        elif prl_index == 35:
            Lx_ref = 195.35877939030487
            Ly_ref = 169.18574210394803
            Lz_ref = 49.342164594202906
            Lx_coeffs = np.array([1.0, 4.30818447e-06, 3.90946741e-09])
            Ly_coeffs = np.array([1.0, 4.30355342e-06, 3.86682319e-09])
            Lz_coeffs = np.array([1.0, 1.60341497e-05, 7.18466858e-09])
        elif prl_index == 40:
            Lx_ref = 222.87436770229772
            Ly_ref = 193.0158127672328
            Lz_ref = 49.29607863236764
            Lx_coeffs = np.array([1.0, 4.30383176e-06, 3.91247326e-09])
            Ly_coeffs = np.array([1.0, 4.29600815e-06, 3.72341302e-09])
            Lz_coeffs = np.array([1.0, 1.60381979e-05, 5.98464902e-09])
        elif prl_index == 50:
            Lx_ref = 277.9057883028286
            Ly_ref = 240.67353916805325
            Lz_ref = 49.25089373876872
            Lx_coeffs = np.array([1.0, 4.24126555e-06, 3.61533434e-09])
            Ly_coeffs = np.array([1.0, 4.27370758e-06, 3.74129295e-09])
            Lz_coeffs = np.array([1.0, 1.44606489e-05, 8.77597851e-09])
        elif prl_index == 60:
            Lx_ref = 332.9390860066556
            Ly_ref = 288.33348479201334
            Lz_ref = 49.21634011480865
            Lx_coeffs = np.array([1.0, 4.30168615e-06, 3.86948832e-09])
            Ly_coeffs = np.array([1.0, 4.30776363e-06, 3.91696889e-09])
            Lz_coeffs = np.array([1.0, 1.35161799e-05, 7.48367563e-09])
        else:
            raise ValueError(f'Unknown model: {model}')
        Lx_fit = np.poly1d(list(reversed(Lx_ref * Lx_coeffs)))
        Ly_fit = np.poly1d(list(reversed(Ly_ref * Ly_coeffs)))
        Lz_fit = np.poly1d(list(reversed(Lz_ref * Lz_coeffs)))
        path = os.path.join(os.path.dirname(__file__), '../../structure_generation/magic_angles/magic_layers_supercells.db')
        db = connect(path)
        conf = db.get(prl_index=prl_index).toatoms()
    else:
        raise ValueError(f'Unknown model: {model}')

    # rescale primitive structure
    Lx0 = conf.cell[0][0]
    Ly0 = conf.cell[1][1]
    Lz0 = conf.cell[2][2]
    scale_Lx = Lx_fit(temperature - T_ref) / Lx0
    scale_Ly = Ly_fit(temperature - T_ref) / Ly0
    scale_Lz = Lz_fit(temperature - T_ref) / Lz0
    cell = conf.get_cell()
    cell[0] *= scale_Lx
    cell[1] *= scale_Ly
    cell[2] *= scale_Lz
    conf.set_cell(cell, scale_atoms=True)

    return conf


if __name__ == '__main__':
    print('ideal structure')
    get_ideal_structure(300)
    print('')

    print('stack-1')
    get_stack_structure(300, model='stack-1')
    print('')

    for k in range(6):
        print(k)
        get_stack_structure(300, model=f'magic-angle-prlindex-{k}')
        print('')
