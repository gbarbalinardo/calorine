import getpass
import imp
import os
import socket
from glob import glob
from typing import Dict, Tuple

import numpy as np
from ase import Atom, Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import atomic_masses
from ase.db import connect
from ase.db.row import AtomsRow
from pandas import DataFrame


def read_settings(filename: str) -> dict:
    """Returns the settings from a configuration file as a dictionary.

    Parameters
    ----------
    filename
        input file name
    """
    settings = {}
    if filename.endswith('config'):
        mod = imp.load_source('mod', filename)
        for attr in dir(mod):
            if attr.startswith('_'):
                continue
            settings[attr] = getattr(mod, attr)
    elif filename.endswith('run.in'):
        with open(filename) as f:
            for line in f.readlines():
                flds = line.split()
                if len(flds) == 0:
                    continue
                if flds[0] == 'compute_hnemd':
                    settings['dump_hnemd'] = int(flds[1])
                    settings['Fe_x'] = float(flds[2])
                    settings['Fe_y'] = float(flds[3])
                    settings['Fe_z'] = float(flds[4])
                elif flds[0] == 'compute_hac':
                    settings['sampling_interval'] = int(flds[1])
                    settings['correlation_steps'] = int(flds[2])
                    settings['output_interval'] = int(flds[3])
                elif flds[0] == 'ensemble':
                    settings['ensemble'] = flds[1]
                    if settings['ensemble'].startswith('nvt'):
                        settings['temperature'] = float(flds[2])
                        settings['temperature_final'] = float(flds[3])
                        settings['thermostat_coupling'] = float(flds[4])
                    elif settings['ensemble'].startswith('npt'):
                        settings['temperature'] = float(flds[2])
                        settings['temperature_final'] = float(flds[3])
                        settings['thermostat_coupling'] = float(flds[4])
                        settings['pressure_x'] = float(flds[5])
                        settings['pressure_y'] = float(flds[6])
                        settings['pressure_z'] = float(flds[7])
                        settings['pressure_coupling'] = float(flds[8])
                    elif settings['ensemble'].startswith('heat'):
                        settings['temperature'] = float(flds[2])
                        settings['thermostat_coupling'] = float(flds[3])
                        settings['delta_temperature'] = float(flds[4])
                        settings['label_source'] = flds[5]
                        settings['label_sink'] = flds[6]
                elif flds[0] == 'time_step':
                    settings['time_step'] = float(flds[1])
                elif flds[0] == 'dump_thermo':
                    settings['dump_thermo'] = int(flds[1])
                elif flds[0] == 'dump_position':
                    settings['neighbor'] = int(flds[1])
                elif flds[0] == 'neighbor':
                    settings['dump_position'] = int(flds[1])
                elif flds[0] == 'velocity':
                    settings['velocity'] = float(flds[1])
                elif flds[0] == 'run':
                    settings['run'] = int(flds[1])
                elif flds[0] == 'potential':
                    settings[flds[0]] = ' '.join(flds[1:])
                    potential_filename = flds[1]
                    if 'fcp.txt' in potential_filename:
                        try:
                            with open(os.path.join(os.path.dirname(filename),
                                                   os.path.basename(potential_filename)),
                                      'r') as f:
                                settings['fcp_order'] = int(f.readlines()[1].split()[0])
                        except IOError:
                            pass
                else:
                    settings[flds[0]] = ' '.join(flds[1:])
    else:
        raise ValueError(f'Unknown configuration file format for {filename}')
    return settings


def read_structure(filename: str) -> Atoms:
    """Reads the structure from a file in ``xyz.in`` format from GPUMD and
    returns the structure as an ASE Atoms object.
    See https://gpumd.zheyongfan.org/index.php/The_xyz.in_input_file
    for a description of the file format.

    Parameters
    ----------
    filename
        input file name

    """
    structure = Atoms()
    velocities = []
    with open(filename, 'r') as f:

        natoms = 0
        for k, line in enumerate(f, start=1):

            flds = np.fromstring(line, dtype=float, sep=' ')

            if k == 1:
                # 1st line:
                # N M cutoff 0 has_velocity number_of_grouping_methods
                # M = maximum number of neighbors
                if len(flds) != 6:
                    raise ValueError(f'Line {k} does not comply with format definition:\n{line}')
                natoms = flds[0].astype(int)

            elif k == 2:
                # 2nd line:
                structure.pbc = flds[:3].astype(int)
                if len(flds) == 6:
                    # Format A: pbc_x pbc_y pbc_z L_x L_y L_z
                    cell = flds[3:]
                elif len(flds) == 12:
                    # Format B: pbc_a pbc_b pbc_c a_x a_y a_z b_x b_y b_z c_x c_y c_z
                    cell = flds[3:].reshape((3, 3))
                else:
                    raise ValueError(f'Line {k} does not comply with format definition:\n{line}')
                structure.set_cell(cell)

            else:
                # remaining lines
                # t0 x0 y0 z0 m0 [vx0] [vy0] [vz0] [group0_0] [group1_0] [group2_0]...
                # t0: internal type
                if len(flds) < 5:
                    raise ValueError(f'Line {k} does not comply with format definition:\n{line}')
                position = flds[1:4]
                mass = flds[4]
                number = np.argmin(np.abs(atomic_masses - mass))
                if len(flds) >= 8:
                    velocity = flds[5:8]
                    velocities.append(velocity)
                atom = Atom(symbol=number, mass=mass, position=position)
                structure.append(atom)

    if len(structure) != natoms:
        raise ValueError(f'The umber of atoms read ({len(structure)}) is inconsistent'
                         f' with the expected number of atoms ({natoms}).')

    if velocities:
        structure.set_velocities(velocities)

    return structure


def read_kappa(filename: str) -> DataFrame:
    """Parses a file in ``kappa.out`` format from GPUMD and returns the
    content as a data frame. More information concerning file format,
    content and units can be found at
    https://gpumd.zheyongfan.org/index.php/The_kappa.out_output_file.

    Parameters
    ----------
    filename
        input file name

    """
    data = np.loadtxt(filename)
    tags = 'kx_in kx_out ky_in ky_out kz_tot'.split()
    if len(data[0]) != len(tags):
        raise ValueError(f'Input file contains {len(data[0])} data columns.'
                         f' Expected {len(tags)} columns.')
    df = DataFrame(data=data, columns=tags)
    df['kx_tot'] = df.kx_in + df.kx_out
    df['ky_tot'] = df.ky_in + df.ky_out
    return df


def read_kappas(runpath: str,
                verbose: bool = False) -> Dict[str, DataFrame]:
    """Parses all ``kappa.out`` files located in subdirectories of
    ``runpath`` and returns them as a dictionary. The keys of the
    dictionary are the subdirectory names and the values are data
    frames.

    Parameters
    ----------
    runpath
        path to main directory
    verbose
        if True print information while parsing

    """
    if verbose:
        print(f'Reading from {runpath}')
    kappas = {}
    for fname in sorted(glob(os.path.join(runpath, '*/kappa.out'))):
        tag = os.path.dirname(fname).split('/')[-1]
        if verbose:
            print(fname, tag)
        kappas[tag] = read_kappa(fname)
    if verbose:
        print(f'Read {len(kappas)} kappa data sets.')
    return kappas


def read_hac(filename: str) -> DataFrame:
    """Parses a file in ``hac.out`` format from GPUMD and returns the
    content as a data frame. More information concerning file format,
    content and units can be found at
    https://gpumd.zheyongfan.org/index.php/The_hac.out_output_file.

    Parameters
    ----------
    filename
        input file name

    """
    data = np.loadtxt(filename)
    tags = 'time'
    tags += ' jin_jtot_x jout_jtot_x jin_jtot_y jout_jtot_y jtot_jtot_z'
    tags += ' kx_in kx_out ky_in ky_out kz_tot'
    tags = tags.split()
    if len(data[0]) != len(tags):
        raise ValueError(f'Input file contains {len(data[0])} data columns.'
                         f' Expected {len(tags)} columns.')
    df = DataFrame(data=data, columns=tags)
    df['kx_tot'] = df.kx_in + df.kx_out
    df['ky_tot'] = df.ky_in + df.ky_out
    # remove columns with less relevant data to save space
    for col in df:
        if 'jtot' in col or '_in' in col:
            del df[col]
    return df


def read_hacs(runpath: str,
              verbose: bool = False) -> Dict[str, DataFrame]:
    """Parses all ``hac.out`` files located in subdirectories of
    ``runpath`` and returns them as a dictionary. The keys of the
    dictionary are the subdirectory names and the values are data
    frames.

    Parameters
    ----------
    runpath
        path to main directory
    verbose
        if True print information while parsing

    """
    if verbose:
        print(f'Reading from {runpath}')
    hacs = {}
    for fname in sorted(glob(os.path.join(runpath, '*/hac.out'))):
        tag = os.path.dirname(fname).split('/')[-1]
        if verbose:
            print(fname, tag)
        hacs[tag] = read_hac(fname)
    if verbose:
        print(f'Read {len(hacs)} hac data sets.')
    return hacs


def read_thermo(filename: str,
                natoms: int = 1) -> DataFrame:
    """Parses a file in ``thermo.out`` format from GPUMD and returns the
    content as a data frame. More information concerning file format,
    content and units can be found at
    https://gpumd.zheyongfan.org/index.php/The_thermo.out_output_file.

    Parameters
    ----------
    filename
        input file name
    natoms
        number of atoms; used to normalize energies

    """
    data = np.loadtxt(filename)
    if len(data[0]) == 9:
        # orthorhombic box
        tags = 'temperature kinetic_energy potential_energy'
        tags += ' Px Py Pz Lx Ly Lz'
    elif len(data[0]) == 15:
        # triclinic box
        tags = 'temperature kinetic_energy potential_energy'
        tags += ' Px Py Pz'
        tags += ' h_xx h_xy h_xz h_yx h_yy h_yz h_zx h_zy h_zz'
    else:
        raise ValueError(f'Input file contains {len(data[0])} data columns.'
                         f' Expected 9 or 15 columns.')
    df = DataFrame(data=data, columns=tags.split())
    assert natoms > 0, 'natoms must be positive'
    df.kinetic_energy /= natoms
    df.potential_energy /= natoms
    return df


def read_thermos(runpath: str,
                 verbose: bool = False) -> Dict[str, DataFrame]:
    """Parses all ``thermo.out`` files located in subdirectories of
    ``runpath`` and returns them as a dictionary. The keys of the
    dictionary are the subdirectory names and the values are data
    frames.

    Parameters
    ----------
    runpath
        path to main directory
    verbose
        if True print information while parsing

    """
    if verbose:
        print(f'Reading from {runpath}')
    thermos = {}
    for fname in sorted(glob(os.path.join(runpath, '*/thermo.out'))):
        tag = os.path.dirname(fname).split('/')[-1]
        if verbose:
            print(fname, tag)
        thermos[tag] = read_thermo(fname)
    if verbose:
        print(f'Read {len(thermos)} thermo data sets.')
    return thermos


def update_database(db_file: str,
                    runpath: str,
                    overwrite: bool = False,
                    ndirs: int = 1,
                    config_filename: str = 'run.in') -> int:
    """Parses the runs in the given run directory and compiles the
    information into an entry of the database. The index of the entry
    is returned. It is assumed that there is a series of
    subdirectories in ``runpath``, which each contain a ``kappa.out``
    or ``hac.out`` and a ``thermo.out`` file. The ``runpath`` should
    contain a configuration file (``run.in`` or ``config``) and a
    structure file (``xyz.in``).

    The last part of the run directory name is used as a unique
    identifier. If an entry with the name already exists it will be
    updated. If not a new row is added.

    Parameters
    ----------
    db_file
        path to database file
    runpath
        path to main run directory
    overwrite
        if True overwrite ancentry with the same directory name;
        if False skip the entry
    ndirs
        number of directory levels that are used to generate the dirname field
    config_filename
        name of configuration; possible values: `run.in`, `config`

    """
    dirname = '/'.join(os.path.normpath(runpath).split('/')[-ndirs:])

    with connect(db_file) as db:
        try:
            row = db.get(dirname=dirname)
            index = row.id
        except KeyError:
            index = None
        if index is not None and not overwrite:
            print(f'Skipping row {index}; dirname: {dirname}')
            return

    # compile information
    settings = read_settings(os.path.join(runpath, config_filename))
    structure = read_structure(os.path.join(runpath, 'xyz.in'))
    structure.calc = SinglePointCalculator(structure)
    structure.calc.name = 'gpumd'
    structure.calc.parameters = settings

    data = {}
    kappas = read_kappas(runpath)
    if len(kappas):
        data['kappas'] = {key: {col: series.to_numpy() for col, series in df.iteritems()}
                          for key, df in kappas.items()}
    hacs = read_hacs(runpath)
    if len(hacs):
        data['hacs'] = {key: {col: series.to_numpy() for col, series in df.iteritems()}
                        for key, df in hacs.items()}
    thermos = read_thermos(runpath)
    if len(thermos):
        data['thermos'] = {key: {col: series.to_numpy() for col, series in df.iteritems()}
                           for key, df in thermos.items()}

    # compile data that will be stored in fields
    hostname = socket.gethostname()
    username = getpass.getuser()
    information = {'dirname': dirname,
                   'hostname': hostname,
                   'username': username,
                   'data': data,
                   'n_runs': len(data['thermos'])}
    for tag in ['temperature', 'Fe_x', 'Fe_y', 'Fe_z', 'fcp_order']:
        if tag in settings:
            information[tag] = settings[tag]

    # add to or update database
    with connect(db_file) as db:
        try:
            row = db.get(dirname=dirname)
            index = row.id
        except KeyError:
            index = None

        if index is None:
            print(f'Adding row; dirname: {dirname}')
            index = db.write(structure, **information)
        else:
            print(f'Updating row {index}; dirname: {dirname}')
            db.update(index, structure, **information)

    return index


def read_from_database(row: AtomsRow) -> Tuple[dict, Dict[str, DataFrame], Dict[str, DataFrame]]:
    """Parses a database entry and returns a tuple comprising the run
    settings, the thermal conductivity data (from ``kappa.out`` or
    ``hac.out`` files) and the thermodynamic data (from ``thermo.out`` files).

    Parameters
    ----------
    row
        row from ASE database

    """
    thermos = {}
    for key, data in row.data['thermos'].items():
        thermos[key] = DataFrame.from_dict(data)
        kp_data = {}
    if 'kappas' in row.data:
        for key, data in row.data['kappas'].items():
            kp_data[key] = DataFrame.from_dict(data)
    elif 'hacs' in row.data:
        for key, data in row.data['hacs'].items():
            kp_data[key] = DataFrame.from_dict(data)
    return row.calculator_parameters, kp_data, thermos
