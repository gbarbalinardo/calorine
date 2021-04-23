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
    mod = imp.load_source('mod', filename)
    settings = {}
    for attr in dir(mod):
        if attr.startswith('_'):
            continue
        settings[attr] = getattr(mod, attr)
    return settings


def read_structure(filename: str) -> Atoms:
    """Reads the structure from a file in xyz.in format from GPUMD and
    returns the structure as an ASE Atoms object.

    Parameters
    ----------
    filename
        input file name
   """
    structure = Atoms()
    velocities = []
    with open(filename) as f:
        natoms = int(np.fromstring(f.readline(), dtype=float, sep=' ')[0])
        cell = np.fromstring(f.readline(), dtype=float, sep=' ')
        structure.pbc = cell[:3].astype(int)
        if len(cell) == 6:
            cell = cell[3:]
        elif len(cell) == 12:
            cell = cell[3:].reshape((3, 3))
        structure.set_cell(cell)
        for i in range(natoms):
            line = np.fromstring(f.readline(), dtype=float, sep=' ')
            number = int(line[0])
            position = line[1:4]
            mass = line[4]
            if len(line) == 7:
                velocity = line[5:]
                velocities.append(velocity)
            number = np.argmin(np.abs(atomic_masses - mass))
            atom = Atom(symbol=number, mass=mass, position=position)
            structure.append(atom)
    if velocities:
        structure.set_velocities(velocities)
    return structure


def read_kappa(filename: str) -> DataFrame:
    """Parses a file in kappa.out format from GPUMD and returns the content as a
    data frame. More information concerning file format, content and units can be
    found at https://gpumd.zheyongfan.org/index.php/The_kappa.out_output_file.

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


def read_kappas(runpath: str, verbose: bool = False) -> Dict[str, DataFrame]:
    """Parses all kappa.out files located in subdirectories of runpath and returns
    them as a dictionary. The keys of the dictionary are the subdirectory names and
    the values are data frames.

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


def read_thermo(filename: str, natoms: int = 1) -> DataFrame:
    """Parses a file in thermo.out format from GPUMD and returns the content as a
    data frame. More information concerning file format, content and units can be
    found at https://gpumd.zheyongfan.org/index.php/The_thermo.out_output_file.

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


def read_thermos(runpath: str, verbose: bool = False) -> Dict[str, DataFrame]:
    """Parses all thermo.out files located in subdirectories of runpath and returns
    them as a dictionary. The keys of the dictionary are the subdirectory names and
    the values are data frames.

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


def update_database(db_file: str, runpath: str, overwrite: bool = False, ndirs: int = 2) -> int:
    """Parses the runs in the given run directory and compiles the information into
    an entry of the database. The index of the entry is returned.

    The last part of the run directory name is used as a unique identifier. If an
    entry with the name already exists it will be updated. If not a new row is added.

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
    settings = read_settings(os.path.join(runpath, 'config'))
    structure = read_structure(os.path.join(runpath, 'xyz.in'))
    structure.calc = SinglePointCalculator(structure)
    structure.calc.name = 'gpumd'
    structure.calc.parameters = settings

    data = {}
    kappas = read_kappas(runpath)
    data['kappas'] = {key: {col: series.to_numpy() for col, series in df.iteritems()}
                      for key, df in kappas.items()}
    thermos = read_thermos(runpath)
    data['thermos'] = {key: {col: series.to_numpy() for col, series in df.iteritems()}
                       for key, df in thermos.items()}

    hostname = socket.gethostname()
    username = getpass.getuser()
    information = {'dirname': dirname,
                   'hostname': hostname,
                   'username': username,
                   'data': data,
                   'temperature': settings['temperature'],
                   'Fe_x': settings['Fe_x'],
                   'Fe_y': settings['Fe_y'],
                   'Fe_z': settings['Fe_z'],
                   'n_runs': len(data['kappas'])}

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
    """Parses a database entry and returns a tuple comprising the run settings,
    the thermal conductivity data (from kappa.out files) and the thermodynamic
    data (from thermo.out files).

    Parameters
    ----------
    row
        row from ASE database
    """
    kappas = {}
    for key, data in row.data['kappas'].items():
        kappas[key] = DataFrame.from_dict(data)
    thermos = {}
    for key, data in row.data['thermos'].items():
        thermos[key] = DataFrame.from_dict(data)
    return row.calculator_parameters, kappas, thermos
