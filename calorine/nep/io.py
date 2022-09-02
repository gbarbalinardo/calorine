from typing import Dict, Iterable, List, NamedTuple, TextIO, Tuple
from os.path import exists, join as join_path
import numpy as np
from ase import Atoms


def _write_structure_in_nep_format(structure: Atoms,
                                   f: TextIO) -> None:
    """Write structure block into a file-like object in format readable by nep executable.

    Parameters
    ----------
    structure
        input structure; must hold information regarding energy and forces
    f
        file-like object to which to write
    """

    try:
        energy = structure.get_potential_energy()
        forces = structure.get_forces()
    except RuntimeError:
        raise Exception('Failed to retrieve energy and/or forces for structure')
    try:
        stress = structure.get_stress()
        virials = -stress * structure.get_volume()  # --> eV
    except RuntimeError:
        print('Warning: Failed to retrieve stresses for structure')
        virials = None

    f.write(f'{energy} ')
    if virials is not None:
        f.write(' '.join([f'{virials[i]:.8f}' for i in [0, 1, 2, 3, 4, 5]]))
    f.write('\n')
    for row in structure.cell:
        for val in row:
            f.write(f'  {val:.8f}')
    f.write('\n')
    for symbol, position, force in zip(structure.symbols, structure.positions, forces):
        f.write(f'{symbol:2}  ')
        f.write(' '.join([f'{pi:14.8f}' for pi in position]))
        f.write('  ')
        f.write(' '.join([f'{fi:14.8f}' for fi in force]))
        f.write('\n')


def write_structures_in_nep_format(outfile: str,
                                   structures: List[Atoms]) -> None:
    """Writes structures for training/testing in format readable by nep executable.

    Parameters
    ----------
    outfile
        output filename
    structures
        list of structures with energy, forces, and stresses
    """
    with open(outfile, 'w') as f:
        f.write(f'{len(structures)}\n')
        for structure in structures:
            try:
                _ = structure.get_stress()
                has_virial = 1
            except RuntimeError:
                has_virial = 0
            f.write(f'{len(structure)} {has_virial}\n')
        for structure in structures:
            _write_structure_in_nep_format(structure, f)


def write_nep_parameters(parameters: NamedTuple,
                         dirname: str) -> None:
    """Writes parameters file for NEP construction.

    Parameters
    ----------
    parameters
        input parameters; see https://gpumd.zheyongfan.org/index.php/The_nep.in_input_file
    dirname
        directory in which to place input file and links
    """
    with open(join_path(dirname, 'nep.in'), 'w') as f:
        for key, val in parameters.items():
            f.write(f'{key}  ')
            if isinstance(val, Iterable):
                f.write(' '.join([f'{v}' for v in val]))
            else:
                f.write(f'{val}')
            f.write('\n')


def read_structures(dirname: str) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """Parses the energy_*.out, force_*.out, and virial_*.out files from a
    nep run and returns their content as dictionaries.  The first and
    second dictionary contain the structures from the training and
    test sets, respectively.  Each dictionary entry correspond
    corresponds to a structure and contains itself a dict that holds
    the structure specific information, such as target and predicted
    energies, forces, and virials.

    Parameters
    ----------
    dirname
        directory from which to read output files
    """
    path = join_path(dirname)
    if not exists(path):
        raise ValueError(f'Directory {path} does not exist')

    structures = _read_structures_file(path)

    for stype in ['train', 'test']:
        n_atoms = _read_natoms_from_input_file(path, f'{stype}.in')
        n_structures = len(n_atoms)
        if len(structures[stype]) > 0:
            assert len(structures[stype]) == n_structures, \
                f'Number of structures in structures.txt ({len(structures[stype])})' \
                f' and {stype}.in ({n_structures}) inconsistent'
        if len(structures[stype]) == 0:
            structures[stype] = {k: dict() for k in range(n_structures)}
        for k, nat in zip(structures[stype], n_atoms):
            structures[stype][k]['natoms'] = nat

        ts, ps = _read_data_file(path, f'energy_{stype}.out')
        assert len(ts) == n_structures, \
            f'Number of structures in energy_{stype}.out ({len(ts)})' \
            f' and {stype}.in ({n_structures}) inconsistent'
        for k, (t, p) in enumerate(zip(ts, ps)):
            structures[stype][k]['energy_target'] = t
            structures[stype][k]['energy_predicted'] = p

        ts, ps = _read_data_file(path, f'force_{stype}.out')
        assert len(ts) == sum(n_atoms), \
            f'Number of structures in force_{stype}.out ({len(ts)})' \
            f' and {stype}.in ({n_structures}) inconsistent'
        n = 0
        for k, nat in enumerate(n_atoms):
            structures[stype][k]['force_target'] = np.array(ts[n:n+nat]).reshape(nat, 3)
            structures[stype][k]['force_predicted'] = np.array(ps[n:n+nat]).reshape(nat, 3)
            n += nat

        ts, ps = _read_data_file(path, f'virial_{stype}.out')
        assert len(ts) == 6 * n_structures, \
            f'Number of structures in virial_{stype}.out ({len(ts)})' \
            f' and {stype}.in ({n_structures}) inconsistent'
        ts = np.array(ts).reshape((6, n_structures)).T
        ps = np.array(ps).reshape((6, n_structures)).T
        for k, (t, p) in enumerate(zip(ts, ps)):
            assert np.shape(t) == (6,)
            structures[stype][k]['virial_target'] = t
            structures[stype][k]['virial_predicted'] = p

    return structures['train'], structures['test']


def _read_natoms_from_input_file(dirname: str,
                                 fname: str):
    """Private function that parses a train.in/test.in file and returns
    the number of atoms for each structure.
    """
    path = join_path(dirname, fname)
    if not exists(path):
        raise ValueError(f'Directory {path} does not exist')
    with open(path, 'r') as f:
        lines = f.readlines()
    n_structures = int(lines[0])
    n_atoms = [int(s.split()[0]) for s in lines[1:n_structures + 1]]
    return n_atoms


def _read_data_file(dirname: str,
                    fname: str):
    """Private function that parses energy/force/virial_*.out files and
    returns their content for further processing.
    """
    path = join_path(dirname, fname)
    if not exists(path):
        raise ValueError(f'Directory {path} does not exist')
    with open(path, 'r') as f:
        lines = f.readlines()
    target, predicted = [], []
    for line in lines:
        flds = line.split()
        if len(flds) == 6:
            predicted.append([float(s) for s in flds[0:3]])
            target.append([float(s) for s in flds[3:6]])
        elif len(flds) == 2:
            predicted.append(float(flds[0]))
            target.append(float(flds[1]))
    return target, predicted


def _read_structures_file(dirname: str):
    """Private function that parses a structures.txt file and returns the
    content for further processing.
    """
    structures = {}
    structures['train'] = {}
    structures['test'] = {}
    path = join_path(dirname, 'structures.txt')
    if exists(path):
        with open(path, 'r') as f:
            lines = f.readlines()
        for line in lines:
            flds = line.split()
            index = int(flds[0])
            stype = flds[4]
            if index in structures[stype]:
                print(f'Warning: Structure {index} appears multiple times ({stype});'
                      ' keeping only first occurence')
                continue
            record = dict()
            if len(flds) > 5:
                record['name'] = flds[5]
            structures[stype][index] = record
    return structures
