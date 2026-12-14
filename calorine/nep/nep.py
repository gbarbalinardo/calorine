import contextlib
import os
import signal
import subprocess
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

import _nepy
from calorine.nep.model import (
    Model,
    _check_model_is_supported,
    _get_nep_contents,
    _get_nep_header,
    _require_one_hidden_layer,
)
from calorine.nep.tensor_conventions import reduced6_to_full_3x3


def _require_cell_vectors_along_periodic_directions(structure: Atoms) -> None:
    """Raises a ValueError for a periodic direction along which the cell has no vector.

    ASE completes such a cell with a vector of length 1 Å, which would place the periodic
    images 1 Å apart.
    """
    for direction, (vector, periodic) in enumerate(zip(structure.cell, structure.pbc)):
        if periodic and not vector.any():
            raise ValueError(
                f'The periodic direction {direction} has a cell vector of length zero.')


def _get_atomic_properties(
    structure: Atoms,
) -> tuple[list[float], list[str], list[float]]:
    """Fetches cell, symbols and positions for a structure. Since NEP_CPU requires a cell, if the
    structure has no cell a default cubic cell with a side of 100 Å will be used.

    Parameters
    ----------
    structure
        Atoms object representing the structure.

    Returns
    -------
    list[float]
        Cell vectors
    list[str]
        Atomic species
    list[float]
        Atom positions
    list[float]
        Atom masses
    """
    if structure.cell.rank == 0:
        warnings.warn('Using default unit cell (cubic with side 100 Å).')
        set_default_cell(structure)
    _require_cell_vectors_along_periodic_directions(structure)

    c = structure.get_cell(complete=True).flatten()
    cell = [c[0], c[3], c[6], c[1], c[4], c[7], c[2], c[5], c[8]]

    symbols = structure.get_chemical_symbols()
    positions = list(
        structure.get_positions().T.flatten()
    )  # [x1, ..., xN, y1, ... yN,...]
    masses = structure.get_masses()
    return cell, symbols, positions, masses


def _setup_nepy(
    model_filename: str,
    structure: Atoms,
    debug: bool,
    temperature: float | None = None,
    requires_temperature: bool = False,
) -> _nepy.NEPY:
    """Sets up an instance of the NEPY pybind11 interface to NEP_CPU.

    Parameters
    ----------
    model_filename
        Path to model.
    structure
        Structure, which is left unchanged.
    debug
        Flag to control if the output from NEP_CPU will be printed.
    temperature
        Temperature in K, which takes precedence over ``structure.info['temperature']``.
    requires_temperature
        Whether a temperature model needs its temperature input.
        The descriptors leave the temperature input out.

    Returns
    -------
    NEPY
        NEPY interface
    """
    # Ensure that `model_filename` exists to avoid segfault in pybind11 code
    if not os.path.isfile(model_filename):
        raise ValueError(f'{Path(model_filename)} does not exist')

    header = _get_nep_header(model_filename)
    _check_model_is_supported(header)
    _require_one_hidden_layer(model_filename)
    model_type = header['model_type']
    _require_temperature_model(model_type, temperature)
    if requires_temperature and model_type == 'temperature':
        temperature = _resolve_temperature(structure, temperature)

    cell, symbols, positions, masses = _get_atomic_properties(structure.copy())
    arguments = (model_filename, len(structure), cell, symbols, positions, masses)
    # Disable output from C++ code by default
    if debug:
        nepy = _nepy.NEPY(*arguments)
    else:
        with open(os.devnull, 'w') as f:
            with contextlib.redirect_stdout(f):
                with contextlib.redirect_stderr(f):
                    nepy = _nepy.NEPY(*arguments)
    nepy.set_pbc(structure.pbc.tolist())
    if requires_temperature and model_type == 'temperature':
        nepy.set_temperature(temperature)
    return nepy


def _resolve_temperature(structure: Atoms, temperature: float | None) -> float:
    """Returns the temperature in K at which a temperature model evaluates a structure.

    Parameters
    ----------
    structure
        Structure, whose ``info['temperature']`` is used if ``temperature`` is ``None``.
    temperature
        Temperature in K, which takes precedence over ``structure.info['temperature']``.
    """
    if temperature is None:
        temperature = structure.info.get('temperature')
    if temperature is None:
        raise ValueError('A temperature model needs a temperature, given either as an argument or'
                         " as structure.info['temperature'].")
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError(f'The temperature must be finite and non-negative, got {temperature} K.')
    return temperature


def _require_temperature_model(model_type: str, temperature: float | None) -> None:
    """Raises a ValueError if a temperature is given for a model that takes none."""
    if temperature is not None and model_type != 'temperature':
        raise ValueError('Only a temperature model takes a temperature, and this model is of type '
                         f'{model_type}.')


def _temperature_system_changes(
    model_type: str, previous_atoms: Atoms | None, atoms: Atoms
) -> list[str]:
    """Returns ``['temperature']`` if ``atoms.info['temperature']`` differs from that of
    ``previous_atoms`` for a temperature model, and an empty list otherwise.
    ASE does not compare ``info``.
    """
    if (
        model_type == 'temperature'
        and previous_atoms is not None
        and previous_atoms.info.get('temperature') != atoms.info.get('temperature')
    ):
        return ['temperature']
    return []


def set_default_cell(structure: Atoms, box_length: float = 100):
    """Adds a cubic box to an Atoms object. Atoms object is edited in-place.

    Parameters
    ----------
    structure
        Structure to add box to
    box_length
        Cubic box side length in Å, by default 100
    """
    structure.set_cell([[box_length, 0, 0], [0, box_length, 0], [0, 0, box_length]])
    structure.center()


def get_descriptors(
    structure: Atoms, model_filename: str, debug: bool = False
) -> np.ndarray:
    """Calculates the NEP descriptors for a given structure. A NEP model defined by a nep.txt
    can additionally be provided to get the model specific descriptors.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format.
    debug
        Flag to toggle debug mode. Prints GPUMD output. Defaults to ``False``.

    Returns
    -------
    Descriptors for the supplied structure, with shape (number_of_atoms, descriptor components).
    The temperature input of a temperature model is not a descriptor component.
    """
    natoms = len(structure)
    nepy = _setup_nepy(model_filename, structure, debug)
    all_descriptors = nepy.get_descriptors()
    descriptors_per_atom = np.array(all_descriptors).reshape(-1, natoms).T
    return descriptors_per_atom


def get_latent_space(
    structure: Atoms,
    model_filename: str | None = None,
    debug: bool = False,
    temperature: float | None = None,
) -> np.ndarray:
    """Calculates the latent space representation of a structure, i.e, the activiations in
    the hidden layer. A NEP model defined by a `nep.txt` file needs to be provided.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model. Defaults to None.
    debug
        Flag to toggle debug mode. Prints GPUMD output. Defaults to False.
    temperature
        Temperature in K, the last input of the network of a temperature model.
        Takes precedence over ``structure.info['temperature']``, one of which a temperature
        model requires. Defaults to None.

    Returns
    -------
    Activation with shape `(natoms, N_neurons)`
    """
    if model_filename is None:
        raise ValueError('Model is undefined')
    natoms = len(structure)
    nepy = _setup_nepy(
        model_filename, structure, debug, temperature, requires_temperature=True
    )

    latent = nepy.get_latent_space()
    latent = np.array(latent).reshape(-1, natoms).T
    return latent


def get_potential_forces_and_virials(
    structure: Atoms,
    model_filename: str | None = None,
    debug: bool = False,
    temperature: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculates the per-atom potential, forces and virials for a given structure.
    A NEP model defined by a `nep.txt` file needs to be provided.
    The potential of a temperature model is the free energy at the given temperature, and the
    forces and virials are its derivatives at fixed temperature.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model. Defaults to None.
    debug
        Flag to toggle debug mode. Prints GPUMD output. Defaults to False.
    temperature
        Temperature in K, the last input of the network of a temperature model.
        Takes precedence over ``structure.info['temperature']``, one of which a temperature
        model requires. Defaults to None.

    Returns
    -------
    potential with shape `(natoms,)`
    forces with shape `(natoms, 3)`
    virials with shape `(natoms, 9)`
    """
    if model_filename is None:
        raise ValueError('Model is undefined')

    # a temperature model predicts energies as well
    model_type = _get_nep_contents(model_filename)[0]['model_type']
    if model_type not in ('potential', 'temperature'):
        raise ValueError(
            'A NEP model trained for predicting energies and forces must be used.'
        )

    natoms = len(structure)
    nepy = _setup_nepy(
        model_filename, structure, debug, temperature, requires_temperature=True
    )

    energies, forces, virials = nepy.get_potential_forces_and_virials()
    forces_per_atom = np.array(forces).reshape(-1, natoms).T
    # Raw, row-major full-3x3 per atom [xx,xy,xz,yx,yy,yz,zx,zy,zz];
    # documented in src/nepy/nep.h and matching the accumulation pattern in
    # src/nepy/nep.cpp.
    virials_per_atom = np.array(virials).reshape(-1, natoms).T
    return np.array(energies), forces_per_atom, virials_per_atom


def get_polarizability(
    structure: Atoms,
    model_filename: str | None = None,
    debug: bool = False,
) -> np.ndarray:
    """Calculates the polarizability tensor for a given structure. A NEP model defined
    by a ``nep.txt`` file needs to be provided. The model must be trained to predict the
    polarizability.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format. Defaults to ``None``.
    debug
        Flag to toggle debug mode. Prints GPUMD output. Defaults to ``False``.

    Returns
    -------
    polarizability with shape ``(3, 3)``
    """
    if model_filename is None:
        raise ValueError('Model is undefined')

    model_type = _get_nep_contents(model_filename)[0]['model_type']
    if model_type != 'polarizability':
        raise ValueError(
            'A NEP model trained for predicting polarizability must be used.'
        )

    nepy = _setup_nepy(model_filename, structure, debug)
    # Components are in NEP_REDUCED6_ORDER (xx,yy,zz,xy,yz,zx); see
    # `find_polarizability` in src/nepy/nep.cpp.
    pol = nepy.get_polarizability()
    polarizability = reduced6_to_full_3x3(pol)

    return polarizability


def get_dipole(
    structure: Atoms,
    model_filename: str | None = None,
    debug: bool = False,
) -> np.ndarray:
    """Calculates the dipole for a given structure. A NEP model defined by a
    ``nep.txt`` file needs to be provided.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format. Defaults to ``None``.
    debug
        Flag to toggle debug mode. Prints GPUMD output. Defaults to ``False``.

    Returns
    -------
    dipole with shape ``(3,)``
    """
    if model_filename is None:
        raise ValueError('Model is undefined')

    model_type = _get_nep_contents(model_filename)[0]['model_type']
    if model_type != 'dipole':
        raise ValueError('A NEP model trained for predicting dipoles must be used.')

    nepy = _setup_nepy(model_filename, structure, debug)
    dipole = np.array(nepy.get_dipole())

    return dipole


def get_dipole_gradient(
    structure: Atoms,
    model_filename: str | None = None,
    backend: str = 'c++',
    method: str = 'central difference',
    displacement: float = 0.01,
    charge: float = 1.0,
    nep_command: str | None = None,
    debug: bool = False,
) -> np.ndarray:
    """Calculates the dipole gradient for a given structure using finite differences.
    A NEP model defined by a `nep.txt` file needs to be provided.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format. Defaults to ``None``.
    backend
        Backend to use for computing dipole gradient with finite differences.
        One of ``'c++'`` (CPU), ``'python'`` (CPU) and ``'nep'`` (GPU).
        Defaults to ``'c++'``.
    method
        Method for computing gradient with finite differences.
        One of 'forward difference' and 'central difference'.
        Defaults to 'central difference'
    displacement
        Displacement in Å to use for finite differences. Defaults to ``0.01``.
    charge
        System charge in units of the elemental charge.
        Used for correcting the dipoles before computing the gradient.
        Defaults to ``1.0``.
    nep_command
        Command for running the NEP executable.
        Default: ``nep``, or the value of the ``CALORINE_NEP_COMMAND``
        environment variable if set.
    debug
        Flag to toggle debug mode. Prints GPUMD output (if applicable). Defaults to ``False``.


    Returns
    -------
        dipole gradient with shape ``(N, 3, 3)``

    Raises
    ------
    ValueError
        If no model is given, if the model is not a dipole model, if ``backend`` or ``method``
        is invalid, or if ``displacement`` is not positive.
        For ``backend='c++'`` and ``backend='python'``, also if the structure contains a
        species the model does not cover.
    RuntimeError
        If the CPU backend rejects the model, for ``backend='c++'`` and ``backend='python'``.
        If the NEP executable cannot be started or ends with an error, for ``backend='nep'``.
        For a run that ends with an error, the message carries what the executable printed and
        its exit status or the signal that ended it.
    """
    if model_filename is None:
        raise ValueError('Model is undefined')

    model_type = _get_nep_contents(model_filename)[0]['model_type']
    if model_type != 'dipole':
        raise ValueError('A NEP model trained for predicting dipoles must be used.')

    local_structure = structure.copy()

    if backend == 'c++':
        dipole_gradient = _dipole_gradient_cpp(
            local_structure,
            model_filename,
            displacement=displacement,
            method=method,
            charge=charge,
            debug=debug,
        )
    elif backend == 'python':
        dipole_gradient = _dipole_gradient_python(
            local_structure,
            model_filename,
            displacement=displacement,
            charge=charge,
            method=method,
        )
    elif backend == 'nep':
        dipole_gradient = _dipole_gradient_nep(
            local_structure,
            model_filename,
            displacement=displacement,
            method=method,
            charge=charge,
            nep_command=nep_command,
        )
    else:
        raise ValueError(f'Invalid backend {backend}')
    return dipole_gradient


def _dipole_gradient_cpp(
    structure: Atoms,
    model_filename: str,
    method: str = 'central difference',
    displacement: float = 0.01,
    charge: float = 1.0,
    debug: bool = False,
) -> np.ndarray:
    """Calculates the dipole gradient with finite differences, using NEP_CPU.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format.
    method
        Method for computing gradient with finite differences.
        One of ``'forward difference'`` and ``'central difference'``.
        Defaults to ``'central difference'``
    displacement
        Displacement in Å to use for finite differences. Defaults to ``0.01``.
    charge
        System charge in units of the elemental charge.
        Used for correcting the dipoles before computing the gradient.
        Defaults to ``1.0``.

    Returns
    -------
        dipole gradient with shape ``(N, 3, 3)``
    """
    if not displacement > 0:  # also catches NaN
        raise ValueError('Displacement must be > 0 Å')

    implemented_methods = {
        'forward difference': 0,
        'central difference': 1,
        'second order central difference': 2,
    }

    if method not in implemented_methods.keys():
        raise ValueError(f'Invalid method {method} for calculating gradient')

    natoms = len(structure)
    nepy = _setup_nepy(model_filename, structure, debug)
    dipole_gradient = np.array(
        nepy.get_dipole_gradient(displacement, implemented_methods[method], charge)
    ).reshape(natoms, 3, 3)
    return dipole_gradient


def _dipole_gradient_python(
    structure: Atoms,
    model_filename: str,
    method: str = 'central difference',
    displacement: float = 0.01,
    charge: float = 1.0,
) -> np.ndarray:
    """Calculates the dipole gradient with finite differences, using the Python and get_dipole().

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format.
    method
        Method for computing gradient with finite differences.
        One of ``'forward difference'`` and ``'central difference'``.
        Defaults to ``'central difference'``
    displacement
        Displacement in Å to use for finite differences. Defaults to ``0.01``.
    charge
        System charge in units of the elemental charge.
        Used for correcting the dipoles before computing the gradient.
        Defaults to ``1.0``.

    Returns
    -------
        dipole gradient with shape ``(N, 3, 3)``
    """
    if not displacement > 0:  # also catches NaN
        raise ValueError('Displacement must be > 0 Å')

    N = len(structure)
    if method == 'forward difference':
        # Correct all dipole by the permanent dipole, charge * center of mass
        d = (
            get_dipole(structure, model_filename)
            + charge * structure.get_center_of_mass()
        )
        d_forward = np.zeros((N, 3, 3))
        for atom in range(N):
            for cartesian in range(3):
                copy = structure.copy()
                positions = copy.get_positions()
                positions[atom, cartesian] += displacement
                copy.set_positions(positions)
                d_forward[atom, cartesian, :] = (
                    get_dipole(copy, model_filename)
                    + charge * copy.get_center_of_mass()
                )
        gradient = (d_forward - d[None, None, :]) / displacement

    elif method == 'central difference':
        d_forward = np.zeros((N, 3, 3))
        d_backward = np.zeros((N, 3, 3))
        for atom in range(N):
            for cartesian in range(3):
                # Forward displacements
                copy_forward = structure.copy()
                positions_forward = copy_forward.get_positions()
                positions_forward[atom, cartesian] += displacement
                copy_forward.set_positions(positions_forward)
                d_forward[atom, cartesian, :] = (
                    get_dipole(copy_forward, model_filename)
                    + charge * copy_forward.get_center_of_mass()
                )
                # Backwards displacement
                copy_backward = structure.copy()
                positions_backward = copy_backward.get_positions()
                positions_backward[atom, cartesian] -= displacement
                copy_backward.set_positions(positions_backward)
                d_backward[atom, cartesian, :] = (
                    get_dipole(copy_backward, model_filename)
                    + charge * copy_backward.get_center_of_mass()
                )
        gradient = (d_forward - d_backward) / (2 * displacement)
    elif method == 'second order central difference':
        # Coefficients from
        # https://en.wikipedia.org/wiki/Finite_difference_coefficient#Central_finite_difference
        d_forward_one_h = np.zeros((N, 3, 3))
        d_forward_two_h = np.zeros((N, 3, 3))
        d_backward_one_h = np.zeros((N, 3, 3))
        d_backward_two_h = np.zeros((N, 3, 3))
        for atom in range(N):
            for cartesian in range(3):
                copy = structure.copy()
                positions = copy.get_positions()
                # Forward displacements
                positions[atom, cartesian] += displacement  # + h
                copy.set_positions(positions)
                d_forward_one_h[atom, cartesian, :] = (
                    get_dipole(copy, model_filename)
                    + charge * copy.get_center_of_mass()
                )
                positions[atom, cartesian] += displacement  # + 2h total
                copy.set_positions(positions)
                d_forward_two_h[atom, cartesian, :] = (
                    get_dipole(copy, model_filename)
                    + charge * copy.get_center_of_mass()
                )
                # Backwards displacement
                positions[atom, cartesian] -= 3 * displacement  # 2h - 3h = -h
                copy.set_positions(positions)
                d_backward_one_h[atom, cartesian, :] = (
                    get_dipole(copy, model_filename)
                    + charge * copy.get_center_of_mass()
                )
                positions[atom, cartesian] -= displacement  # - 2h total
                copy.set_positions(positions)
                d_backward_two_h[atom, cartesian, :] = (
                    get_dipole(copy, model_filename)
                    + charge * copy.get_center_of_mass()
                )
            c0 = -1.0 / 12.0
            c1 = 2.0 / 3.0
            gradient = (
                c0 * d_forward_two_h
                + c1 * d_forward_one_h
                - c1 * d_backward_one_h
                - c0 * d_backward_two_h
            ) / displacement
    else:
        raise ValueError(f'Invalid method {method} for calculating gradient')
    return gradient


def _dipole_gradient_nep(
    structure: Atoms,
    model_filename: str,
    method: str = 'central difference',
    displacement: float = 0.01,
    charge: float = 1.0,
    nep_command: str | None = None,
) -> np.ndarray:
    """Calculates the dipole gradient with finite differences, using the NEP executable.

    Parameters
    ----------
    structure
        Input structure
    model_filename
        Path to NEP model in ``nep.txt`` format.
    method
        Method for computing gradient with finite differences.
        One of ``'forward difference'`` and ``'central difference'``.
        Defaults to ``'central difference'``
    displacement
        Displacement in Å to use for finite differences. Defaults to 0.01 Å.
        Note that results are possibly unreliable for displacemen < 0.01,
        which might be due to rounding errors.
    charge
        System charge in units of the elemental charge.
        Used for correcting the dipoles before computing the gradient.
        Defaults to 1.0.
    nep_command
        Command for running the NEP executable.
        Default: ``nep``, or the value of the ``CALORINE_NEP_COMMAND``
        environment variable if set.


    Returns
    -------
        dipole gradient with shape ``(N, 3, 3)``
    """
    if not displacement > 0:  # also catches NaN
        raise ValueError('Displacement must be > 0 Å')

    if displacement < 1e-2:
        warnings.warn(
            'Dipole gradients with nep are unstable for displacements < 0.01 Å.'
        )

    N = len(structure)
    if method == 'forward difference':
        structures = [structure]  # will hold 3N+1 structures
        # Correct for the constant dipole, by adding charge * center of mass
        corrections = np.zeros((3 * N + 1, 3))
        corrections[0] = charge * structure.get_center_of_mass()
        for atom in range(N):
            for cartesian in range(3):
                copy = structure.copy()
                positions = copy.get_positions()
                positions[atom, cartesian] += displacement
                copy.set_positions(positions)
                structures.append(copy)
                corrections[1 + atom * 3 + cartesian] = (
                    charge * copy.get_center_of_mass()
                )

        dipoles = _predict_dipole_batch(
            structures, model_filename, nep_command)  # shape (3N+1, 3)
        dipoles += corrections

        d = dipoles[0, :]
        d_forward = dipoles[1:].reshape(N, 3, 3)
        gradient = (d_forward - d[None, None, :]) / displacement

    elif method == 'central difference':
        structures_forward = []  # will hold 3N structures
        structures_backward = []  # will hold 3N structures

        # Correct for the constant dipole, by adding charge * center of mass
        corrections_forward = np.zeros((3 * N, 3))
        corrections_backward = np.zeros((3 * N, 3))

        for atom in range(N):
            for cartesian in range(3):
                # Forward displacements
                copy_forward = structure.copy()
                positions_forward = copy_forward.get_positions()
                positions_forward[atom, cartesian] += displacement
                copy_forward.set_positions(positions_forward)
                structures_forward.append(copy_forward)
                corrections_forward[atom * 3 + cartesian] = (
                    charge * copy_forward.get_center_of_mass()
                )

                # Backwards displacement
                copy_backward = structure.copy()
                positions_backward = copy_backward.get_positions()
                positions_backward[atom, cartesian] -= displacement
                copy_backward.set_positions(positions_backward)
                structures_backward.append(copy_backward)
                corrections_backward[atom * 3 + cartesian] = (
                    charge * copy_backward.get_center_of_mass()
                )

        structures = structures_forward + structures_backward
        dipoles = _predict_dipole_batch(
            structures, model_filename, nep_command)  # shape (6N, 3)
        d_forward = dipoles[: 3 * N, :]
        d_backward = dipoles[3 * N :, :]

        d_forward += corrections_forward
        d_backward += corrections_backward

        d_forward = d_forward.reshape(N, 3, 3)
        d_backward = d_backward.reshape(N, 3, 3)

        gradient = (d_forward - d_backward) / (2 * displacement)
    else:
        raise ValueError(f'Invalid method {method} for calculating gradient')
    return gradient


def _run_nep_prediction(command: str, directory: str) -> None:
    """Runs the NEP executable in prediction mode in a directory that holds its input files.

    Parameters
    ----------
    command
        Command for running the NEP executable.
    directory
        Directory holding ``nep.in``, ``nep.txt`` and ``train.xyz``.

    Raises
    ------
    RuntimeError
        If the executable cannot be started or ends with an error, carrying what it printed
        and its exit status or the signal that ended it.
    """
    try:
        completed = subprocess.run([command], cwd=directory, capture_output=True)
    except OSError as e:
        raise RuntimeError(f'Failed to run `{command}` in prediction mode: {e}') from e
    if completed.returncode != 0:
        if completed.returncode < 0:
            try:
                name = signal.Signals(-completed.returncode).name
            except ValueError:
                # `signal.Signals` names only some of the real-time signals
                name = f'{-completed.returncode}'
            ending = f'killed by signal {name}'
        else:
            ending = f'exit status {completed.returncode}'
        # `nep` prints the keywords on which nep.in and nep.txt disagree on standard output
        # and only the closing error message on standard error
        output = ''.join(stream.decode(errors='replace')
                         for stream in (completed.stdout, completed.stderr))
        raise RuntimeError(
            f'Failed to run `{command}` in prediction mode ({ending}):\n{output}')


def _predict_dipole_batch(
    structures: list[Atoms], model_filename: str, nep_command: str | None = None
) -> np.ndarray:
    """Predicts the dipoles of a set of structures using the NEP executable.

    Parameters
    ----------
    structures
        Input structures
    model_filename
        Path to NEP model in ``nep.txt`` format.
    nep_command
        Command for running the NEP executable.
        Default: ``nep``, or the value of the ``CALORINE_NEP_COMMAND``
        environment variable if set.

    Returns
    -------
        Predicted dipoles, with shape ``(len(structures), 3)``.
    """
    # calorine.tools.prediction imports this module, so the import is made at call time
    from calorine.tools.prediction import batch_predict_properties

    predicted = batch_predict_properties(structures, model_filename, command=nep_command)
    return np.array([structure.get_dipole_moment() for structure in predicted])


def _check_components_polarizability_gradient(component: str | list[str]) -> list[int]:
    """
    Verifies that the selected components are ok.
    """
    allowed_components = {
            'x': 0,
            'y': 1,
            'z': 2,
    }

    # Check if chosen components are ok
    if component == 'full':
        components_to_compute = [0, 1, 2]
    else:
        components_list = [component] if isinstance(component, str) else component
        components_to_compute = []
        for c in components_list:
            if c in allowed_components.keys():
                components_to_compute.append(allowed_components[c])
            elif c == 'full':
                raise ValueError('Write ``component="full"`` to get all components.')
            else:
                raise ValueError(f'Invalid component {c}')
        assert len(components_list) == len(components_to_compute), \
            'Number of components to compute does not match.'
    return components_to_compute


def get_polarizability_gradient(
    structure: Atoms,
    model_filename: str | None = None,
    displacement: float = 0.01,
    component: str | list[str] = 'full',
    debug: bool = False,
) -> np.ndarray:
    """Calculates the dipole gradient for a given structure using finite differences.
    A NEP model defined by a ``nep.txt`` file needs to be provided.
    This function computes the derivatives using the second-order central difference
    method with a C++ backend.

    Parameters
    ----------
    structure
        Input structure.
    model_filename
        Path to NEP model in ``nep.txt`` format. Defaults to ``None``.
    displacement
        Displacement in Å to use for finite differences. Defaults to ``0.01``.
    component
        Component or components of the polarizability tensor that the gradient
        should be computed for.
        The following components are available: ``x`, ``y``, ``z``, ``full``.
        Option ``full`` computes the derivative whilst moving the atoms in each Cartesian
        direction, which yields a tensor of shape ``(N, 3, 6)``.
        Multiple components may be specified.
        Defaults to ``full``.
    debug
        Flag to toggle debug mode. Prints GPUMD output (if applicable). Defaults to ``False``.


    Returns
    -------
        polarizability gradient with shape ``(N, C, 6)`` where ``C``
        is the number of components chosen.
    """
    if model_filename is None:
        raise ValueError('Model is undefined')

    model_type = _get_nep_contents(model_filename)[0]['model_type']
    if model_type != 'polarizability':
        raise ValueError('A NEP model trained for predicting polarizability must be used.')

    components_to_compute = _check_components_polarizability_gradient(component)

    local_structure = structure.copy()
    polarizability_gradient = _polarizability_gradient_cpp(
        local_structure,
        model_filename,
        displacement=displacement,
        components=components_to_compute,
        debug=debug,
    )
    return polarizability_gradient


def _polarizability_gradient_to_3x3(pg):
    """
    Converts a polarizability gradient tensor with
    shape (Natoms, 3, 6) to (Natoms, 3, 3, 3).
    The 6 items in the polarizability gradient are in NEP_REDUCED6_ORDER
    (xx, yy, zz, xy, yz, zx), the same convention as `get_polarizability`:
    src/nepy/nep.cpp computes the gradient via finite differences of
    repeated `find_polarizability` calls, so it inherits that function's
    component order directly.
    """
    return reduced6_to_full_3x3(pg)


def _polarizability_gradient_cpp(
    structure: Atoms,
    model_filename: str,
    displacement: float,
    components: list[int],
    debug: bool = False,
) -> np.ndarray:
    """Calculates the polarizability gradient with finite differences, using NEP_CPU.

    Parameters
    ----------
    structure
        Input structure.
    model_filename
        Path to NEP model in ``nep.txt`` format.
    displacement
        Displacement in Å to use for finite differences. Defaults to ``0.01``.
    components
        List of components to compute. Integer values from 0 to 2 that corresponds
        to indices in the ordered list [x, y, z]. Index 1 corresponds to the
        derivative with regards to only the y positions of the atoms, and so forth.

    Returns
    -------
        dipole gradient with shape ``(N, len(components), 3, 3)``
    """
    if not displacement > 0:  # also catches NaN
        raise ValueError('Displacement must be > 0 Å')
    # TODO possibly use components later to only move atoms in one cartesian direction
    natoms = len(structure)
    nepy = _setup_nepy(model_filename, structure, debug)
    pg = np.array(
        nepy.get_polarizability_gradient(displacement, components)
        ).reshape(natoms, 3, 6)
    # Convert to 3x3
    polarizability_gradient = _polarizability_gradient_to_3x3(pg)
    return polarizability_gradient[:, components, :, :]  # Only return the relevant components


def determine_energy_offsets(
    structures: list[Atoms],
    reference: str | Model | None = None,
    command: str | None = None,
) -> dict[str, float]:
    """Determines a per-species energy offset (reference energy shift) ``mu_i`` for a set
    of structures, by fitting ``E_target - E_reference = sum_i n_i * mu_i`` via ordinary
    least squares, where ``n_i`` is the number of atoms of species ``i`` in a structure.
    The fit never includes a constant term, since a structure-size-independent constant
    would distort per-atom energy comparisons between structures of different sizes.

    If ``reference`` is ``None``, the offsets are fitted directly against the target
    energies of ``structures`` themselves, which is useful, for example, to obtain
    isolated-atom-style reference energies before training a model from scratch. If
    ``reference`` is given, either as a path to a NEP model in ``nep.txt`` format or as a
    :class:`Model <calorine.nep.model.Model>` object, the offsets are instead fitted
    against the residual between the target energies and the energies predicted by
    ``reference``, e.g., to correct for an energy-scale mismatch when fine-tuning a
    reference model such as NEP89 on data from a different reference method.

    Parameters
    ----------
    structures
        Structures with target energies attached, e.g., via an ASE calculator.
    reference
        Path to a NEP model in ``nep.txt`` format, or a :class:`Model
        <calorine.nep.model.Model>` object, to fit the offsets against. If ``None``,
        the offsets are fitted directly against the target energies of ``structures``.
    command
        Command used to invoke the ``nep`` executable when ``reference`` is given.
        Default: ``nep``, or the value of the ``CALORINE_NEP_COMMAND`` environment
        variable if set.

    Returns
    -------
    Per-species energy offsets in eV, keyed by chemical symbol.
    """
    target_energies = np.array([atoms.get_potential_energy() for atoms in structures])
    if reference is None:
        reference_energies = np.zeros(len(structures))
    else:
        from calorine.tools import batch_predict_properties
        predicted_structures = batch_predict_properties(structures, reference, command=command)
        reference_energies = np.array(
            [atoms.get_potential_energy() for atoms in predicted_structures])

    species = sorted({s for atoms in structures for s in atoms.get_chemical_symbols()})
    X = np.zeros((len(structures), len(species)))
    for i, atoms in enumerate(structures):
        counts = Counter(atoms.get_chemical_symbols())
        for j, s in enumerate(species):
            X[i, j] = counts.get(s, 0)
    y = target_energies - reference_energies
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return dict(zip(species, coeffs))


def apply_energy_offsets(structures: list[Atoms], offsets: dict[str, float]) -> list[Atoms]:
    """Applies a per-species energy offset, as determined by
    :func:`determine_energy_offsets <calorine.nep.determine_energy_offsets>`, to the
    target energies of a set of structures.
    Forces and stresses, if present, are passed through unchanged.
    A structure carrying no target energy is returned without one.

    Parameters
    ----------
    structures
        Structures with target energies attached, e.g., via an ASE calculator.
    offsets
        Per-species energy offsets in eV, keyed by chemical symbol, as returned by
        :func:`determine_energy_offsets <calorine.nep.determine_energy_offsets>`.

    Returns
    -------
    A new list of :class:`Atoms <ase.Atoms>` objects, in the same order as
    :attr:`structures`, with corrected target energies. The input :attr:`structures`
    are not modified.
    """
    missing_species = {
        s for atoms in structures for s in atoms.get_chemical_symbols()} - offsets.keys()
    if missing_species:
        raise ValueError(
            f'offsets is missing the following species found in structures: '
            f'{sorted(missing_species)}')

    corrected = []
    for atoms in structures:
        new_atoms = atoms.copy()
        results = atoms.calc.results if atoms.calc is not None else {}
        properties = {}
        if 'energy' in results:
            counts = Counter(atoms.get_chemical_symbols())
            shift = sum(counts.get(s, 0) * offsets[s] for s in counts)
            properties['energy'] = atoms.get_potential_energy() - shift
        if 'forces' in results:
            properties['forces'] = atoms.get_forces()
        if 'stress' in results:
            properties['stress'] = atoms.get_stress()
        new_atoms.calc = SinglePointCalculator(new_atoms, **properties)
        corrected.append(new_atoms)
    return corrected
