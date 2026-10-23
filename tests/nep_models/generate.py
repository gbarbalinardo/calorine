"""Generates the temperature models and the models with two hidden layers in this directory.

Each model is trained for 100 generations on eight rattled four-atom Au-Cu cells, and its
``nep.txt``, ``nep.restart`` and ``nep.in`` are copied here as ``<name>.txt``,
``<name>.restart`` and ``<name>.in``.
The potentials are fitted to EMT energies, forces and stresses, the dipole and polarizability
models to random targets, and the temperature models carry a ``temperature=`` value per
structure.

The script needs the ``nep`` executable of GPUMD (https://github.com/brucefan1983/GPUMD).
The files in this directory were generated with GPUMD at commit ``2c93346f``.
It runs ``nep``, or the value of the ``CALORINE_NEP_COMMAND`` environment variable if set, on a
GPU. Run it from anywhere, for example from the root of the repository::

    CALORINE_NEP_COMMAND=/path/to/GPUMD/nep python tests/nep_models/generate.py

Pass model names as arguments to generate a subset.
The training is stochastic, so the weights differ from run to run.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from calorine.env import calorine_getenv

COMMON_PARAMETERS = """version 4
type 2 Au Cu
cutoff 4 4
n_max 2 2
basis_size 4 4
l_max 4 0 0
generation 100
batch 10
"""

MODELS = {
    'nep4_temperature_AuCu': dict(model_type=3, neuron='3', zbl=False, target='energy'),
    'nep4_zbl_temperature_AuCu': dict(model_type=3, neuron='3', zbl=True, target='energy'),
    'nep4_two_layers_AuCu': dict(model_type=0, neuron='4 3', zbl=False, target='energy'),
    'nep4_zbl_two_layers_AuCu': dict(model_type=0, neuron='4 3', zbl=True, target='energy'),
    'nep4_dipole_two_layers_AuCu': dict(model_type=1, neuron='4 3', zbl=False, target='dipole'),
    'nep4_polarizability_two_layers_AuCu': dict(model_type=2, neuron='4 3', zbl=False,
                                                target='pol'),
}


def get_structures(target: str, with_temperature: bool) -> list:
    """Returns the training structures with targets of the given kind."""
    rng = np.random.default_rng(7)
    structures = []
    for k in range(8):
        structure = bulk('Cu', 'fcc', a=3.6 + 0.03 * k, cubic=True)
        structure.symbols[k % 4] = 'Au'
        if k % 2:
            structure.symbols[(k + 1) % 4] = 'Au'
        structure.rattle(0.05, seed=k)
        if target == 'energy':
            structure.calc = EMT()
            structure.calc = SinglePointCalculator(
                structure, energy=structure.get_potential_energy(),
                forces=structure.get_forces(), stress=structure.get_stress())
        elif target == 'dipole':
            structure.info['dipole'] = ' '.join(f'{v:.6f}' for v in rng.normal(size=3))
        else:
            polarizability = rng.normal(size=(3, 3))
            polarizability = polarizability + polarizability.T + 10 * np.eye(3)
            structure.info['pol'] = ' '.join(f'{v:.6f}' for v in polarizability.ravel())
        if with_temperature:
            structure.info['temperature'] = 100.0 * (k + 1)
        structures.append(structure)
    return structures


def generate(name: str) -> None:
    """Trains the model `name` and copies its files next to this script."""
    settings = MODELS[name]
    parameters = COMMON_PARAMETERS
    if settings['model_type']:
        parameters = f'model_type {settings["model_type"]}\n' + parameters
    if settings['zbl']:
        parameters += 'zbl 2\n'
    parameters += f'neuron {settings["neuron"]}\n'
    structures = get_structures(settings['target'], settings['model_type'] == 3)

    with tempfile.TemporaryDirectory() as directory:
        run_directory = Path(directory)
        (run_directory / 'nep.in').write_text(parameters)
        write(run_directory / 'train.xyz', structures, format='extxyz',
              write_results=settings['target'] == 'energy')
        result = subprocess.run([calorine_getenv('NEP_COMMAND')], cwd=run_directory,
                                capture_output=True, text=True)
        if result.returncode != 0 or 'Finished running nep.' not in result.stdout:
            raise RuntimeError(f'nep failed for {name}:\n{result.stdout}{result.stderr}')
        destination = Path(__file__).parent
        for source, suffix in [('nep.txt', '.txt'), ('nep.restart', '.restart'),
                               ('nep.in', '.in')]:
            shutil.copy(run_directory / source, destination / f'{name}{suffix}')


if __name__ == '__main__':
    for name in sys.argv[1:] or MODELS:
        generate(name)
        print(f'Generated {name}')
