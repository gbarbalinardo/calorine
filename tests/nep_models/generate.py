"""Generates the temperature models in this directory.

Each model is trained for 100 generations on eight rattled four-atom Au-Cu cells, and its
``nep.txt``, ``nep.restart`` and ``nep.in`` are copied here as ``<name>.txt``,
``<name>.restart`` and ``<name>.in``.
The models are fitted to EMT energies, forces and stresses, and each structure carries a
``temperature=`` value.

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

from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from calorine.env import calorine_getenv

COMMON_PARAMETERS = """model nep_temperature
version 4
type 2 Au Cu
cutoff 4 4
n_max 2 2
basis_size 4 4
l_max 4 0 0
generation 100
batch 10
neuron 3
"""

MODELS = {
    'nep4_temperature_AuCu': dict(zbl=False),
    'nep4_zbl_temperature_AuCu': dict(zbl=True),
}


def get_structures() -> list:
    """Returns the training structures."""
    structures = []
    for k in range(8):
        structure = bulk('Cu', 'fcc', a=3.6 + 0.03 * k, cubic=True)
        structure.symbols[k % 4] = 'Au'
        if k % 2:
            structure.symbols[(k + 1) % 4] = 'Au'
        structure.rattle(0.05, seed=k)
        structure.calc = EMT()
        structure.calc = SinglePointCalculator(
            structure, energy=structure.get_potential_energy(),
            forces=structure.get_forces(), stress=structure.get_stress())
        structure.info['temperature'] = 100.0 * (k + 1)
        structures.append(structure)
    return structures


def generate(name: str) -> None:
    """Trains the model `name` and copies its files next to this script."""
    parameters = COMMON_PARAMETERS
    if MODELS[name]['zbl']:
        parameters += 'zbl 2\n'
    structures = get_structures()

    with tempfile.TemporaryDirectory() as directory:
        run_directory = Path(directory)
        (run_directory / 'nep.in').write_text(parameters)
        write(run_directory / 'train.xyz', structures, format='extxyz')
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
