import os
from collections.abc import Iterable

import numpy as np

from ase.calculators.calculator import FileIOCalculator
from ase.io import read, write
from ase.units import GPa


class GPUMD(FileIOCalculator):
    command = 'gpumd < PREFIX.txt > /dev/null'
    implemented_properties = ['energy', 'forces', 'stress']

    def __init__(self, potential_filename, species=None,
                 maximum_neighbors=None, cutoff=8,
                 directory='.', label='gpumd', atoms=None, command=command,
                 prefix='to_run'):
        """ASE interface to GPUMD.

        Parameters
        ----------
        potential_filename : str
            Path to nep.txt potential
        maximum_neighbors: int
            Maximum number of neighbors any atom can ever have (not relevant when
            using force constant potentials)
        cutoff: float
            Initial cutoff distance used for building the neighbor list (not
            relevant when using force constant potentials)
        """
        FileIOCalculator.__init__(self, directory=directory, label=label,
                                  atoms=atoms)

        # If the potential file is missing we should abort immediately
        # such that we can provide a more clear error message
        # (otherwise the code would fail without telling what is wrong). 
        if not os.path.exists(potential_filename):
            raise FileNotFoundError(f'{potential_filename} does not exist.')

        # Use path to potential relative to the run directory
        self.potential_filename = os.path.relpath(
            os.path.abspath(potential_filename), start=self.directory)

        self.species = species
        self.maximum_neighbors = maximum_neighbors
        self.cutoff = cutoff
        self.prefix = prefix

    def write_input(self, atoms, properties=None, system_changes=None):
        self._clean()
        FileIOCalculator.write_input(self, atoms, properties, system_changes)
        write(os.path.join(self.directory, 'xyz.in'), atoms, format='gpumd',
              species=self.species,
              maximum_neighbors=self.maximum_neighbors,
              cutoff=self.cutoff)  # TODO: Review these parameters
        self._write_single_point_calculation_runfile()
        self._write_jobfile()

    def _write_single_point_calculation_runfile(self):
        """Single point calculations can be done by performing a one-step
        molecular dynamics simulation in GPUMD. This function writes the
        corresponding input file."""
        parameters = dict(dump_thermo=1,
                          dump_force=1,
                          velocity=1e-24, # 1 microkelvin
                          time_step=1e-6, # 1 zeptosecond
                          ensemble=['nvt_lan', 1e-24, 1e-24, 1000],  # for some reason NVE does not yield stresses for some configurations
                          run=1)
        self._write_runfile(parameters=parameters)

    def _write_runfile(self, parameters):
        """Write run.in file to define input parameters for MD simulation.

        Parameters
        ----------
        parameters : dict
            Defines all key-value pairs used in run.in file
            (see GPUMD documentation for a complete list).
            Values can be either floats, integers, or lists/tuples.
        """
        with open(os.path.join(self.directory, 'run.in'), 'w') as f:
            # Custom potential is allowed but normally it can be deduced
            if 'potential' not in parameters:
                f.write(f'potential {self.potential_filename} ')
                for i in range(len(self.species)):
                    f.write(f'{i} ')
                f.write('\n')
            # Write all keywords with parameter(s)
            for key, val in parameters.items():
                f.write(f'{key} ')
                if isinstance(val, Iterable):
                    for v in val:
                        f.write(f'{v} ')
                else:
                    f.write(f'{val}')
                f.write('\n')

    def _write_jobfile(self):
        """Writes the file needed to start GPUMD
        (number of directories and paths)."""
        filename = os.path.join(self.directory, self.prefix + '.txt')
        with open(filename, 'w') as f:
            f.write('1\n')  # Number of jobs
            f.write('.')

    def _read_potential_energy_and_stresses(self):
        """Reads potential energy (third column of last line in thermo.out) and stresses."""
        data = np.loadtxt(os.path.join(self.directory, 'thermo.out'))
        if len(data.shape) == 1:
            line = data
        else:
            line = data[-1, :]
        self.results['energy'] = line[2]
        stress = [v for v in line[3:6]]
        stress.extend([0, 0, 0])  # no off-diagonal stress components from GPUMD atm
        self.results['stress'] = -GPa * np.array(stress)
        if np.any(np.isnan(stress)) or np.isnan(self.results['energy']):
            raise ValueError(f'Failed to extract energy and/or stresses:\n {line}')

    def _read_forces(self):
        """Reads forces (the last snapshot in force.out) in eV/A"""
        data = np.loadtxt(os.path.join(self.directory, 'force.out'))
        self.results['forces'] = data[-len(self.atoms):, :]

    def read_results(self):
        self._read_potential_energy_and_stresses()
        self._read_forces()
        self._clean()

    def _clean(self):
        for fname in ['run.in', 'thermo.out', 'to_run.txt', 'xyz.in', 'force.out']:
            try:
                os.remove(f'{self.directory}/{fname}')
            except FileNotFoundError:
                pass
