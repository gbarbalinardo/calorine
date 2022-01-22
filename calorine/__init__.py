# -*- coding: utf-8 -*-
"""
Main module of the calorine package.
"""

from .io import (convert_gpumd_run_to_traj,
                 read_kappa,
                 read_thermo,
                 read_settings,
                 read_xyz,
                 write_xyz)
from .ase_calculator import GPUMD_NEP

__project__ = 'calorine'
__description__ = 'Some like it hot'
__copyright__ = '2022'
__license__ = 'Mozilla Public License 2.0 (MPL 2.0)'
__version__ = '0.1'
__maintainer__ = 'The calorine developers team'
__status__ = 'Stable'
__url__ = 'http://calorine.materialsmodeling.org/'

__all__ = ['convert_gpumd_run_to_traj',
           'GPUMD_NEP',
           'read_thermo',
           'read_kappa',
           'read_settings',
           'read_xyz',
           'write_xyz']
