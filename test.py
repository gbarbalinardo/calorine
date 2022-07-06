from ase import Atoms
from calorine.nepy import \
    get_descriptors, CPUNEP

atoms = Atoms('PbTe',
              positions=[[0, 0, 0], [0, 0, 1.1]],
              cell=[20, 20, 20])
descriptors = get_descriptors(
    atoms, potential_filename='tests/nep_models/PbTe_NEP3.txt', debug=True)

calculator = CPUNEP('nep.txt')
atoms.set_calculator(calculator)
e = atoms.get_potential_energy()
