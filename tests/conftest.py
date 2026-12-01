import numpy as np
from ase import Atoms

from calorine.nep import get_descriptors, read_model


def latent_space_reference(structure: Atoms, model_filename: str) -> np.ndarray:
    """Reference function for computing the latent space representation of a structure.

    NEP4 has one network per species, so each atom's descriptor is run through the
    network of its own species rather than a single shared one.
    """
    potential = read_model(model_filename)
    d = get_descriptors(structure, model_filename=model_filename)
    symbols = structure.get_chemical_symbols()
    z1 = np.zeros((len(structure), potential.n_neuron))
    for i, s in enumerate(symbols):
        w0 = potential.ann_parameters[s]['w0']
        b0 = potential.ann_parameters[s]['b0']
        w1 = potential.ann_parameters[s]['w1']
        z0 = w0 @ d[i]
        a0 = np.tanh(z0 - b0[:, 0])
        z1[i] = a0 * w1[0]

    return z1
