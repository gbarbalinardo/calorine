#include "nepy.h"
#include "nep_utilities.h"
#include "nep.cpp"
#include "nep.h"
#include "neighbor_nep.cpp"
#include "neighbor_nep.h"
#include "ewald_nep.cpp"
#include "ewald_nep.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

using namespace std;
namespace py = pybind11;

static void _requireSize(const char *what, std::size_t got, std::size_t expected) {
  /**
   @brief Checks the length of an argument.
   @details Throws if an argument does not have the length that the number of
   atoms of the NEPY object implies. The buffers of the object are allocated
   once and cannot be resized, so a caller that wants a different number of
   atoms has to create a new object.
   @param what        Name of the argument, used in the error message.
   @param got         Length of the argument that was passed.
   @param expected    Length that the argument must have.
  */
  if (got != expected) {
    throw std::runtime_error(std::string("Expected ") + std::to_string(expected) +
                             " " + what + ", got " + std::to_string(got) +
                             ". The number of atoms of a NEPY object is fixed"
                             " when the object is created.");
  }
}

static void _requireFinitePositions(const std::vector<double> &positions) {
  /**
   @brief Checks that every position component is finite.
   @details The neighbor search drops an atom with a NaN coordinate without an error.
   @param positions   Positions in the layout that NEPY stores.
  */
  for (const double component : positions) {
    if (!std::isfinite(component)) {
      throw std::invalid_argument("The positions must be finite.");
    }
  }
}

static void _requireValidCell(const std::vector<double> &cell) {
  /**
   @brief Checks that the cell has a finite, positive volume and faces of finite area.
   @details The neighbor search divides by the volume and by the face areas, and
   converts the resulting cell thicknesses to integer counts.
   @param cell        Cell in the layout that NEPY stores.
  */
  const double volume = get_volume(cell.data());
  bool is_valid = std::isfinite(volume) && volume > 0.0;
  for (int d = 0; d < 3; ++d) {
    is_valid = is_valid && std::isfinite(get_area(d, cell.data()));
  }
  if (!is_valid) {
    throw std::invalid_argument("The cell must have a finite, positive volume and faces of"
                                " finite area.");
  }
}

NEPY::NEPY(const std::string &model_filename, int N_atoms,
           std::vector<double> cell, std::vector<std::string> atom_symbols,
           std::vector<double> positions, std::vector<double> masses)
    : nep(model_filename), model_filename(model_filename) {
  /**
   @brief Wrapper class for NEP3 in nep.cpp.
   @details This class wraps the setup functionality of the NEP3 class in
   nep.cpp.
   @param model_filename   Path to the NEP model (/path/nep.txt).
   @param N_atoms              The number of atoms in the structure.
   @param cell                 The cell vectors for the structure.
   @param atom_symbols         The atomic symbol for each atom in the structure.
   @param positions            The position for each atom in the structure.
   @param masses               The mass for each atom in the structure.
  */
  if (N_atoms <= 0) {
    throw std::invalid_argument("The number of atoms must be positive, got " +
                                std::to_string(N_atoms) + ".");
  }
  _requireSize("cell components", cell.size(), 9);
  _requireSize("atom symbols", atom_symbols.size(), (std::size_t)N_atoms);
  _requireSize("position components", positions.size(), (std::size_t)N_atoms * 3);
  _requireSize("masses", masses.size(), (std::size_t)N_atoms);
  _requireFinitePositions(positions);
  _requireValidCell(cell);

  atom.N = N_atoms;
  atom.position = positions;
  atom.mass = masses;
  atom.cell = cell;
  atom.type.resize(atom.N);

  // the symbols of the model as its reader normalized them
  _convertAtomTypeNEPIndex(atom.N, atom_symbols, nep.element_list, atom.type);
}

std::vector<double> NEPY::getDescriptors() {
  /**
   @brief Get NEP descriptors.
   @details Calculates NEP descriptors for a given structure and NEP model.
   The temperature input of a temperature model, stored last, is left out.
  */
  std::vector<double> descriptor(atom.N * nep.annmb.dim);
  nep.find_descriptor(atom.type, atom.cell, atom.position, descriptor);
  if (nep.paramb.model_type == 3) {
    descriptor.resize(atom.N * (nep.annmb.dim - 1));
  }
  return descriptor;
}

std::vector<double> NEPY::getLatentSpace() {
  /**
   @brief Get the NEP latent space.
   @details Calculates the latent space of a NEP model, i.e., the activations
   after the first layer.
  */
  std::vector<double> latent(atom.N * nep.annmb.num_neurons1);
  nep.find_latent_space(atom.type, atom.cell, atom.position, latent);
  return latent;
}

std::vector<double> NEPY::getDipole() {
  /**
   @brief Get dipole.
   @details Calculates the dipole (a vector of length 3) for the whole box.
  */
  std::vector<double> dipole(3);
  nep.find_dipole(atom.type, atom.cell, atom.position, dipole);
  return dipole;
}

void NEPY::_getCenterOfMass(std::vector<double> center_of_mass) {
  /**
   @brief Computes the center of mass for current atoms object.
   @details Computes the center of mass (COM) for the structure with positions
   defined by atom.position. The COM will be written as a three vector, with
   in the order [x_component, y_component, z_component].
   @param center_of_mass      Vector to hold the center of mass.
  */

  double total_mass = 0.0;
  for (int i = 0; i < atom.N; i++) {
    // positions are in order [x1, ..., xN, y1, ..., yN, z1, ..., zN]
    center_of_mass[0] += atom.position[i] * atom.mass[i];
    center_of_mass[1] += atom.position[i + atom.N] * atom.mass[i];
    center_of_mass[2] += atom.position[i + 2 * atom.N] * atom.mass[i];
    total_mass += atom.mass[i];
  }
  center_of_mass[0] /= total_mass;
  center_of_mass[1] /= total_mass;
  center_of_mass[2] /= total_mass;
}

std::vector<double> NEPY::getDipoleGradient(double displacement, int method,
                                            double charge) {
  /**
   @brief Get dipole gradient through finite differences.
   @details Calculates the dipole gradient, a (N_atoms, 3, 3) tensor for the
   gradients dµ_k/dr_ij, for atom i, Cartesian direction j (x, y, z) and dipole
   moment component k. Mode is either forward difference (method=0) or first
   or second order central difference (method=1 and method=2 respectively).
   Before computing the gradient the dipoles are corrected using the center of
   mass and the total system charge, supplied via the parameter `charge`.
   @param displacement        Displacement in Å.
   @param method              0 or 1, corresponding to forward or central
   differences.
   @param charge              Total system charge, used to correct dipoles.
  */
  const int N_cartesian = 3;
  const int N_components = 3;
  const int values_per_atom = N_cartesian * N_components;

  std::vector<double> dipole_gradient(atom.N * 3 * 3);

  // Compute the total mass - need this for the corrections to COM
  double M = 0.0;
  for (int i = 0; i < atom.N; i++) {
    M += atom.mass[i];
  }

  // Displace a copy, so that an evaluation that throws leaves atom.position
  // unchanged.
  std::vector<double> positions(atom.position);

  if (method == 0) {
    // For forward differences we save the first dipole with no displacement
    std::vector<double> dipole(3);
    nep.find_dipole(atom.type, atom.cell, positions, dipole);

    // Correct original dipole
    std::vector<double> center_of_mass(3);
    _getCenterOfMass(center_of_mass);
    for (int i = 0; i < 3; i++) {
      dipole[i] += charge * center_of_mass[i];
    }

    // dipole vectors are zeroed in find_dipole, can be allocated here
    std::vector<double> dipole_forward(3);

    // Positions are in order [x1, ..., xN, y1, ..., yN, ...]
    int index = 0;
    double old_position = 0.0;
    double old_center_of_mass = 0.0;
    const double displacement_over_M = displacement / M;
    const double one_over_displacement = 1.0 / displacement;

    for (int i = 0; i < N_cartesian; i++) {
      for (int j = 0; j < atom.N; j++) {
        index = atom.N * i + j; // idx of position to change
        old_position = positions[index];
        positions[index] += displacement;
        // center of mass gest moved by +h/N*m_j in the same direction
        old_center_of_mass = center_of_mass[i];
        center_of_mass[i] += displacement_over_M * atom.mass[j];

        nep.find_dipole(atom.type, atom.cell, positions, dipole_forward);

        for (int k = 0; k < N_components; k++) {
          dipole_gradient[i * N_components + j * values_per_atom + k] =
              ((dipole_forward[k] + charge * center_of_mass[k]) - dipole[k]) *
              one_over_displacement;
        }
        // Restore positions
        positions[index] = old_position;
        center_of_mass[i] = old_center_of_mass;
      }
    }
  } else if (method == 1) {
    // For central differences we need both forwards and backwards displacements

    // dipole vectors are zeroed in find_dipole, can be allocated here
    std::vector<double> dipole_forward(3);
    std::vector<double> dipole_backward(3);

    // use center of mass to correct for permanent dipole
    std::vector<double> center_of_mass_forward(3);
    _getCenterOfMass(center_of_mass_forward);
    std::vector<double> center_of_mass_backward(center_of_mass_forward);

    // Positions are in order [x1, ..., xN, y1, ..., yN, ...]
    int index = 0;
    double old_position = 0.0;
    double old_center_of_mass = 0.0;
    const double displacement_over_M = displacement / M;
    const double one_over_two_displacements = 0.5 / displacement;

    for (int i = 0; i < N_cartesian; i++) {
      for (int j = 0; j < atom.N; j++) {
        index = atom.N * i + j; // idx of position to change
        old_position = positions[index];
        old_center_of_mass = center_of_mass_forward[i];

        // Forward displacement
        positions[index] += displacement;
        // center of mass gest moved by +h/N in the same direction
        center_of_mass_forward[i] += displacement_over_M * atom.mass[j];
        nep.find_dipole(atom.type, atom.cell, positions, dipole_forward);

        // Backwards displacement
        positions[index] -= 2 * displacement; // +h - 2h = -h
        center_of_mass_backward[i] -= displacement_over_M * atom.mass[j];
        nep.find_dipole(atom.type, atom.cell, positions, dipole_backward);

        for (int k = 0; k < N_components; k++) {
          dipole_gradient[i * N_components + j * values_per_atom + k] =
              ((dipole_forward[k] + charge * center_of_mass_forward[k]) -
               (dipole_backward[k] + charge * center_of_mass_backward[k])) *
              one_over_two_displacements;
        }
        // Restore positions
        positions[index] = old_position;
        center_of_mass_forward[i] = old_center_of_mass;
        center_of_mass_backward[i] = old_center_of_mass;
      }
    }
  } else if (method == 2) {
    // Second order central differences
    // Need to compute four dipoles for each structure, yielding an error O(h^4)
    // Coefficients are defined here:
    // https://en.wikipedia.org/wiki/Finite_difference_coefficient#Central_finite_difference

    // dipole vectors are zeroed in find_dipole, can be allocated here
    std::vector<double> dipole_forward_one_h(3);
    std::vector<double> dipole_forward_two_h(3);
    std::vector<double> dipole_backward_one_h(3);
    std::vector<double> dipole_backward_two_h(3);

    // use center of mass to correct for permanent dipole
    std::vector<double> center_of_mass_forward_one_h(3);
    _getCenterOfMass(center_of_mass_forward_one_h);
    std::vector<double> center_of_mass_forward_two_h(
        center_of_mass_forward_one_h);
    std::vector<double> center_of_mass_backward_one_h(
        center_of_mass_forward_one_h);
    std::vector<double> center_of_mass_backward_two_h(
        center_of_mass_forward_one_h);

    // Positions are in order [x1, ..., xN, y1, ..., yN, ...]
    int index = 0;
    double old_position = 0.0;
    double old_center_of_mass = 0.0;
    const double displacement_over_M = displacement / M;
    const double one_over_displacement =
        1.0 / displacement; // coefficients are scaled properly

    const double c0 = -1.0 / 12.0; // coefficient for 2h
    const double c1 = 2.0 / 3.0;   // coefficient for h
    for (int i = 0; i < N_cartesian; i++) {
      for (int j = 0; j < atom.N; j++) {
        index = atom.N * i + j; // idx of position to change
        old_position = positions[index];
        old_center_of_mass = center_of_mass_forward_one_h[i];

        // --- Forward displacement
        // Step one displacement forward
        positions[index] += displacement; // + h
        center_of_mass_forward_one_h[i] +=
            displacement_over_M * atom.mass[j]; // center of mass gets moved by
                                                // +h/N in the same direction
        nep.find_dipole(atom.type, atom.cell, positions,
                        dipole_forward_one_h);
        // Step two displacements forward
        positions[index] += displacement; // + 2h total
        center_of_mass_forward_two_h[i] +=
            2 * displacement_over_M *
            atom.mass[j]; // center of mass gest moved by
                          // +2h/N in the same direction
        nep.find_dipole(atom.type, atom.cell, positions,
                        dipole_forward_two_h);

        // --- Backwards displacement
        positions[index] -= 3 * displacement; // 2h - 3h = -h
        center_of_mass_backward_one_h[i] -= displacement_over_M * atom.mass[j];
        nep.find_dipole(atom.type, atom.cell, positions,
                        dipole_backward_one_h);

        positions[index] -= displacement; // -h - h = -2h
        center_of_mass_backward_two_h[i] -=
            2 * displacement_over_M * atom.mass[j];
        nep.find_dipole(atom.type, atom.cell, positions,
                        dipole_backward_two_h);

        for (int k = 0; k < N_components; k++) {
          dipole_gradient[i * N_components + j * values_per_atom + k] =
              (c0 * (dipole_forward_two_h[k] +
                     charge * center_of_mass_forward_two_h[k]) +
               c1 * (dipole_forward_one_h[k] +
                     charge * center_of_mass_forward_one_h[k]) -
               c1 * (dipole_backward_one_h[k] +
                     charge * center_of_mass_backward_one_h[k]) -
               c0 * (dipole_backward_two_h[k] +
                     charge * center_of_mass_backward_two_h[k])) *
              one_over_displacement;
        }
        // Restore positions
        positions[index] = old_position;
        center_of_mass_forward_one_h[i] = old_center_of_mass;
        center_of_mass_forward_two_h[i] = old_center_of_mass;
        center_of_mass_backward_one_h[i] = old_center_of_mass;
        center_of_mass_backward_two_h[i] = old_center_of_mass;
      }
    }
  }
  // dipole gradient component d_x refers to cartesian direction x
  // x1 refers to x position of atom 1
  // order: [dx_x1, dy_x1, dz_x1,
  //         dx_y1, dy_y1, dz_y1,
  //         dx_z1, dy_z1, dz_z1,
  //         ...
  //         dx_zN, dy_zN, dz_zN]
  return dipole_gradient;
}

std::vector<double> NEPY::getPolarizability() {

  /**
   @brief Get polarizability.
   @details Calculates the polarizability (a 2-tensor, represented as vector of
   length 9) for the whole box.
   Output order is pxx pxy pxz pyx pyy pyz pzx pzy pzz.
  */
  std::vector<double> polarizability(6);
  nep.find_polarizability(atom.type, atom.cell, atom.position, polarizability);
  return polarizability;
}

std::vector<double> NEPY::getPolarizabilityGradient(double displacement, std::vector<int> components) {
  /**
   @brief Get polarizability gradient through finite differences.
   @details Calculates the polarizability gradient, a (N_atoms, 3, 6) tensor for the
   gradients dp_k/dr_ij, for atom i, Cartesian direction j (x, y, z) and polarizability
   component k, using second order finite differences.
   @param displacement        Displacement in Å.
  */
  const int N_cartesian = 3;
  const int N_components = 6;
  std::vector<double> polarizability_gradient(atom.N * N_cartesian * N_components);

  // Second order central differences
  // Need to compute four dipoles for each structure, yielding an error O(h^4)
  // Coefficients are defined here:
  // https://en.wikipedia.org/wiki/Finite_difference_coefficient#Central_finite_difference

  // Compute polarizability for forward displacement
  const int values_per_atom = N_cartesian * N_components;

  // polarizability vectors are zeroed in find_polarizability, can be allocated here
  std::vector<double> polarizability_forward_one_h(6);
  std::vector<double> polarizability_forward_two_h(6);
  std::vector<double> polarizability_backward_one_h(6);
  std::vector<double> polarizability_backward_two_h(6);

  // Displace a copy, so that an evaluation that throws leaves atom.position
  // unchanged.
  std::vector<double> positions(atom.position);

  // Positions are in order [x1, ..., xN, y1, ..., yN, ...]
  int index = 0;
  double old_position = 0.0;
  const double one_over_displacement =
      1.0 / displacement; // coefficients are scaled properly

  const double c0 = -1.0 / 12.0; // coefficient for 2h
  const double c1 = 2.0 / 3.0;   // coefficient for h
  for (int i = 0; i < N_cartesian; i++) {
    if (std::count(components.begin(), components.end(), i) == 0) {
      // if i is not present in components to calculate, skip this iteration
      continue;
    }
    for (int j = 0; j < atom.N; j++) {
      // Positions have order x1, ..., xN, y1,...,yN, z1,...,zN
      index = atom.N * i + j; // idx of position to change
      old_position = positions[index];

      // --- Forward displacement
      // Step one displacement forward
      positions[index] += displacement; // + h
      nep.find_polarizability(atom.type, atom.cell, positions,
                      polarizability_forward_one_h);
      // Step two displacements forward
      positions[index] += displacement; // + 2h total
      nep.find_polarizability(atom.type, atom.cell, positions,
                      polarizability_forward_two_h);

      // --- Backwards displacement
      positions[index] -= 3 * displacement; // 2h - 3h = -h
      nep.find_polarizability(atom.type, atom.cell, positions,
                      polarizability_backward_one_h);

      positions[index] -= displacement; // -h - h = -2h
      nep.find_polarizability(atom.type, atom.cell, positions,
                      polarizability_backward_two_h);

      // --- Compute gradient ---
      for (int k = 0; k < N_components; k++) {
        polarizability_gradient[i * N_components + j * values_per_atom + k] =
            (c0 * polarizability_forward_two_h[k] +
             c1 * polarizability_forward_one_h[k] -
             c1 * polarizability_backward_one_h[k] -
             c0 * polarizability_backward_two_h[k]) *
            one_over_displacement;
      }
      // Restore positions
      positions[index] = old_position;
    }
  }
  // polarizability gradient component p_x refers to cartesian direction x
  // x1 refers to x position of atom 1
  // order: [pxx_x1, pyy_x1, pzz_x1, pxy_x1, pyz_x1, pzx_x1
  //         pxx_y2, pyy_y1, pzz_y1, pxy_y1, pyz_y1, pzx_y1
  //         pxx_z2, pyy_z1, pzz_z1, pxy_z1, pyz_z1, pzx_z1
  //         ...
  //         pxx_zN, pyy_zN, pzz_zN, pxy_zN, pyz_zN, pzx_zN]
  return polarizability_gradient;
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>>
NEPY::getPotentialForcesAndVirials() {
  /**
   @brief Calculate potential, forces, and virials.
   @details Calculates potential energy, forces, and virials for a given
   structure and NEP model.
  */
  std::vector<double> potential(atom.N);
  std::vector<double> force(atom.N * 3);
  std::vector<double> virial(atom.N * 9);
  nep.compute(atom.type, atom.cell, atom.position, potential, force, virial);
  return std::make_tuple(potential, force, virial);
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>>
NEPY::getPotentialForcesAndVirialsWithDFTD3(const std::string &functional,
                                            double potential_cutoff,
                                            double coordination_number_cutoff) {
  /**
   @brief Calculate potential, forces, and virials with the DFT-D3 dispersion correction.
   @details Calculates potential energy, forces, and virials for a given structure and NEP
   model, and adds the DFT-D3 dispersion correction with Becke-Johnson damping.
   @param functional Exchange-correlation functional the correction is parameterized for.
   @param potential_cutoff Cutoff for the dispersion potential in Angstrom.
   @param coordination_number_cutoff Cutoff for the coordination numbers in Angstrom.
  */
  std::vector<double> potential(atom.N);
  std::vector<double> force(atom.N * 3);
  std::vector<double> virial(atom.N * 9);
  nep.compute_with_dftd3(functional, potential_cutoff, coordination_number_cutoff, atom.type,
                         atom.cell, atom.position, potential, force, virial);
  return std::make_tuple(potential, force, virial);
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>
NEPY::getPotentialForcesVirialsAndCharges() {
  /**
   @brief Calculate potential, forces, virials, and charges.
   @details Calculates potential energy, forces, virials, and charges for a given
   structure and qNEP model.
  */
  std::vector<double> potential(atom.N);
  std::vector<double> force(atom.N * 3);
  std::vector<double> virial(atom.N * 9);
  std::vector<double> charge(atom.N);
  std::vector<double> bec(atom.N * 9);
  nep.compute(atom.type, atom.cell, atom.position, potential, force, virial, charge, bec);
  return std::make_tuple(potential, force, virial, charge, bec);
}

void NEPY::_convertAtomTypeNEPIndex(int N,
                                    std::vector<std::string> atom_symbols,
                                    std::vector<std::string> model_atom_symbols,
                                    std::vector<int> &type) {
  /**
   @brief Converts atom species to NEP index.
   @details Converts atomic species to indicies, which are used in NEP.
   @param atom_symbols        List of atom symbols.
   @param model_atom_symbols  List of atom symbols used in the model.
   @param type                List of indices corresponding to atom type.
  */
  for (int n = 0; n < N; n++) {
    // Convert atom type to index for consistency with nep.txt
    // (model_filename)
    std::string atom_symbol = atom_symbols[n];
    bool is_allowed_element = false;
    for (int t = 0; (unsigned)t < model_atom_symbols.size(); ++t) {
      if (atom_symbol == model_atom_symbols[t]) {
        type[n] = t;
        is_allowed_element = true;
        break;
      }
    }
    if (!is_allowed_element) {
      throw std::invalid_argument("Atom type " + atom_symbol +
                                  " not used in the given NEP model.");
    }
  }
}

void NEPY::setPositions(std::vector<double> positions) {
  /**
   @brief Sets positions.
   @details Sets the positions of the atoms object.
   Also updates the center of mass.
   @param positions           List of positions.
  */
  _requireSize("position components", positions.size(), (std::size_t)atom.N * 3);
  _requireFinitePositions(positions);
  for (int i = 0; i < atom.N * 3; i++) {
    atom.position[i] = positions[i];
  }
}

void NEPY::setCell(std::vector<double> cell) {
  /**
   @brief Sets cell.
   @details Sets the cell of the atoms object.
   @param Cell                Cell vectors.
  */
  _requireSize("cell components", cell.size(), 9);
  _requireValidCell(cell);
  for (int i = 0; i < 9; i++) {
    atom.cell[i] = cell[i];
  }
}

void NEPY::setPbc(std::vector<bool> pbc) {
  /**
   @brief Sets the periodic boundary conditions.
   @details A direction that is not periodic has no periodic images.
   @param pbc                 Whether the cell is periodic along each cell vector.
  */
  _requireSize("pbc components", pbc.size(), 3);
  for (int d = 0; d < 3; d++) {
    nep.pbc[d] = pbc[d];
  }
}

void NEPY::setMasses(std::vector<double> masses) {
  /**
   @brief Sets masses.
   @details Sets the masses of the atoms object.
   @param Cell                Atom masses.
  */
  _requireSize("masses", masses.size(), (std::size_t)atom.N);
  for (int i = 0; i < atom.N; i++) {
    atom.mass[i] = masses[i];
  }
}

void NEPY::setTemperature(double temperature) {
  /**
   @brief Sets the temperature.
   @details Sets the temperature input of a temperature model.
   @param temperature         Temperature in K.
  */
  if (nep.paramb.model_type != 3) {
    throw std::invalid_argument("Only a temperature model takes a temperature.");
  }
  nep.paramb.temperature = temperature;
}

void NEPY::setSymbols(std::vector<std::string> atom_symbols) {
  /**
   @brief Sets symbols.
   @details Sets the symbols of the atoms object from the ones used in the
   model.
   @param atom_symbols        List of symbols.
  */
  _requireSize("atom symbols", atom_symbols.size(), (std::size_t)atom.N);
  // the symbols of the model as its reader normalized them
  _convertAtomTypeNEPIndex(atom.N, atom_symbols, nep.element_list, atom.type);
}

void checkDFTD3Functional(const std::string &functional) {
  /**
   @brief Check that the DFT-D3 correction has parameters for a functional.
   @details Runs the parameter lookup of a calculation, which throws std::invalid_argument,
   raised in Python as ValueError, for an unsupported functional.
   @param functional Exchange-correlation functional, in any case.
  */
  find_dftd3_parameters(functional);
}

PYBIND11_MODULE(_nepy, m) {
  m.doc() = "Pybind11 interface for NEP";
  m.def("check_dftd3_functional", &checkDFTD3Functional,
        "Raise ValueError unless the DFT-D3 correction has parameters for the functional",
        py::arg("functional"));
  py::class_<NEPY>(m, "NEPY")
      .def(py::init<const std::string &, int, std::vector<double>,
                    std::vector<std::string>, std::vector<double>,
                    std::vector<double>>(),
           py::arg("model_filename"), py::arg("N_atoms"), py::arg("cell"),
           py::arg("atom_symbols"), py::arg("positions"), py::arg("masses"),
           py::call_guard<py::scoped_ostream_redirect,
                          py::scoped_estream_redirect>())
      .def("set_positions", &NEPY::setPositions, "Set atom positions",
           py::arg("positions"))
      .def("set_cell", &NEPY::setCell, "Set cell", py::arg("cell"))
      .def("set_pbc", &NEPY::setPbc, "Set periodic boundary conditions", py::arg("pbc"))
      .def("set_masses", &NEPY::setMasses, "Set masses", py::arg("masses"))
      .def("set_temperature", &NEPY::setTemperature, "Set temperature",
           py::arg("temperature"))
      .def("set_symbols", &NEPY::setSymbols, "Set atom symbols",
           py::arg("atom_symbols"))
      .def("get_descriptors", &NEPY::getDescriptors, "Get descriptors")
      .def("get_dipole", &NEPY::getDipole, "Get dipole")
      .def("get_dipole_gradient", &NEPY::getDipoleGradient, "Get dipole gradient",
           py::arg("displacement"), py::arg("method"), py::arg("charge"))
      .def("get_polarizability", &NEPY::getPolarizability, "Get polarizability")
      .def("get_polarizability_gradient", &NEPY::getPolarizabilityGradient, "Get polarizability gradient",
           py::arg("displacement"), py::arg("components"))
      .def("get_latent_space", &NEPY::getLatentSpace, "Get latent space")
      .def("get_potential_forces_and_virials",
           &NEPY::getPotentialForcesAndVirials,
           "Get potential, forces, and virials")
      .def("get_potential_forces_and_virials_with_dftd3",
           &NEPY::getPotentialForcesAndVirialsWithDFTD3,
           "Get potential, forces, and virials with the DFT-D3 dispersion correction",
           py::arg("functional"), py::arg("potential_cutoff"),
           py::arg("coordination_number_cutoff"))
      .def("get_potential_forces_virials_and_charges",
           &NEPY::getPotentialForcesVirialsAndCharges,
           "Get potential, forces, virials, and charges");
}
