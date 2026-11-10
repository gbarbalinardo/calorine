/*
    Copyright 2022 Zheyong Fan, Junjie Wang, Eric Lindgren
    This file is part of NEP_CPU.
    NEP_CPU is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    NEP_CPU is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with NEP_CPU.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
A CPU implementation of the neuroevolution potential (NEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).
------------------------------------------------------------------------------*/

#pragma once
#include <vector>

// pbc[3] tells whether the box is periodic along each of its three vectors. A direction that is
// not periodic has no images.

// Returns the positions, stored as all x, then all y, then all z, moved into the cell by
// lattice vectors along the periodic directions. box holds the cell in the layout of the NEP
// class.
std::vector<double> wrap_positions(
  const int N, const double* box, const bool* pbc, const std::vector<double>& position);

void find_neighbor_list_small_box(
  const double rc_radial,
  const double rc_angular,
  const int N,
  const int MN, 
  const std::vector<double>& box,
  const bool* pbc,
  const std::vector<double>& position,
  int* num_cells,
  double* ebox,
  std::vector<int>& g_NN_radial,
  std::vector<int>& g_NL_radial,
  std::vector<int>& g_NN_angular,
  std::vector<int>& g_NL_angular,
  std::vector<double>& r12);

// Builds the lists like find_neighbor_list_small_box, with as many neighbors per atom as the
// structure has. MN is the number of neighbors per atom that the buffers hold, which is raised
// where needed and never lowered, and the buffers are resized to N * MN.
void find_growing_neighbor_list_small_box(
  const double rc_radial,
  const double rc_angular,
  const int N,
  int& MN,
  const std::vector<double>& box,
  const bool* pbc,
  const std::vector<double>& position,
  int* num_cells,
  double* ebox,
  std::vector<int>& g_NN_radial,
  std::vector<int>& g_NL_radial,
  std::vector<int>& g_NN_angular,
  std::vector<int>& g_NL_angular,
  std::vector<double>& r12);
