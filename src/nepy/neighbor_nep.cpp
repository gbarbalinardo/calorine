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

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace
{

// The builders count every neighbor but write only the first MN, the buffer size per atom.
int get_max_neighbor_count(
  const int N, const std::vector<int>& g_NN_radial, const std::vector<int>& g_NN_angular)
{
  int needed = 0;
  for (int n1 = 0; n1 < N; ++n1) {
    needed = std::max(needed, std::max(g_NN_radial[n1], g_NN_angular[n1]));
  }
  return needed;
}

double get_area_one_direction(const double* a, const double* b)
{
  double s1 = a[1] * b[2] - a[2] * b[1];
  double s2 = a[2] * b[0] - a[0] * b[2];
  double s3 = a[0] * b[1] - a[1] * b[0];
  return sqrt(s1 * s1 + s2 * s2 + s3 * s3);
}

double get_area(const int d, const double* cpu_h)
{
  double area;
  double a[3] = {cpu_h[0], cpu_h[3], cpu_h[6]};
  double b[3] = {cpu_h[1], cpu_h[4], cpu_h[7]};
  double c[3] = {cpu_h[2], cpu_h[5], cpu_h[8]};
  if (d == 0) {
    area = get_area_one_direction(b, c);
  } else if (d == 1) {
    area = get_area_one_direction(c, a);
  } else {
    area = get_area_one_direction(a, b);
  }
  return area;
}

double get_det(const double* cpu_h)
{
  return cpu_h[0] * (cpu_h[4] * cpu_h[8] - cpu_h[5] * cpu_h[7]) +
         cpu_h[1] * (cpu_h[5] * cpu_h[6] - cpu_h[3] * cpu_h[8]) +
         cpu_h[2] * (cpu_h[3] * cpu_h[7] - cpu_h[4] * cpu_h[6]);
}

double get_volume(const double* cpu_h) { return std::abs(get_det(cpu_h)); }

void get_inverse(double* cpu_h)
{
  cpu_h[9] = cpu_h[4] * cpu_h[8] - cpu_h[5] * cpu_h[7];
  cpu_h[10] = cpu_h[2] * cpu_h[7] - cpu_h[1] * cpu_h[8];
  cpu_h[11] = cpu_h[1] * cpu_h[5] - cpu_h[2] * cpu_h[4];
  cpu_h[12] = cpu_h[5] * cpu_h[6] - cpu_h[3] * cpu_h[8];
  cpu_h[13] = cpu_h[0] * cpu_h[8] - cpu_h[2] * cpu_h[6];
  cpu_h[14] = cpu_h[2] * cpu_h[3] - cpu_h[0] * cpu_h[5];
  cpu_h[15] = cpu_h[3] * cpu_h[7] - cpu_h[4] * cpu_h[6];
  cpu_h[16] = cpu_h[1] * cpu_h[6] - cpu_h[0] * cpu_h[7];
  cpu_h[17] = cpu_h[0] * cpu_h[4] - cpu_h[1] * cpu_h[3];
  double det = get_det(cpu_h);
  for (int n = 9; n < 18; n++) {
    cpu_h[n] /= det;
  }
}

// The neighbor count of an atom, an int, can reach the number of atoms times the number of
// periodic images.
void require_countable_images(const double number_of_images, const int N)
{
  if (!(number_of_images <= double(std::numeric_limits<int>::max()) / N)) {
    throw std::invalid_argument(
      "The cell is too thin for the cutoff, since the neighbor search of one atom would cover "
      "more than " + std::to_string(std::numeric_limits<int>::max()) +
      " periodic images of atoms.");
  }
}

// A direction that is not periodic has a single image, as in get_expanded_box of GPUMD.
bool get_expanded_box(
  const double rc, const double* box, const bool* pbc, int* num_cells, double* ebox)
{
  double volume = get_volume(box);
  double longest_vector = 0.0;
  for (int d = 0; d < 3; ++d) {
    longest_vector = std::max(
      longest_vector, sqrt(box[d] * box[d] + box[d + 3] * box[d + 3] + box[d + 6] * box[d + 6]));
  }
  // Positions pass through the inverse of the cell, which loses about the ratio of the longest
  // vector to the thickness in relative precision, also along a direction that is not periodic.
  const double min_relative_thickness = 1e-6;
  double thickness[3];
  double counts[3];
  for (int d = 0; d < 3; ++d) {
    thickness[d] = volume / get_area(d, box);
    if (!(thickness[d] >= min_relative_thickness * longest_vector)) {
      throw std::invalid_argument(
        "The cell is too thin along direction " + std::to_string(d) +
        ": its thickness is below 1e-6 times its longest vector.");
    }
    // The ratio underflows to zero for a cutoff near the smallest positive double.
    counts[d] = pbc[d] ? std::max(1.0, ceil(2.0 * rc / thickness[d])) : 1.0;
  }
  // A single atom bounds the counts to the range of an int.
  require_countable_images(counts[0] * counts[1] * counts[2], 1);

  bool is_small_box = false;
  for (int d = 0; d < 3; ++d) {
    num_cells[d] = int(counts[d]);
    if (pbc[d] && thickness[d] <= 2.5 * rc) {
      is_small_box = true;
    }
  }

  ebox[0] = box[0] * num_cells[0];
  ebox[3] = box[3] * num_cells[0];
  ebox[6] = box[6] * num_cells[0];
  ebox[1] = box[1] * num_cells[1];
  ebox[4] = box[4] * num_cells[1];
  ebox[7] = box[7] * num_cells[1];
  ebox[2] = box[2] * num_cells[2];
  ebox[5] = box[5] * num_cells[2];
  ebox[8] = box[8] * num_cells[2];

  get_inverse(ebox);

  return is_small_box;
}

// A single subtraction keeps the cost independent of how many cell lengths the coordinate spans.
// The comparison skips the call to std::round, which is not inlined, for the common case.
void applyMicOne(double& x12)
{
  if (std::abs(x12) > 0.5) {
    x12 -= std::round(x12);
  }
}

void apply_mic_small_box(
  const double* ebox, const bool* pbc, double& x12, double& y12, double& z12)
{
  double sx12 = ebox[9] * x12 + ebox[10] * y12 + ebox[11] * z12;
  double sy12 = ebox[12] * x12 + ebox[13] * y12 + ebox[14] * z12;
  double sz12 = ebox[15] * x12 + ebox[16] * y12 + ebox[17] * z12;
  if (pbc[0]) {
    applyMicOne(sx12);
  }
  if (pbc[1]) {
    applyMicOne(sy12);
  }
  if (pbc[2]) {
    applyMicOne(sz12);
  }
  x12 = ebox[0] * sx12 + ebox[1] * sy12 + ebox[2] * sz12;
  y12 = ebox[3] * sx12 + ebox[4] * sy12 + ebox[5] * sz12;
  z12 = ebox[6] * sx12 + ebox[7] * sy12 + ebox[8] * sz12;
}

// Along a direction that is not periodic an atom outside the cell is placed in the first or the
// last bin. Two atoms within the cutoff are then still at most two bins apart.
void findCell(
  const double* box,
  const bool* pbc,
  const double* thickness,
  const double* r,
  const double* binsPerLength,
  const int* numCells,
  int* cell)
{
  double s[3];
  s[0] = box[9] * r[0] + box[10] * r[1] + box[11] * r[2];
  s[1] = box[12] * r[0] + box[13] * r[1] + box[14] * r[2];
  s[2] = box[15] * r[0] + box[16] * r[1] + box[17] * r[2];
  for (int d = 0; d < 3; ++d) {
    const double bin = floor(s[d] * thickness[d] * binsPerLength[d]);
    if (pbc[d]) {
      cell[d] = bin;
      if (cell[d] < 0)
        cell[d] += numCells[d];
      if (cell[d] >= numCells[d])
        cell[d] -= numCells[d];
    } else {
      cell[d] = static_cast<int>(std::min(std::max(bin, 0.0), numCells[d] - 1.0));
    }
  }
  cell[3] = cell[0] + numCells[0] * (cell[1] + numCells[1] * cell[2]);
}

void applyPbcOne(double& sx) { sx -= std::floor(sx); }

void applyPbc(
  const int N, const double* box, const bool* pbc, double* x, double* y, double* z)
{
  for (int n = 0; n < N; ++n) {
    double sx = box[9] * x[n] + box[10] * y[n] + box[11] * z[n];
    double sy = box[12] * x[n] + box[13] * y[n] + box[14] * z[n];
    double sz = box[15] * x[n] + box[16] * y[n] + box[17] * z[n];
    if (pbc[0]) {
      applyPbcOne(sx);
    }
    if (pbc[1]) {
      applyPbcOne(sy);
    }
    if (pbc[2]) {
      applyPbcOne(sz);
    }
    x[n] = box[0] * sx + box[1] * sy + box[2] * sz;
    y[n] = box[3] * sx + box[4] * sy + box[5] * sz;
    z[n] = box[6] * sx + box[7] * sy + box[8] * sz;
  }
}

} // namespace

std::vector<double> wrap_positions(
  const int N, const double* box, const bool* pbc, const std::vector<double>& position)
{
  std::vector<double> wrapped(position);
  double box_with_inverse[18];
  std::copy(box, box + 9, box_with_inverse);
  get_inverse(box_with_inverse);
  applyPbc(N, box_with_inverse, pbc, wrapped.data(), wrapped.data() + N, wrapped.data() + N * 2);
  return wrapped;
}

namespace
{

int find_neighbor_list_large_box(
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
  std::vector<double>& r12)
{
  const std::size_t size_x12 = static_cast<std::size_t>(N) * MN;
  std::vector<double> position_copy(position);
  double* g_x = position_copy.data();
  double* g_y = position_copy.data() + N;
  double* g_z = position_copy.data() + N * 2;
  double* g_x12_radial = r12.data();
  double* g_y12_radial = r12.data() + size_x12;
  double* g_z12_radial = r12.data() + size_x12 * 2;
  double* g_x12_angular = r12.data() + size_x12 * 3;
  double* g_y12_angular = r12.data() + size_x12 * 4;
  double* g_z12_angular = r12.data() + size_x12 * 5;

  applyPbc(N, ebox, pbc, g_x, g_y, g_z);

  const double cutoffInverse = 2.0 / rc_radial;
  double thickness[3];
  double volume = get_volume(box.data());
  thickness[0] = volume / get_area(0, box.data());
  thickness[1] = volume / get_area(1, box.data());
  thickness[2] = volume / get_area(2, box.data());

  int numCells[4];
  double binsPerLength[3] = {cutoffInverse, cutoffInverse, cutoffInverse};

  // A cell far larger than the cutoff holds more bins of half the cutoff than memory allows.
  // Wider bins keep the search over two bins on either side complete, as long as there are at
  // least five bins along each direction.
  const double max_cells = std::max(1.0e6, 8.0 * N);
  double count[3];
  double total_cells = 1.0;
  for (int d = 0; d < 3; ++d) {
    count[d] = floor(thickness[d] * cutoffInverse);
    // A direction that is not periodic may be thinner than a bin.
    if (!pbc[d]) {
      count[d] = std::max(1.0, count[d]);
    }
    total_cells *= count[d];
  }
  if (total_cells > max_cells) {
    // A direction that a common reduction would take below five bins is held at five, and the
    // other directions share what remains of max_cells.
    // A direction that is not periodic and has fewer than five bins keeps its count, since its
    // bins must not become narrower.
    // A count that is infinite, for a cutoff near the smallest positive double, gives a ratio
    // that is not a number and is held at five as well.
    bool held[3] = {false, false, false};
    double reduction = 1.0;
    while (true) {
      double budget = max_cells;
      double product = 1.0;
      int free_directions = 0;
      for (int d = 0; d < 3; ++d) {
        if (held[d]) {
          budget /= std::min(count[d], 5.0);
        } else {
          product *= count[d];
          ++free_directions;
        }
      }
      if (free_directions == 0) {
        break;
      }
      // A reduction of at least one keeps every bin at least half the cutoff wide.
      reduction = std::max(1.0, pow(product / budget, 1.0 / free_directions));
      bool changed = false;
      for (int d = 0; d < 3; ++d) {
        if (!held[d] && !(count[d] / reduction >= 5.0)) {
          held[d] = true;
          changed = true;
        }
      }
      if (!changed) {
        break;
      }
    }
    for (int d = 0; d < 3; ++d) {
      count[d] = held[d] ? std::min(count[d], 5.0) : floor(count[d] / reduction);
      binsPerLength[d] = count[d] / thickness[d];
    }
  }
  for (int d = 0; d < 3; ++d) {
    numCells[d] = static_cast<int>(count[d]);
  }

  numCells[3] = numCells[0] * numCells[1] * numCells[2];
  int cell[4];

  std::vector<int> cellCount(numCells[3], 0);
  std::vector<int> cellCountSum(numCells[3], 0);

  for (int n = 0; n < N; ++n) {
    const double r[3] = {g_x[n], g_y[n], g_z[n]};
    findCell(ebox, pbc, thickness, r, binsPerLength, numCells, cell);
    ++cellCount[cell[3]];
  }

  for (int i = 1; i < numCells[3]; ++i) {
    cellCountSum[i] = cellCountSum[i - 1] + cellCount[i - 1];
  }

  std::fill(cellCount.begin(), cellCount.end(), 0);

  std::vector<int> cellContents(N, 0);

  for (int n = 0; n < N; ++n) {
    const double r[3] = {g_x[n], g_y[n], g_z[n]};
    findCell(ebox, pbc, thickness, r, binsPerLength, numCells, cell);
    cellContents[cellCountSum[cell[3]] + cellCount[cell[3]]] = n;
    ++cellCount[cell[3]];
  }

  for (int n1 = 0; n1 < N; ++n1) {
    int count_radial = 0;
    int count_angular = 0;
    const double r1[3] = {g_x[n1], g_y[n1], g_z[n1]};
    findCell(ebox, pbc, thickness, r1, binsPerLength, numCells, cell);
    // Along a direction that is not periodic there is no bin beyond the first and the last,
    // as in get_neighbor_cell_offset_range of GPUMD.
    int offset_min[3];
    int offset_max[3];
    for (int d = 0; d < 3; ++d) {
      offset_min[d] = pbc[d] ? -2 : std::max(-2, -cell[d]);
      offset_max[d] = pbc[d] ? 2 : std::min(2, numCells[d] - 1 - cell[d]);
    }
    for (int k = offset_min[2]; k <= offset_max[2]; ++k) {
      for (int j = offset_min[1]; j <= offset_max[1]; ++j) {
        for (int i = offset_min[0]; i <= offset_max[0]; ++i) {
          int neighborCell = cell[3] + (k * numCells[1] + j) * numCells[0] + i;
          if (cell[0] + i < 0)
            neighborCell += numCells[0];
          if (cell[0] + i >= numCells[0])
            neighborCell -= numCells[0];
          if (cell[1] + j < 0)
            neighborCell += numCells[1] * numCells[0];
          if (cell[1] + j >= numCells[1])
            neighborCell -= numCells[1] * numCells[0];
          if (cell[2] + k < 0)
            neighborCell += numCells[3];
          if (cell[2] + k >= numCells[2])
            neighborCell -= numCells[3];

          for (int m = 0; m < cellCount[neighborCell]; ++m) {
            const int n2 = cellContents[cellCountSum[neighborCell] + m];
            if (n1 != n2) {
              double x12 = g_x[n2] - r1[0];
              double y12 = g_y[n2] - r1[1];
              double z12 = g_z[n2] - r1[2];
              apply_mic_small_box(ebox, pbc, x12, y12, z12);
              const double distance_square = x12 * x12 + y12 * y12 + z12 * z12;
              if (distance_square < rc_radial * rc_radial) {
                if (count_radial < MN) {
                  const std::size_t index = static_cast<std::size_t>(count_radial) * N + n1;
                  g_NL_radial[index] = n2;
                  g_x12_radial[index] = x12;
                  g_y12_radial[index] = y12;
                  g_z12_radial[index] = z12;
                }
                count_radial++;
              }
              if (distance_square < rc_angular * rc_angular) {
                if (count_angular < MN) {
                  const std::size_t index = static_cast<std::size_t>(count_angular) * N + n1;
                  g_NL_angular[index] = n2;
                  g_x12_angular[index] = x12;
                  g_y12_angular[index] = y12;
                  g_z12_angular[index] = z12;
                }
                count_angular++;
              }
            }
          }
        }
      }
    }
    g_NN_radial[n1] = count_radial;
    g_NN_angular[n1] = count_angular;
  }

  return get_max_neighbor_count(N, g_NN_radial, g_NN_angular);
}

// Returns the largest number of neighbors of any atom.
int find_neighbor_list(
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
  std::vector<double>& r12)
{
  bool is_small_box = get_expanded_box(rc_radial, box.data(), pbc, num_cells, ebox);
  require_countable_images(double(num_cells[0]) * num_cells[1] * num_cells[2], N);

  if (!is_small_box) {
    return find_neighbor_list_large_box(
      rc_radial, rc_angular, N, MN, box, pbc, position, num_cells, ebox, g_NN_radial, g_NL_radial,
      g_NN_angular, g_NL_angular, r12);
  }

  const std::size_t size_x12 = static_cast<std::size_t>(N) * MN;
  // The image vectors added below are lost to rounding next to a coordinate many cell lengths
  // away.
  const std::vector<double> position_copy = wrap_positions(N, box.data(), pbc, position);
  const double* g_x = position_copy.data();
  const double* g_y = position_copy.data() + N;
  const double* g_z = position_copy.data() + N * 2;
  double* g_x12_radial = r12.data();
  double* g_y12_radial = r12.data() + size_x12;
  double* g_z12_radial = r12.data() + size_x12 * 2;
  double* g_x12_angular = r12.data() + size_x12 * 3;
  double* g_y12_angular = r12.data() + size_x12 * 4;
  double* g_z12_angular = r12.data() + size_x12 * 5;

#if defined(_OPENMP)
#pragma omp parallel for
#endif
  for (int n1 = 0; n1 < N; ++n1) {
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    int count_radial = 0;
    int count_angular = 0;
    for (int n2 = 0; n2 < N; ++n2) {
      for (int ia = 0; ia < num_cells[0]; ++ia) {
        for (int ib = 0; ib < num_cells[1]; ++ib) {
          for (int ic = 0; ic < num_cells[2]; ++ic) {
            if (ia == 0 && ib == 0 && ic == 0 && n1 == n2) {
              continue; // exclude self
            }

            double delta[3];
            delta[0] = box[0] * ia + box[1] * ib + box[2] * ic;
            delta[1] = box[3] * ia + box[4] * ib + box[5] * ic;
            delta[2] = box[6] * ia + box[7] * ib + box[8] * ic;

            double x12 = g_x[n2] + delta[0] - x1;
            double y12 = g_y[n2] + delta[1] - y1;
            double z12 = g_z[n2] + delta[2] - z1;

            apply_mic_small_box(ebox, pbc, x12, y12, z12);

            double distance_square = x12 * x12 + y12 * y12 + z12 * z12;
            if (distance_square < rc_radial * rc_radial) {
              if (count_radial < MN) {
                const std::size_t index = static_cast<std::size_t>(count_radial) * N + n1;
                g_NL_radial[index] = n2;
                g_x12_radial[index] = x12;
                g_y12_radial[index] = y12;
                g_z12_radial[index] = z12;
              }
              count_radial++;
            }
            if (distance_square < rc_angular * rc_angular) {
              if (count_angular < MN) {
                const std::size_t index = static_cast<std::size_t>(count_angular) * N + n1;
                g_NL_angular[index] = n2;
                g_x12_angular[index] = x12;
                g_y12_angular[index] = y12;
                g_z12_angular[index] = z12;
              }
              count_angular++;
            }
          }
        }
      }
    }
    g_NN_radial[n1] = count_radial;
    g_NN_angular[n1] = count_angular;
  }

  return get_max_neighbor_count(N, g_NN_radial, g_NN_angular);
}

} // namespace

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
  std::vector<double>& r12)
{
  const int needed = find_neighbor_list(
    rc_radial, rc_angular, N, MN, box, pbc, position, num_cells, ebox, g_NN_radial, g_NL_radial,
    g_NN_angular, g_NL_angular, r12);
  if (needed > MN) {
    throw std::runtime_error(
      "An atom has " + std::to_string(needed) +
      " neighbors within the cutoff, which exceeds the " + std::to_string(MN) +
      " neighbors per atom that the neighbor list holds. Reduce the cutoff.");
  }
}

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
  std::vector<double>& r12)
{
  int capacity = MN;
  while (true) {
    g_NN_radial.resize(N);
    g_NL_radial.resize(static_cast<std::size_t>(N) * capacity);
    g_NN_angular.resize(N);
    g_NL_angular.resize(static_cast<std::size_t>(N) * capacity);
    r12.resize(static_cast<std::size_t>(N) * capacity * 6);
    // MN changes only once the buffers hold it, so a failed allocation leaves it as it was.
    MN = capacity;
    const int needed = find_neighbor_list(
      rc_radial, rc_angular, N, MN, box, pbc, position, num_cells, ebox, g_NN_radial, g_NL_radial,
      g_NN_angular, g_NL_angular, r12);
    if (needed <= MN) {
      return;
    }
    capacity = needed;
  }
}
