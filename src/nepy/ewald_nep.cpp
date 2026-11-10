/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
The k-space part of the Ewald summation
------------------------------------------------------------------------------*/

#include "ewald_nep.h"
#include "neighbor_nep.h"
#include <cmath>
#include <vector>

namespace {

// The Ewald sum applies to a structure periodic in all three directions.
const bool all_periodic[3] = {true, true, true};
const double K_C_SP_ = 14.399645; // 1/(4*PI*epsilon_0)

void cross_product(const double a[3], const double b[3], double c[3])
{
  c[0] =  a[1] * b [2] - a[2] * b [1];
  c[1] =  a[2] * b [0] - a[0] * b [2];
  c[2] =  a[0] * b [1] - a[1] * b [0];
}

double get_area(const double* a, const double* b)
{
  const double s1 = a[1] * b[2] - a[2] * b[1];
  const double s2 = a[2] * b[0] - a[0] * b[2];
  const double s3 = a[0] * b[1] - a[1] * b[0];
  return sqrt(s1 * s1 + s2 * s2 + s3 * s3);
}

void find_structure_factor(
  const int num_kpoints,
  const int N,
  const double* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const double* g_kx,
  const double* g_ky,
  const double* g_kz,
  double* g_S_real,
  double* g_S_imag)
{
  for (int nk = 0; nk < num_kpoints; ++nk) {
    double S_real = 0.0;
    double S_imag = 0.0;
    for (int n = 0; n < N; ++n) {
      double kr = g_kx[nk] * double(g_x[n]) + g_ky[nk] * double(g_y[n]) + g_kz[nk] * double(g_z[n]);
      const double charge = g_charge[n];
      double sin_kr = sin(kr);
      double cos_kr = cos(kr);
      S_real += charge * cos_kr;
      S_imag -= charge * sin_kr;
    }
    g_S_real[nk] = S_real;
    g_S_imag[nk] = S_imag;
  }
}

void find_force_charge_reciprocal_space(
  const int N,
  const int num_kpoints,
  const double alpha_factor,
  const double* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const double* g_kx,
  const double* g_ky,
  const double* g_kz,
  const double* g_G,
  const double* g_S_real,
  const double* g_S_imag,
  double* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  for (int n = 0; n < N; ++n) {
    const double q = g_charge[n];
    double temp_energy_sum = 0.0;
    double temp_virial_sum[6] = {0.0};
    double temp_force_sum[3] = {0.0};
    double temp_D_real_sum = 0.0;
    for (int nk = 0; nk < num_kpoints; ++nk) {
      const double kx = g_kx[nk];
      const double ky = g_ky[nk];
      const double kz = g_kz[nk];
      const double kr = kx * g_x[n] + ky * g_y[n] + kz * g_z[n];
      const double G = g_G[nk];
      const double S_real = g_S_real[nk];
      const double S_imag = g_S_imag[nk];
      double sin_kr = sin(kr);
      double cos_kr = cos(kr);
      const double imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
      const double GSE = G * (S_real * cos_kr - S_imag * sin_kr);
      const double qGSE = q * GSE;
      temp_energy_sum += qGSE;
      const double alpha_k_factor = 2.0 * alpha_factor + 2.0 / (kx * kx + ky * ky + kz * kz);
      temp_virial_sum[0] += qGSE * (1.0 - alpha_k_factor * kx * kx); // xx
      temp_virial_sum[1] += qGSE * (1.0 - alpha_k_factor * ky * ky); // yy
      temp_virial_sum[2] += qGSE * (1.0 - alpha_k_factor * kz * kz); // zz
      temp_virial_sum[3] -= qGSE * (alpha_k_factor * kx * ky); // xy
      temp_virial_sum[4] -= qGSE * (alpha_k_factor * ky * kz); // yz
      temp_virial_sum[5] -= qGSE * (alpha_k_factor * kz * kx); // zx
      temp_D_real_sum += GSE;
      temp_force_sum[0] += kx * imag_term;
      temp_force_sum[1] += ky * imag_term;
      temp_force_sum[2] += kz * imag_term;
    }
    g_pe[n] += K_C_SP_ * temp_energy_sum;
    g_virial[n + 0 * N] += K_C_SP_ * temp_virial_sum[0];
    g_virial[n + 1 * N] += K_C_SP_ * temp_virial_sum[3];
    g_virial[n + 2 * N] += K_C_SP_ * temp_virial_sum[5];
    g_virial[n + 3 * N] += K_C_SP_ * temp_virial_sum[3];
    g_virial[n + 4 * N] += K_C_SP_ * temp_virial_sum[1];
    g_virial[n + 5 * N] += K_C_SP_ * temp_virial_sum[4];
    g_virial[n + 6 * N] += K_C_SP_ * temp_virial_sum[5];
    g_virial[n + 7 * N] += K_C_SP_ * temp_virial_sum[4];
    g_virial[n + 8 * N] += K_C_SP_ * temp_virial_sum[2];
    g_D_real[n] = 2.0 * K_C_SP_ * temp_D_real_sum;
    const double charge_factor = K_C_SP_ * 2.0 * q;
    g_fx[n] += charge_factor * temp_force_sum[0];
    g_fy[n] += charge_factor * temp_force_sum[1];
    g_fz[n] += charge_factor * temp_force_sum[2];
  }
}

// The dispersion energy is sum_k G(k) |S(k)|^2 with S(k) = sum_n sqrt(C6_n) exp(-i k r_n).
// Writing |S(k)|^2 as sum_n sqrt(C6_n) (S_real cos(k r_n) - S_imag sin(k r_n)) splits it into
// per-atom contributions, which is what a calculator reporting per-atom stresses needs.
// The total over all atoms is the same as the structure-level sum that
// find_force_vdw_long_range in src/main_nep/common/nep_long_range.cu of GPUMD 2c93346f evaluates.
// The per-atom values differ: GPUMD divides the sum over k equally among the atoms, for the
// energy and the virial alike.
//
// The k points include k = 0, and the r = 0 self interaction that S(k) contains is removed
// per atom after the sum, as in GPUMD.
//
// The cost is one pass over the k points per atom, and the number of k points grows with the
// volume V, so this term costs O(N V). At fixed density that is O(N^2), where the rest of the
// model costs O(N).
void find_force_vdw_reciprocal_space(
  const int N,
  const int num_kpoints,
  const double alpha,
  const double* g_c6_sqrt,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const double* g_kx,
  const double* g_ky,
  const double* g_kz,
  const double* g_G,
  const double* g_G_virial,
  const double* g_S_real,
  const double* g_S_imag,
  double* g_D_C6,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  const double alpha_sixth = alpha * alpha * alpha * alpha * alpha * alpha;
  for (int n = 0; n < N; ++n) {
    const double c6_sqrt = g_c6_sqrt[n];
    double temp_energy_sum = 0.0;
    double temp_virial_sum[6] = {0.0};
    double temp_force_sum[3] = {0.0};
    double temp_D_C6_sum = 0.0;
    for (int nk = 0; nk < num_kpoints; ++nk) {
      const double kx = g_kx[nk];
      const double ky = g_ky[nk];
      const double kz = g_kz[nk];
      const double kr = kx * g_x[n] + ky * g_y[n] + kz * g_z[n];
      const double G = g_G[nk];
      const double H = g_G_virial[nk];
      const double S_real = g_S_real[nk];
      const double S_imag = g_S_imag[nk];
      const double sin_kr = sin(kr);
      const double cos_kr = cos(kr);
      const double imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
      const double SE = S_real * cos_kr - S_imag * sin_kr;
      const double GSE = G * SE;
      // share of |S(k)|^2 that belongs to atom n, so that sum_n SS_n = |S(k)|^2
      const double SS_n = c6_sqrt * SE;
      const double GSS = G * SS_n;
      const double HSS = H * SS_n;
      temp_energy_sum += GSS;
      temp_virial_sum[0] += GSS - HSS * kx * kx; // xx
      temp_virial_sum[1] += GSS - HSS * ky * ky; // yy
      temp_virial_sum[2] += GSS - HSS * kz * kz; // zz
      temp_virial_sum[3] -= HSS * kx * ky;       // xy
      temp_virial_sum[4] -= HSS * ky * kz;       // yz
      temp_virial_sum[5] -= HSS * kz * kx;       // xz
      temp_D_C6_sum += GSE;
      temp_force_sum[0] += kx * imag_term;
      temp_force_sum[1] += ky * imag_term;
      temp_force_sum[2] += kz * imag_term;
    }
    g_pe[n] += temp_energy_sum + alpha_sixth * c6_sqrt * c6_sqrt / 12.0;
    g_virial[n + 0 * N] += temp_virial_sum[0];
    g_virial[n + 1 * N] += temp_virial_sum[3];
    g_virial[n + 2 * N] += temp_virial_sum[5];
    g_virial[n + 3 * N] += temp_virial_sum[3];
    g_virial[n + 4 * N] += temp_virial_sum[1];
    g_virial[n + 5 * N] += temp_virial_sum[4];
    g_virial[n + 6 * N] += temp_virial_sum[5];
    g_virial[n + 7 * N] += temp_virial_sum[4];
    g_virial[n + 8 * N] += temp_virial_sum[2];
    g_D_C6[n] = 2.0 * temp_D_C6_sum + alpha_sixth * c6_sqrt / 6.0;
    const double c6_factor = 2.0 * c6_sqrt;
    g_fx[n] += c6_factor * temp_force_sum[0];
    g_fy[n] += c6_factor * temp_force_sum[1];
    g_fz[n] += c6_factor * temp_force_sum[2];
  }
}

}

EwaldNep::EwaldNep()
{
  // nothing
}

EwaldNep::~EwaldNep()
{
  // nothing
}

void EwaldNep::initialize(const double alpha_input)
{
  alpha = alpha_input;
  alpha_factor = 0.25 / (alpha * alpha);
}

// Collects the reciprocal-lattice vectors inside the cutoff sphere and returns 2 pi / det,
// the prefactor that both G(k) expressions need. The Coulomb sum leaves out k = 0, while the
// dispersion sum includes it.
double EwaldNep::find_k_points(const double* box, const bool include_k_zero)
{
  double a1[3] = {0.0};
  double a2[3] = {0.0};
  double a3[3] = {0.0};
  double det = box[0] * (box[4] * box[8] - box[5] * box[7]) +
    box[1] * (box[5] * box[6] - box[3] * box[8]) +
    box[2] * (box[3] * box[7] - box[4] * box[6]);
  a1[0] = box[0];
  a1[1] = box[3];
  a1[2] = box[6];
  a2[0] = box[1];
  a2[1] = box[4];
  a2[2] = box[7];
  a3[0] = box[2];
  a3[1] = box[5];
  a3[2] = box[8];
  double b1[3] = {0.0};
  double b2[3] = {0.0};
  double b3[3] = {0.0};
  cross_product(a2, a3, b1);
  cross_product(a3, a1, b2);
  cross_product(a1, a2, b3);

  const double two_pi = 6.283185307179586;
  const double two_pi_over_det = two_pi / det;
  for (int d = 0; d < 3; ++d) {
    b1[d] *= two_pi_over_det;
    b2[d] *= two_pi_over_det;
    b3[d] *= two_pi_over_det;
  }

  const double volume_k = two_pi * two_pi * two_pi / std::abs(det);
  int n1_max = alpha * two_pi * get_area(b2, b3) / volume_k;
  int n2_max = alpha * two_pi * get_area(b3, b1) / volume_k;
  int n3_max = alpha * two_pi * get_area(b1, b2) / volume_k;
  double ksq_max = two_pi * two_pi * alpha * alpha;

  kx.clear();
  ky.clear();
  kz.clear();

  for (int n1 = 0; n1 <= n1_max; ++n1) {
    for (int n2 = - n2_max; n2 <= n2_max; ++n2) {
      for (int n3 = - n3_max; n3 <= n3_max; ++n3) {
        const int nsq = n1 * n1 + n2 * n2 + n3 * n3;
        if (nsq == 0 && !include_k_zero) continue;
        if ((n1 == 0 && n2 < 0) || (n1 == 0 && n2 == 0 && n3 < 0)) continue;
        const double kx_temp = n1 * b1[0] + n2 * b2[0] + n3 * b3[0];
        const double ky_temp = n1 * b1[1] + n2 * b2[1] + n3 * b3[1];
        const double kz_temp = n1 * b1[2] + n2 * b2[2] + n3 * b3[2];
        const double ksq = kx_temp * kx_temp + ky_temp * ky_temp + kz_temp * kz_temp;
        if (ksq < ksq_max) {
          kx.emplace_back(kx_temp);
          ky.emplace_back(ky_temp);
          kz.emplace_back(kz_temp);
        }
      }
    }
  }

  num_kpoints = int(kx.size());
  S_real.resize(num_kpoints);
  S_imag.resize(num_kpoints);
  return two_pi_over_det;
}

void EwaldNep::find_k_and_G(const double* box)
{
  const double two_pi_over_det = find_k_points(box, false);
  G.resize(num_kpoints);
  for (int nk = 0; nk < num_kpoints; ++nk) {
    const double ksq = kx[nk] * kx[nk] + ky[nk] * ky[nk] + kz[nk] * kz[nk];
    G[nk] = 2.0 * fabs(two_pi_over_det) / ksq * exp(-ksq * alpha_factor);
  }
}

// G(k) and its virial companion H(k) = -2 dG/d(k^2) for the r^-6 dispersion sum.
// Mirrors find_k_and_G in src/main_nep/nep_vdw/nep_vdw.cu of GPUMD 2c93346f.
void EwaldNep::find_k_and_G_vdw(const double* box)
{
  const double two_pi_over_det = find_k_points(box, true);
  G.resize(num_kpoints);
  G_virial.resize(num_kpoints);
  const double sqrt_pi = 1.77245385090551603;
  const double prefactor = fabs(two_pi_over_det) * sqrt_pi / 24.0;
  for (int nk = 0; nk < num_kpoints; ++nk) {
    const double ksq = kx[nk] * kx[nk] + ky[nk] * ky[nk] + kz[nk] * kz[nk];
    if (ksq == 0.0) {
      // k = 0 enters once, where every other k stands for the pair +k and -k
      G[nk] = -fabs(two_pi_over_det) * sqrt_pi * alpha * alpha * alpha / 12.0;
      G_virial[nk] = 0.0;
      continue;
    }
    const double k = sqrt(ksq);
    const double b2 = ksq * alpha_factor;
    const double b = sqrt(b2);
    const double exp_b2 = exp(-b2);
    const double erfc_b = erfc(b);
    G[nk] = prefactor * (-k * ksq * (sqrt_pi * erfc_b + (0.5 / b2 - 1.0) * exp_b2 / b));
    G_virial[nk] = prefactor * (3.0 * k * (sqrt_pi * erfc_b - exp_b2 / b));
  }
}

void EwaldNep::find_force(
  const int N,
  const double* box,
  const std::vector<double>& charge,
  const std::vector<double>& unwrapped_position,
  std::vector<double>& D_real,
  std::vector<double>& force_per_atom,
  std::vector<double>& virial_per_atom,
  std::vector<double>& potential_per_atom)
{
  // The phase k * r loses its precision for a coordinate many cell lengths away.
  const std::vector<double> position_per_atom =
    wrap_positions(N, box, all_periodic, unwrapped_position);
  find_k_and_G(box);
  find_structure_factor(
    num_kpoints,
    N,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx.data(),
    ky.data(),
    kz.data(),
    S_real.data(),
    S_imag.data());

  find_force_charge_reciprocal_space(
    N,
    num_kpoints,
    alpha_factor,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx.data(),
    ky.data(),
    kz.data(),
    G.data(),
    S_real.data(),
    S_imag.data(),
    D_real.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    virial_per_atom.data(),
    potential_per_atom.data());
}

void EwaldNep::find_force_vdw(
  const int N,
  const double* box,
  const std::vector<double>& c6_sqrt,
  const std::vector<double>& unwrapped_position,
  std::vector<double>& D_C6,
  std::vector<double>& force_per_atom,
  std::vector<double>& virial_per_atom,
  std::vector<double>& potential_per_atom)
{
  // The phase k * r loses its precision for a coordinate many cell lengths away.
  const std::vector<double> position_per_atom =
    wrap_positions(N, box, all_periodic, unwrapped_position);
  find_k_and_G_vdw(box);
  find_structure_factor(
    num_kpoints,
    N,
    c6_sqrt.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx.data(),
    ky.data(),
    kz.data(),
    S_real.data(),
    S_imag.data());

  find_force_vdw_reciprocal_space(
    N,
    num_kpoints,
    alpha,
    c6_sqrt.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx.data(),
    ky.data(),
    kz.data(),
    G.data(),
    G_virial.data(),
    S_real.data(),
    S_imag.data(),
    D_C6.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    virial_per_atom.data(),
    potential_per_atom.data());
}
