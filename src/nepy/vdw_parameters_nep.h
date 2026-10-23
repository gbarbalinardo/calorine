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

#pragma once

namespace
{

// Number of elements covered by the free-atom C6 reference values, H to Pu.
// The network learns C6 as a factor on the reference value of each element, so a model can
// only name an element in this range, and nep refuses any other one when training.
const int MAX_ELEMENT_VDW = 94;

// Scales the second network output before it is exponentiated into sqrt(C6).
const double C6_SCALING_FACTOR = 0.1;

// Free-atom C6 reference values are based on the TS parameter set distributed with libMBD.
// See also: A. Tkatchenko and M. Scheffler, Phys. Rev. Lett. 102, 073005 (2009).
// Values are stored as sqrt(C6) in sqrt(eV * Angstrom^6).
// Mirrors c6_ref_sqrt in src/main_nep/common/nep_vdw_parameters.cuh of GPUMD 2c93346f.
const double C6_REFERENCE_SQRT[MAX_ELEMENT_VDW] = {
  1.97076845, 0.93401822, 28.78837510, 11.30800023,
  7.71064063, 5.27681515, 3.80265220, 3.05310135,
  2.38504950, 1.95249199, 30.49184606, 19.35586982,
  17.76216432, 13.49984686, 10.51392286, 8.94811015,
  7.51838377, 6.19846864, 48.25520057, 36.42949924,
  28.74683341, 24.97636149, 22.29669973, 18.96606208,
  18.16136392, 16.97080492, 15.61381408, 14.92909006,
  12.29530150, 13.02681040, 17.25017851, 14.54388906,
  12.12401530, 11.20181948, 9.83867080, 8.79997469,
  52.94337691, 43.52197080, 34.29694653, 31.66381601,
  27.47802088, 24.79303107, 28.82850971, 19.08781649,
  16.74038121, 9.70106024, 14.23242065, 16.43418379,
  20.55430312, 18.73493444, 16.56675866, 15.38248553,
  15.16733527, 13.07031336, 62.71342220, 58.49820145,
  48.17774682, 47.07259162, 48.34699255, 48.32789390,
  47.94887203, 47.07487644, 45.80767446, 40.76813048,
  43.20787737, 42.22789509, 41.19402888, 40.34521550,
  39.23896944, 37.77055278, 37.64592342, 27.59941962,
  24.68663956, 22.50914105, 20.60009656, 18.88191435,
  14.64827973, 14.40145027, 13.34403137, 15.30459902,
  20.70483221, 20.40775873, 18.47127934, 17.81121168,
  16.53441029, 15.27783161, 50.24160390, 53.84047507,
  46.40833796, 49.17841153, 37.61114702, 33.49057677,
  38.71081351, 35.56862233
};

} // namespace
