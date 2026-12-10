// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT
//
// The terms of one (QM, MM) pair for emle::electrostatics, shared by the CPU
// (ops.cpp) and CUDA (ops_cuda.cu) kernels.
//
// emle::electrostatics(xq, xm, q, s, q_core, q_val, mask)
//     -> (E_static (B,), fields (B, N, 3), F0 (B, N, 3))
// for QM positions xq (B, N, 3) and MM positions xm (B, M, 3) in Bohr, MM
// charges q (B, M), valence widths s, core and valence charges (B, N) and the
// mask of real QM atoms (B, N):
//     E_static = sum_nm q_m (q_core_n R_nm + q_val_n T0(r_nm, s_n))
//     fields_n = sum_m q_m f1(r'_nm, 2 s_n) T1_nm
//     F0_n     = sum_m q_m T1_nm
// with d = x_m - x_n, r = |d|, R = 1 / (r + EPS), r' = 1 / R, T1 = -d R^3,
//     T0(r, s) = (1 - (1 + r / (2 s)) exp(-r / s)) / r,
//     f1(r, S) = 1 - (1 + x + x^2 / 2) exp(-x), x = r / S
// (the same expressions as EMLEBase._get_mesh_data, get_static_energy and
// _get_mu_ind). Pairs at zero distance are excluded. The (N, M) pair terms are
// never stored. The backward uses
//     dT0/dr = exp(-r / s) (1 + r / s) / (2 s r) - T0 / r,
//     dT0/ds = -exp(-r / s) (1 + r / s) / (2 s^2),
//     df1/dx = x^2 exp(-x) / 2.
#pragma once

#include <cmath>

#include "common.h"

namespace emle_elec {

constexpr double EPS = 1e-10;

// Add the energy of the pair d = x_m - x_n to es, and set the weights of d in
// F0 (w0 = -q_m R^3) and in the fields (w1 = w0 f1). Returns false, adding
// nothing, for a pair at zero distance.
template <typename T>
EMLE_HOST_DEVICE bool pair_forward(T d0, T d1, T d2, T qm, T sn, T qcn, T qvn, T& es, T& w0, T& w1) {
  using std::exp;
  using std::sqrt;
  const T r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  if (r == T(0)) return false;
  const T R = T(1) / (r + T(EPS));
  const T T0 = (T(1) - (T(1) + r / (sn * T(2))) * exp(-r / sn)) / r;
  es += qm * (qcn * R + qvn * T0);
  const T R3 = R * R * R;
  const T x = (T(1) / R) / (T(2) * sn);
  const T f1 = T(1) - (T(1) + x * (T(1) + T(0.5) * x)) * exp(-x);
  w0 = -qm * R3;
  w1 = w0 * f1;
  return true;
}

// The gradient contributions of the pair d = x_m - x_n, given the gradients
// of the loss with respect to E_static (ge), fields_n (gf) and F0_n (gf0):
// with respect to d (dd), q_m (dq), s_n (ds), q_core_n (dqc) and q_val_n (dqv).
template <typename T>
EMLE_HOST_DEVICE void pair_grad(T d0, T d1, T d2, T qm, T sn, T qcn, T qvn, T ge, const T* gf, const T* gf0,
                                T* dd, T& dq, T& ds, T& dqc, T& dqv) {
  using std::exp;
  using std::sqrt;
  const T r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  if (r == T(0)) {
    dd[0] = dd[1] = dd[2] = dq = ds = dqc = dqv = T(0);
    return;
  }
  const T R = T(1) / (r + T(EPS)), R3 = R * R * R;
  const T xs = r / sn, ex = exp(-xs);
  const T T0 = (T(1) - (T(1) + r / (sn * T(2))) * ex) / r;
  const T dT0_dr = ex * (T(1) + xs) / (T(2) * sn * r) - T0 / r;
  const T dT0_ds = -ex * (T(1) + xs) / (T(2) * sn * sn);
  dqc = ge * qm * R;
  dqv = ge * qm * T0;
  ds = ge * qm * qvn * dT0_ds;
  T dL_dr = ge * qm * (-qcn * R * R + qvn * dT0_dr);
  dq = ge * (qcn * R + qvn * T0);
  const T x = (T(1) / R) / (T(2) * sn), e2 = exp(-x);
  const T f1 = T(1) - (T(1) + x * (T(1) + T(0.5) * x)) * e2;
  const T df1_dx = T(0.5) * x * x * e2;
  const T d[3] = {d0, d1, d2};
  T G[3], gfT1 = 0, gT1 = 0, dG = 0;
  for (int k = 0; k < 3; ++k) {
    const T T1 = -d[k] * R3;
    G[k] = qm * (f1 * gf[k] + gf0[k]);
    gfT1 += gf[k] * T1;
    gT1 += gf0[k] * T1;
    dG += d[k] * G[k];
  }
  const T dL_df1 = qm * gfT1;
  dq += f1 * gfT1 + gT1;
  dL_dr += dL_df1 * df1_dx / (T(2) * sn);
  ds += dL_df1 * df1_dx * (-x / sn);
  const T c = dL_dr / r + T(3) * R3 * R * dG / r;
  for (int k = 0; k < 3; ++k) dd[k] = c * d[k] - R3 * G[k];
}

}  // namespace emle_elec
