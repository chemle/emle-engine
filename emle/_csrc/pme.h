// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT
//
// PME charge spreading for one charge, shared by the CPU (ops.cpp) and CUDA
// (ops_cuda.cu) kernels of emle::pme_spread. As PMEElectrostatics._far, the
// charge q at x adds q M_p(u_0 - g_0) M_p(u_1 - g_1) M_p(u_2 - g_2) to grid
// point g, with u_a = K_a frac(sum_c x_c inv_cell_ca) and M_p the cardinal
// B-spline of order p.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define EMLE_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define EMLE_HOST_DEVICE inline
#endif

namespace emle_pme {

constexpr int MAX_ORDER = 12;

// M_{n-1}(w + k) -> M_n(w + k), k = 0, ..., n - 1, in place, with
//     M_n(x) = (x M_{n-1}(x) + (n - x) M_{n-1}(x - 1)) / (n - 1).
template <typename T>
EMLE_HOST_DEVICE void raise_order(T w, int n, T* M) {
  for (int k = n - 1; k >= 0; --k) {
    const T here = k < n - 1 ? M[k] : T(0), left = k > 0 ? M[k - 1] : T(0);
    M[k] = ((w + T(k)) * here + (T(n) - w - T(k)) * left) / T(n - 1);
  }
}

// M[k] = M_p(w + k) and dM[k] = M_p'(w + k), k = 0, ..., p - 1, w in [0, 1),
// from M_1 and M_p'(x) = M_{p-1}(x) - M_{p-1}(x - 1).
template <typename T>
EMLE_HOST_DEVICE void bspline(T w, int p, T* M, T* dM) {
  M[0] = T(1);
  for (int n = 2; n < p; ++n) raise_order(w, n, M);
  dM[0] = M[0];
  for (int k = 1; k < p - 1; ++k) dM[k] = M[k] - M[k - 1];
  dM[p - 1] = -M[p - 2];
  raise_order(w, p, M);
}

// The p^3 grid points of a charge at x, as their index along each axis,
// (u0_a - k) mod K_a, with the B-spline factors M_p(w_a + k) and their
// derivatives, w_a = u_a - u0_a.
// (32-bit, as integer division is much slower in 64 bits on GPUs).
template <typename T>
struct Stencil {
  int index[3][MAX_ORDER];
  T M[3][MAX_ORDER], dM[3][MAX_ORDER];

  EMLE_HOST_DEVICE Stencil(const T* x, const T* inv, const int64_t* K, int p) {
    using std::floor;
    for (int a = 0; a < 3; ++a) {
      const int size = static_cast<int>(K[a]);
      const T frac = x[0] * inv[a] + x[1] * inv[3 + a] + x[2] * inv[6 + a];
      const T u = (frac - floor(frac)) * T(size);
      const T u0 = floor(u);
      bspline(u - u0, p, M[a], dM[a]);
      const int i0 = static_cast<int>(u0);
      for (int k = 0; k < p; ++k) index[a][k] = ((i0 - k) % size + size) % size;
    }
  }
};

// Add the charge q at x to the grid g (K0 x K1 x K2) with add(pointer, value).
template <typename T, typename Add>
EMLE_HOST_DEVICE void spread(const T* x, T q, const T* inv, const int64_t* K, int p, T* g, Add add) {
  const Stencil<T> s(x, inv, K, p);
  for (int i = 0; i < p; ++i)
    for (int j = 0; j < p; ++j) {
      const T w = q * s.M[0][i] * s.M[1][j];
      const int64_t row = (s.index[0][i] * K[1] + s.index[1][j]) * K[2];
      for (int k = 0; k < p; ++k) add(g + row + s.index[2][k], w * s.M[2][k]);
    }
}

// The gradient of sum_g grad(g) Q(g) with respect to the position (g_x) and
// the charge (g_q) of the charge q at x, with du_a / dx_c = K_a inv_cell_ca.
template <typename T>
EMLE_HOST_DEVICE void gather(const T* x, T q, const T* inv, const int64_t* K, int p, const T* grad, T* g_x,
                             T* g_q) {
  const Stencil<T> s(x, inv, K, p);
  T value = 0, du0 = 0, du1 = 0, du2 = 0;
  for (int i = 0; i < p; ++i)
    for (int j = 0; j < p; ++j) {
      const int64_t row = (s.index[0][i] * K[1] + s.index[1][j]) * K[2];
      const T xy = s.M[0][i] * s.M[1][j], dxy = s.dM[0][i] * s.M[1][j], xdy = s.M[0][i] * s.dM[1][j];
      for (int k = 0; k < p; ++k) {
        const T gv = grad[row + s.index[2][k]];
        value += gv * xy * s.M[2][k];
        du0 += gv * dxy * s.M[2][k];
        du1 += gv * xdy * s.M[2][k];
        du2 += gv * xy * s.dM[2][k];
      }
    }
  for (int c = 0; c < 3; ++c)
    g_x[c] = q * (du0 * T(K[0]) * inv[c * 3] + du1 * T(K[1]) * inv[c * 3 + 1] + du2 * T(K[2]) * inv[c * 3 + 2]);
  *g_q = value;
}

}  // namespace emle_pme
