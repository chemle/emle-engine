// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT

// Fused operators for EMLE: CUDA kernels (see ops.cpp for the definitions).
#include <torch/extension.h>
#include <torch/library.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <tuple>
#include <vector>

#include "electrostatics.h"
#include "pme.h"

namespace {

// ---- QM/MM electrostatics ----

// Threads per block, a power of two for block_reduce.
constexpr int THREADS = 256;
static_assert((THREADS & (THREADS - 1)) == 0, "THREADS must be a power of two");

// Sum each of the NV values of v over the threads of the block, using the
// shared memory sh (NV * blockDim.x values). Every thread gets the sums.
template <typename T, int NV>
__device__ void block_reduce(T (&v)[NV], T* sh) {
  const int t = threadIdx.x;
  for (int k = 0; k < NV; ++k) sh[k * blockDim.x + t] = v[k];
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < NV; ++k) sh[k * blockDim.x + t] += sh[k * blockDim.x + t + s];
    __syncthreads();
  }
  for (int k = 0; k < NV; ++k) v[k] = sh[k * blockDim.x];
}

// One block per (b, n), reducing over m.
template <typename T>
__global__ void electrostatics_kernel(const T* __restrict__ xq, const T* __restrict__ xm, const T* __restrict__ q,
                                      const T* __restrict__ s, const T* __restrict__ qc, const T* __restrict__ qv,
                                      const bool* __restrict__ mask, int N, int M, T* __restrict__ e_rows,
                                      T* __restrict__ fields, T* __restrict__ F0) {
  extern __shared__ unsigned char smem[];
  T* sh = reinterpret_cast<T*>(smem);
  const int bn = blockIdx.x, b = bn / N;
  T v[7] = {0, 0, 0, 0, 0, 0, 0};  // es, f0..2, f00..02
  if (mask[bn]) {
    const T sn = s[bn], qcn = qc[bn], qvn = qv[bn];
    const T x0 = xq[bn * 3], x1 = xq[bn * 3 + 1], x2 = xq[bn * 3 + 2];
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
      const int bm = b * M + m;
      const T d0 = xm[bm * 3] - x0, d1 = xm[bm * 3 + 1] - x1, d2 = xm[bm * 3 + 2] - x2;
      T w0, w1;
      if (!emle_elec::pair_forward<T>(d0, d1, d2, q[bm], sn, qcn, qvn, v[0], w0, w1)) continue;
      v[1] += w1 * d0; v[2] += w1 * d1; v[3] += w1 * d2;
      v[4] += w0 * d0; v[5] += w0 * d1; v[6] += w0 * d2;
    }
  }
  block_reduce<T, 7>(v, sh);
  if (threadIdx.x == 0) {
    e_rows[bn] = v[0];
    for (int k = 0; k < 3; ++k) { fields[bn * 3 + k] = v[1 + k]; F0[bn * 3 + k] = v[4 + k]; }
  }
}

// Per-QM-atom gradients: one block per (b, n), reduce over m.
template <typename T>
__global__ void electrostatics_backward_qm_kernel(const T* __restrict__ xq, const T* __restrict__ xm,
                                                  const T* __restrict__ q, const T* __restrict__ s,
                                                  const T* __restrict__ qc, const T* __restrict__ qv,
                                                  const bool* __restrict__ mask, const T* __restrict__ gE,
                                                  const T* __restrict__ gF, const T* __restrict__ gF0, int N,
                                                  int M, T* g_xq, T* g_s, T* g_qc, T* g_qv) {
  extern __shared__ unsigned char smem[];
  T* sh = reinterpret_cast<T*>(smem);
  const int bn = blockIdx.x, b = bn / N;
  T v[6] = {0, 0, 0, 0, 0, 0};  // gx0..2, gs, gqc, gqv
  if (mask[bn]) {
    const T sn = s[bn], qcn = qc[bn], qvn = qv[bn], ge = gE[b];
    const T gf[3] = {gF[bn * 3], gF[bn * 3 + 1], gF[bn * 3 + 2]};
    const T gf0[3] = {gF0[bn * 3], gF0[bn * 3 + 1], gF0[bn * 3 + 2]};
    const T x0 = xq[bn * 3], x1 = xq[bn * 3 + 1], x2 = xq[bn * 3 + 2];
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
      const int bm = b * M + m;
      T dd[3], dq, ds, dqc, dqv;
      emle_elec::pair_grad<T>(xm[bm * 3] - x0, xm[bm * 3 + 1] - x1, xm[bm * 3 + 2] - x2, q[bm], sn, qcn, qvn, ge,
                              gf, gf0, dd, dq, ds, dqc, dqv);
      v[0] -= dd[0]; v[1] -= dd[1]; v[2] -= dd[2];
      v[3] += ds; v[4] += dqc; v[5] += dqv;
    }
  }
  block_reduce<T, 6>(v, sh);
  if (threadIdx.x == 0) {
    for (int k = 0; k < 3; ++k) g_xq[bn * 3 + k] = v[k];
    g_s[bn] = v[3]; g_qc[bn] = v[4]; g_qv[bn] = v[5];
  }
}

// Per-MM-atom gradients: one thread per (b, m), loop over n.
template <typename T>
__global__ void electrostatics_backward_mm_kernel(const T* __restrict__ xq, const T* __restrict__ xm,
                                                  const T* __restrict__ q, const T* __restrict__ s,
                                                  const T* __restrict__ qc, const T* __restrict__ qv,
                                                  const bool* __restrict__ mask, const T* __restrict__ gE,
                                                  const T* __restrict__ gF, const T* __restrict__ gF0, int B, int N,
                                                  int M, T* g_xm, T* g_q) {
  const int bm = blockIdx.x * blockDim.x + threadIdx.x;
  if (bm >= B * M) return;
  const int b = bm / M;
  const T y0 = xm[bm * 3], y1 = xm[bm * 3 + 1], y2 = xm[bm * 3 + 2], qm = q[bm], ge = gE[b];
  T a[4] = {0, 0, 0, 0};
  for (int n = 0; n < N; ++n) {
    const int bn = b * N + n;
    if (!mask[bn]) continue;
    const T gf[3] = {gF[bn * 3], gF[bn * 3 + 1], gF[bn * 3 + 2]};
    const T gf0[3] = {gF0[bn * 3], gF0[bn * 3 + 1], gF0[bn * 3 + 2]};
    T dd[3], dq, ds, dqc, dqv;
    emle_elec::pair_grad<T>(y0 - xq[bn * 3], y1 - xq[bn * 3 + 1], y2 - xq[bn * 3 + 2], qm, s[bn], qc[bn], qv[bn],
                            ge, gf, gf0, dd, dq, ds, dqc, dqv);
    a[0] += dd[0]; a[1] += dd[1]; a[2] += dd[2]; a[3] += dq;
  }
  for (int k = 0; k < 3; ++k) g_xm[bm * 3 + k] = a[k];
  g_q[bm] = a[3];
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> electrostatics_cuda(
    const torch::Tensor& xq_in, const torch::Tensor& xm_in, const torch::Tensor& q_in, const torch::Tensor& s_in,
    const torch::Tensor& qc_in, const torch::Tensor& qv_in, const torch::Tensor& mask_in) {
  const c10::cuda::CUDAGuard guard(xq_in.device());
  auto xq = xq_in.contiguous(), xm = xm_in.contiguous(), q = q_in.contiguous(), s = s_in.contiguous();
  auto qc = qc_in.contiguous(), qv = qv_in.contiguous(), mask = mask_in.contiguous();
  const int B = xq.size(0), N = xq.size(1), M = xm.size(1);
  auto e_rows = torch::empty({B, N}, xq.options());
  auto fields = torch::empty_like(xq), F0 = torch::empty_like(xq);
  auto stream = c10::cuda::getCurrentCUDAStream();
  // An empty grid is an invalid launch, and there is nothing to compute.
  if (B * N > 0) {
    AT_DISPATCH_FLOATING_TYPES(xq.scalar_type(), "electrostatics_cuda", [&] {
      electrostatics_kernel<scalar_t><<<B * N, THREADS, THREADS * 7 * sizeof(scalar_t), stream>>>(
          xq.data_ptr<scalar_t>(), xm.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
          qc.data_ptr<scalar_t>(), qv.data_ptr<scalar_t>(), mask.data_ptr<bool>(), N, M,
          e_rows.data_ptr<scalar_t>(), fields.data_ptr<scalar_t>(), F0.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  }
  return {e_rows.sum(1), fields, F0};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
electrostatics_backward_cuda(const torch::Tensor& xq_in, const torch::Tensor& xm_in, const torch::Tensor& q_in,
                             const torch::Tensor& s_in, const torch::Tensor& qc_in, const torch::Tensor& qv_in,
                             const torch::Tensor& mask_in, const torch::Tensor& gE_in, const torch::Tensor& gF_in,
                             const torch::Tensor& gF0_in) {
  const c10::cuda::CUDAGuard guard(xq_in.device());
  auto xq = xq_in.contiguous(), xm = xm_in.contiguous(), q = q_in.contiguous(), s = s_in.contiguous();
  auto qc = qc_in.contiguous(), qv = qv_in.contiguous(), mask = mask_in.contiguous();
  auto gE = gE_in.contiguous(), gF = gF_in.contiguous(), gF0 = gF0_in.contiguous();
  const int B = xq.size(0), N = xq.size(1), M = xm.size(1);
  auto g_xq = torch::empty_like(xq), g_xm = torch::empty_like(xm), g_q = torch::empty_like(q);
  auto g_s = torch::empty_like(s), g_qc = torch::empty_like(qc), g_qv = torch::empty_like(qv);
  auto stream = c10::cuda::getCurrentCUDAStream();
  // Each kernel is skipped when its grid, and so its outputs, would be empty.
  AT_DISPATCH_FLOATING_TYPES(xq.scalar_type(), "electrostatics_backward_cuda", [&] {
    if (B * N > 0) {
      electrostatics_backward_qm_kernel<scalar_t><<<B * N, THREADS, THREADS * 6 * sizeof(scalar_t), stream>>>(
          xq.data_ptr<scalar_t>(), xm.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
          qc.data_ptr<scalar_t>(), qv.data_ptr<scalar_t>(), mask.data_ptr<bool>(), gE.data_ptr<scalar_t>(),
          gF.data_ptr<scalar_t>(), gF0.data_ptr<scalar_t>(), N, M, g_xq.data_ptr<scalar_t>(),
          g_s.data_ptr<scalar_t>(), g_qc.data_ptr<scalar_t>(), g_qv.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (B * M > 0) {
      const int blocks = (B * M + THREADS - 1) / THREADS;
      electrostatics_backward_mm_kernel<scalar_t><<<blocks, THREADS, 0, stream>>>(
          xq.data_ptr<scalar_t>(), xm.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
          qc.data_ptr<scalar_t>(), qv.data_ptr<scalar_t>(), mask.data_ptr<bool>(), gE.data_ptr<scalar_t>(),
          gF.data_ptr<scalar_t>(), gF0.data_ptr<scalar_t>(), B, N, M, g_xm.data_ptr<scalar_t>(),
          g_q.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {g_xq, g_xm, g_q, g_s, g_qc, g_qv};
}


// ---- AEVs ----
//
// TorchANI's atomic environment vectors: for atom i, the radial terms of each
// species s and radial shift k,
//     sum_{j of species s} 0.25 exp(-eta_r (r_ij - shf_r_k)^2) fc(r_ij, rc_r),
// and the angular terms of each pair of species (s, s'), angular shift a and
// angle section z,
//     sum_{j < k of species (s, s')} 2 ((1 + cos(theta_ijk - shf_z_z)) / 2)^zeta
//         exp(-eta_a ((r_ij + r_ik) / 2 - shf_a_a)^2) fc(r_ij, rc_a) fc(r_ik, rc_a),
// with theta_ijk = acos(ANGLE_SCALE cos(angle jik)) and
// fc(r, rc) = (1 + cos(pi r / rc)) / 2. Padding atoms have species -1. One
// block per atom accumulates its AEV in shared memory.

constexpr double PI = 3.14159265358979323846;
constexpr int NR = 16;  // radial shifts
constexpr int NA = 8;   // angular radial shifts
constexpr int NZ = 4;   // angle sections
// TorchANI scales the cosine so that acos is differentiable for collinear atoms.
constexpr double ANGLE_SCALE = 0.95;

struct Params {
  int ns, radial_len, aev_len;
  double eta_r, rc_r, eta_a, zeta, rc_a;
  double shf_r[NR], shf_a[NA], shf_z[NZ];
};

__device__ __forceinline__ int pair_index(int a, int c, int ns) {
  // Row-major upper triangle (incl. diagonal) of ns x ns, as torch.triu_indices.
  if (a > c) { int t = a; a = c; c = t; }
  return a * ns - a * (a - 1) / 2 + (c - a);
}

// The t-th of the N (N - 1) / 2 unordered pairs (j, k), j < k, in row-major
// order: j from the inverse of the row offsets, corrected for rounding.
template <typename T>
__device__ __forceinline__ void unordered_pair(int t, int N, int& j, int& k) {
  j = int((2 * N - 1 - sqrt(T((2 * N - 1) * (2 * N - 1) - 8 * t))) / 2);
  while (j > 0 && t < j * (2 * N - j - 1) / 2) --j;
  while (t >= (j + 1) * (2 * N - j - 2) / 2) ++j;
  k = t - j * (2 * N - j - 1) / 2 + j + 1;
}

template <typename T>
__device__ __forceinline__ T fc(T r, T rc) { return T(0.5) * cos(T(PI) * r / rc) + T(0.5); }
template <typename T>
__device__ __forceinline__ T dfc(T r, T rc) { return -T(0.5) * T(PI) / rc * sin(T(PI) * r / rc); }

// The angular factor 2 ((1 + cos(dt)) / 2)^zeta of a section, dt = theta - shf_z.
template <typename T>
__device__ __forceinline__ T angle_factor(T dt, T zeta) { return T(2) * pow((T(1) + cos(dt)) / T(2), zeta); }

template <typename T>
__global__ void aev_kernel(const int* __restrict__ species, const T* __restrict__ xyz, int N, Params p, T* __restrict__ out) {
  extern __shared__ unsigned char smem[];
  T* acc = reinterpret_cast<T*>(smem);
  const int bi = blockIdx.x, b = bi / N, i = bi % N;
  for (int f = threadIdx.x; f < p.aev_len; f += blockDim.x) acc[f] = 0;
  __syncthreads();
  if (species[bi] >= 0) {
    const T xi = xyz[bi * 3], yi = xyz[bi * 3 + 1], zi = xyz[bi * 3 + 2];
    const int* sp = species + b * N;
    const T* X = xyz + b * N * 3;
    // Radial.
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
      if (j == i || sp[j] < 0) continue;
      const T dx = X[j * 3] - xi, dy = X[j * 3 + 1] - yi, dz = X[j * 3 + 2] - zi;
      const T r = sqrt(dx * dx + dy * dy + dz * dz);
      if (r > T(p.rc_r)) continue;
      const T f = fc<T>(r, T(p.rc_r));
      for (int k = 0; k < NR; ++k) {
        const T u = r - T(p.shf_r[k]);
        atomicAdd(&acc[sp[j] * NR + k], T(0.25) * exp(-T(p.eta_r) * u * u) * f);
      }
    }
    // Angular: unordered pairs j < k.
    const int npairs = N * (N - 1) / 2;
    for (int t = threadIdx.x; t < npairs; t += blockDim.x) {
      int j, k;
      unordered_pair<T>(t, N, j, k);
      if (j == i || k == i || sp[j] < 0 || sp[k] < 0) continue;
      const T ax = X[j * 3] - xi, ay = X[j * 3 + 1] - yi, az = X[j * 3 + 2] - zi;
      const T bx = X[k * 3] - xi, by = X[k * 3 + 1] - yi, bz = X[k * 3 + 2] - zi;
      const T r1 = sqrt(ax * ax + ay * ay + az * az), r2 = sqrt(bx * bx + by * by + bz * bz);
      if (r1 > T(p.rc_a) || r2 > T(p.rc_a)) continue;
      const T c = (ax * bx + ay * by + az * bz) / max(r1 * r2, T(1e-10));
      const T theta = acos(T(ANGLE_SCALE) * c);
      const T F = fc<T>(r1, T(p.rc_a)) * fc<T>(r2, T(p.rc_a));
      const T mean = T(0.5) * (r1 + r2);
      T Az[NZ];
      for (int z = 0; z < NZ; ++z) Az[z] = angle_factor<T>(theta - T(p.shf_z[z]), T(p.zeta));
      const int base = p.radial_len + pair_index(sp[j], sp[k], p.ns) * NA * NZ;
      for (int a = 0; a < NA; ++a) {
        const T u = mean - T(p.shf_a[a]);
        const T Ra = exp(-T(p.eta_a) * u * u) * F;
        for (int z = 0; z < NZ; ++z) atomicAdd(&acc[base + a * NZ + z], Ra * Az[z]);
      }
    }
  }
  __syncthreads();
  for (int f = threadIdx.x; f < p.aev_len; f += blockDim.x) out[bi * p.aev_len + f] = acc[f];
}

template <typename T>
__global__ void aev_backward_kernel(const int* __restrict__ species, const T* __restrict__ xyz, const T* __restrict__ grad,
                        int N, Params p, T* __restrict__ gx) {
  extern __shared__ unsigned char smem[];
  T* g = reinterpret_cast<T*>(smem);
  const int bi = blockIdx.x, b = bi / N, i = bi % N;
  for (int f = threadIdx.x; f < p.aev_len; f += blockDim.x) g[f] = grad[bi * p.aev_len + f];
  __syncthreads();
  if (species[bi] < 0) return;
  const T xi = xyz[bi * 3], yi = xyz[bi * 3 + 1], zi = xyz[bi * 3 + 2];
  const int* sp = species + b * N;
  const T* X = xyz + b * N * 3;
  T* GX = gx + b * N * 3;
  // Radial.
  for (int j = threadIdx.x; j < N; j += blockDim.x) {
    if (j == i || sp[j] < 0) continue;
    const T d[3] = {X[j * 3] - xi, X[j * 3 + 1] - yi, X[j * 3 + 2] - zi};
    const T r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (r > T(p.rc_r)) continue;
    const T f = fc<T>(r, T(p.rc_r)), df = dfc<T>(r, T(p.rc_r));
    T gr = 0;
    for (int k = 0; k < NR; ++k) {
      const T u = r - T(p.shf_r[k]), e = exp(-T(p.eta_r) * u * u);
      gr += g[sp[j] * NR + k] * T(0.25) * e * (-T(2) * T(p.eta_r) * u * f + df);
    }
    for (int c = 0; c < 3; ++c) {
      const T v = gr * d[c] / r;
      atomicAdd(&GX[j * 3 + c], v);
      atomicAdd(&GX[i * 3 + c], -v);
    }
  }
  // Angular.
  const int npairs = N * (N - 1) / 2;
  for (int t = threadIdx.x; t < npairs; t += blockDim.x) {
    int j, k;
    unordered_pair<T>(t, N, j, k);
    if (j == i || k == i || sp[j] < 0 || sp[k] < 0) continue;
    const T a[3] = {X[j * 3] - xi, X[j * 3 + 1] - yi, X[j * 3 + 2] - zi};
    const T bv[3] = {X[k * 3] - xi, X[k * 3 + 1] - yi, X[k * 3 + 2] - zi};
    const T r1 = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    const T r2 = sqrt(bv[0] * bv[0] + bv[1] * bv[1] + bv[2] * bv[2]);
    if (r1 > T(p.rc_a) || r2 > T(p.rc_a)) continue;
    const T dot = a[0] * bv[0] + a[1] * bv[1] + a[2] * bv[2];
    const T rr = max(r1 * r2, T(1e-10));
    const T c = dot / rr;
    const T theta = acos(T(ANGLE_SCALE) * c);
    const T dtheta_dc = -T(ANGLE_SCALE) / sqrt(T(1) - T(ANGLE_SCALE * ANGLE_SCALE) * c * c);
    const T f1 = fc<T>(r1, T(p.rc_a)), f2 = fc<T>(r2, T(p.rc_a));
    const T df1 = dfc<T>(r1, T(p.rc_a)), df2 = dfc<T>(r2, T(p.rc_a));
    const T F = f1 * f2, mean = T(0.5) * (r1 + r2);
    T Az[NZ], dAz[NZ];
    for (int z = 0; z < NZ; ++z) {
      const T dt = theta - T(p.shf_z[z]);
      Az[z] = angle_factor<T>(dt, T(p.zeta));
      dAz[z] = -T(p.zeta) * pow((T(1) + cos(dt)) / T(2), T(p.zeta) - T(1)) * sin(dt);
    }
    const int base = p.radial_len + pair_index(sp[j], sp[k], p.ns) * NA * NZ;
    T dL_dc = 0, dL_dm = 0, dL_dF = 0;
    for (int ia = 0; ia < NA; ++ia) {
      const T u = mean - T(p.shf_a[ia]);
      const T R = exp(-T(p.eta_a) * u * u), dR = -T(2) * T(p.eta_a) * u * R;
      for (int z = 0; z < NZ; ++z) {
        const T G = g[base + ia * NZ + z];
        dL_dc += G * R * F * dAz[z] * dtheta_dc;
        dL_dm += G * Az[z] * F * dR;
        dL_dF += G * Az[z] * R;
      }
    }
    const T dL_dr1 = T(0.5) * dL_dm + dL_dF * df1 * f2;
    const T dL_dr2 = T(0.5) * dL_dm + dL_dF * f1 * df2;
    for (int cc = 0; cc < 3; ++cc) {
      const T va = dL_dr1 * a[cc] / r1 + dL_dc * (bv[cc] / rr - c * a[cc] / (r1 * r1));
      const T vb = dL_dr2 * bv[cc] / r2 + dL_dc * (a[cc] / rr - c * bv[cc] / (r2 * r2));
      atomicAdd(&GX[j * 3 + cc], va);
      atomicAdd(&GX[k * 3 + cc], vb);
      atomicAdd(&GX[i * 3 + cc], -(va + vb));
    }
  }
}

static Params make_params(c10::ArrayRef<double> shf_r, c10::ArrayRef<double> shf_a,
                          c10::ArrayRef<double> shf_z, double eta_r, double rc_r, double eta_a,
                          double zeta, double rc_a, int64_t num_species) {
  TORCH_CHECK(shf_r.size() == NR && shf_a.size() == NA && shf_z.size() == NZ,
              "emle::aev supports ", NR, " radial shifts, ", NA, " angular shifts and ", NZ,
              " angle sections");
  TORCH_CHECK(num_species >= 1, "emle::aev needs at least one species");
  Params p;
  p.ns = num_species;
  p.radial_len = p.ns * NR;
  p.aev_len = p.radial_len + p.ns * (p.ns + 1) / 2 * NA * NZ;
  p.eta_r = eta_r; p.rc_r = rc_r; p.eta_a = eta_a; p.zeta = zeta; p.rc_a = rc_a;
  for (int k = 0; k < NR; ++k) p.shf_r[k] = shf_r[k];
  for (int k = 0; k < NA; ++k) p.shf_a[k] = shf_a[k];
  for (int k = 0; k < NZ; ++k) p.shf_z[k] = shf_z[k];
  return p;
}

// Shared memory for one atom's AEV, checked against the device limit (cached per device).
static size_t aev_smem(const Params& p, const torch::Tensor& xyz) {
  static int limits[C10_COMPILE_TIME_MAX_GPUS] = {};
  const int device = xyz.get_device();
  if (limits[device] == 0)
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&limits[device], cudaDevAttrMaxSharedMemoryPerBlock, device));
  const size_t bytes = p.aev_len * xyz.element_size();
  TORCH_CHECK(bytes <= static_cast<size_t>(limits[device]),
              "emle::aev doesn't support ", p.ns, " species in ", xyz.scalar_type(), " on this device");
  return bytes;
}

torch::Tensor aev_cuda(const torch::Tensor& species_in, const torch::Tensor& xyz_in, c10::ArrayRef<double> shf_r,
                       c10::ArrayRef<double> shf_a, c10::ArrayRef<double> shf_z, double eta_r, double rc_r,
                       double eta_a, double zeta, double rc_a, int64_t num_species) {
  const c10::cuda::CUDAGuard guard(xyz_in.device());
  auto species = species_in.to(torch::kInt).contiguous(), xyz = xyz_in.contiguous();
  const int B = xyz.size(0), N = xyz.size(1);
  Params p = make_params(shf_r, shf_a, shf_z, eta_r, rc_r, eta_a, zeta, rc_a, num_species);
  const size_t smem = aev_smem(p, xyz);
  auto out = torch::empty({B, N, p.aev_len}, xyz.options());
  if (B * N == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(xyz.scalar_type(), "aev_cuda", [&] {
    aev_kernel<scalar_t><<<B * N, 128, smem, c10::cuda::getCurrentCUDAStream()>>>(
        species.data_ptr<int>(), xyz.data_ptr<scalar_t>(), N, p, out.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return out;
}

torch::Tensor aev_backward_cuda(const torch::Tensor& species_in, const torch::Tensor& xyz_in,
                                const torch::Tensor& grad_in, c10::ArrayRef<double> shf_r, c10::ArrayRef<double> shf_a,
                                c10::ArrayRef<double> shf_z, double eta_r, double rc_r, double eta_a, double zeta,
                                double rc_a, int64_t num_species) {
  const c10::cuda::CUDAGuard guard(xyz_in.device());
  auto species = species_in.to(torch::kInt).contiguous(), xyz = xyz_in.contiguous(), grad = grad_in.contiguous();
  const int B = xyz.size(0), N = xyz.size(1);
  auto gx = torch::zeros_like(xyz);
  Params p = make_params(shf_r, shf_a, shf_z, eta_r, rc_r, eta_a, zeta, rc_a, num_species);
  const size_t smem = aev_smem(p, xyz);
  if (B * N == 0) return gx;
  AT_DISPATCH_FLOATING_TYPES(xyz.scalar_type(), "aev_backward_cuda", [&] {
    aev_backward_kernel<scalar_t><<<B * N, 128, smem, c10::cuda::getCurrentCUDAStream()>>>(
        species.data_ptr<int>(), xyz.data_ptr<scalar_t>(), grad.data_ptr<scalar_t>(), N, p, gx.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return gx;
}


// ---- PME charge spreading (see pme.h) ----

struct PMEGrid {
  int64_t K[3];
};

// One thread per charge, adding its p^3 contributions atomically.
template <typename T>
__global__ void pme_spread_kernel(const T* __restrict__ xyz, const T* __restrict__ q, const T* __restrict__ inv,
                                  int B, int M, PMEGrid grid, int p, T* __restrict__ out) {
  const int bm = blockIdx.x * blockDim.x + threadIdx.x;
  if (bm >= B * M) return;
  const int b = bm / M;
  emle_pme::spread(xyz + bm * 3, q[bm], inv + b * 9, grid.K, p, out + b * (grid.K[0] * grid.K[1] * grid.K[2]),
                   [](T* g, T v) { atomicAdd(g, v); });
}

// One thread per charge, gathering the gradient of the grid.
template <typename T>
__global__ void pme_spread_bwd_kernel(const T* __restrict__ xyz, const T* __restrict__ q,
                                      const T* __restrict__ inv, const T* __restrict__ grad, int B, int M,
                                      PMEGrid grid, int p, T* __restrict__ g_xyz, T* __restrict__ g_q) {
  const int bm = blockIdx.x * blockDim.x + threadIdx.x;
  if (bm >= B * M) return;
  const int b = bm / M;
  emle_pme::gather(xyz + bm * 3, q[bm], inv + b * 9, grid.K, p, grad + b * (grid.K[0] * grid.K[1] * grid.K[2]),
                   g_xyz + bm * 3, g_q + bm);
}

torch::Tensor pme_spread_cuda(const torch::Tensor& xyz_in, const torch::Tensor& q_in, const torch::Tensor& inv_in,
                              c10::IntArrayRef grid, int64_t order) {
  const c10::cuda::CUDAGuard guard(xyz_in.device());
  auto xyz = xyz_in.contiguous(), q = q_in.contiguous(), inv = inv_in.contiguous();
  const int B = xyz.size(0), M = xyz.size(1);
  const PMEGrid g{{grid[0], grid[1], grid[2]}};
  auto out = torch::zeros({B, grid[0], grid[1], grid[2]}, xyz.options());
  if (B * M == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(xyz.scalar_type(), "pme_spread_cuda", [&] {
    pme_spread_kernel<scalar_t><<<(B * M + THREADS - 1) / THREADS, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        xyz.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), inv.data_ptr<scalar_t>(), B, M, g,
        static_cast<int>(order), out.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> pme_spread_backward_cuda(const torch::Tensor& xyz_in, const torch::Tensor& q_in,
                                                             const torch::Tensor& inv_in,
                                                             const torch::Tensor& grad_in, c10::IntArrayRef grid,
                                                             int64_t order) {
  const c10::cuda::CUDAGuard guard(xyz_in.device());
  auto xyz = xyz_in.contiguous(), q = q_in.contiguous(), inv = inv_in.contiguous(), grad = grad_in.contiguous();
  const int B = xyz.size(0), M = xyz.size(1);
  const PMEGrid g{{grid[0], grid[1], grid[2]}};
  auto g_xyz = torch::empty_like(xyz), g_q = torch::empty_like(q);
  if (B * M == 0) return {g_xyz, g_q};
  AT_DISPATCH_FLOATING_TYPES(xyz.scalar_type(), "pme_spread_backward_cuda", [&] {
    pme_spread_bwd_kernel<scalar_t>
        <<<(B * M + THREADS - 1) / THREADS, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
            xyz.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), inv.data_ptr<scalar_t>(), grad.data_ptr<scalar_t>(),
            B, M, g, static_cast<int>(order), g_xyz.data_ptr<scalar_t>(), g_q.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {g_xyz, g_q};
}

}  // namespace

TORCH_LIBRARY_IMPL(emle, CUDA, m) {
  m.impl("electrostatics", &electrostatics_cuda);
  m.impl("electrostatics_backward", &electrostatics_backward_cuda);
  m.impl("aev", &aev_cuda);
  m.impl("aev_backward", &aev_backward_cuda);
  m.impl("pme_spread", &pme_spread_cuda);
  m.impl("pme_spread_backward", &pme_spread_backward_cuda);
}
