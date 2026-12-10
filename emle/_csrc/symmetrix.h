// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT
//
// The MACE backbone of an EnergyEMLEMACE model, evaluated by Symmetrix's CUDA kernels.

#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

namespace emle_symmetrix {

struct Backbone {
  virtual ~Backbone() = default;
  // Number of atoms (-1 before setup), of channels, and of (L, M) components of M0 and M1 that are returned.
  int n = -1, C = 0, num_LM = 0;
  // Row of each atom in M0 and M1, whose rows are ordered by element.
  std::vector<int> rows;
  // Set the atoms (on the host); every pair is a candidate neighbour.
  virtual void setup(int n, const int* numbers) = 0;
  // M0 and M1 [n*num_LM, C] from the positions x [n, 3]: block L starts at row n*L*L and holds, for each row
  // of an atom in turn, its 2L+1 components. The kernels are launched on the stream, without synchronizing.
  virtual void forward(cudaStream_t stream, const double* x, void* M0, void* M1) = 0;
  // minus dE/dx [n, 3] from dE/dM0 and dE/dM1, for the positions of the last call of forward.
  virtual void backward(cudaStream_t stream, const void* dM0, const void* dM1, double* f) = 0;
};

// The backbone of the model in a Symmetrix file; M0, M1 are float or double.
std::shared_ptr<Backbone> backbone(const std::string& file, bool f64);

}  // namespace emle_symmetrix
