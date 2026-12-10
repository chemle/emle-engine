// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT
//
// Compiled against the sources of Symmetrix (https://github.com/wcwitt/symmetrix): its CUDA evaluator
// (symmetrix/source/cpp/mace_foundation/cuda.cu) is included for its kernels and buffers.

#include "symmetrix.h"

// nvcc splits -D values at commas, so the shape comes in pieces
#define SYMMETRIX_MACE_PRESETS Shape<EMLE_SHAPE_A, EMLE_SHAPE_B, EMLE_SHAPE_C, EMLE_SHAPE_D, EMLE_SHAPE_E>
#include "cuda.cu"

// Declared by Symmetrix's evaluator.hpp and used by the host interface of cuda.cu only.
void mace_foundation::neighbor_list(int, const double*, const double*, const bool*, double, NeighborList&) {
  throw std::runtime_error("not available");
}

namespace {

template <class P>
struct BackboneImpl : emle_symmetrix::Backbone {
  MACEFoundationCUDA<P, false> ev;
  cudaStream_t own;

  BackboneImpl(const std::string& file) : ev(file, 0.0), own(ev.mace.stream) {
    if (ev.mace.has_zbl) throw std::runtime_error("EMLE Symmetrix backbone: ZBL is not supported");
    C = ev.mace.num_channels_node;
    num_LM = ev.mace.num_LO;
  }
  ~BackboneImpl() override { ev.mace.stream = own; }

  void use(cudaStream_t stream) {
    ev.mace.stream = stream;
    CHECK(cublasSetStream(ev.mace.blas, stream));
  }
  Atoms atoms() const { return {ev.xd, ev.celld, ev.nl_first, ev.nl_j, ev.nl_S, ev.fd}; }

  void setup(int n_, const int* numbers) override {
    auto& mace = ev.mace;
    use(own);
    n = -1;
    std::vector<int> el(n_);
    for (int i = 0; i < n_; ++i) {
      const auto it = std::find(mace.atomic_numbers.begin(), mace.atomic_numbers.end(), numbers[i]);
      if (it == mace.atomic_numbers.end())
        throw std::runtime_error("EMLE Symmetrix backbone: atomic number " + std::to_string(numbers[i]) +
                                 " is not an element of the model");
      el[i] = int(it - mace.atomic_numbers.begin());
    }
    std::vector<int> first(n_ + 1), j;
    for (int i = 0; i < n_; ++i) {
      first[i] = int(j.size());
      for (int k = 0; k < n_; ++k) if (k != i) j.push_back(k);
    }
    first[n_] = int(j.size());
    // nodes ordered by element, as in MACEFoundationCUDA::compute
    std::vector<int> nodes, node_elem(n_);
    mace.segments.clear();
    for (int t = 0; t < mace.num_elements; ++t) {
      const int b = int(nodes.size());
      for (int i = 0; i < n_; ++i) if (el[i] == t) nodes.push_back(i);
      if (int(nodes.size()) > b) mace.segments.push_back({b, int(nodes.size()), t});
    }
    rows.resize(n_);
    for (int k = 0; k < n_; ++k) {
      node_elem[k] = el[nodes[k]];
      rows[nodes[k]] = k;
    }
    mace.N = mace.NR = n_;
    mace.atom_of_node.upload(nodes, own);
    mace.elem.upload(node_elem, own);
    mace.row_of_atom.upload(rows, own);
    mace.elem_all.upload(el, own);
    ev.nl_first.upload(first, own);
    ev.nl_j.upload(j, own);
    ev.nl_S.upload(std::vector<int>(3*j.size() + 3, 0), own);
    ev.celld.upload(std::vector<double>(9, 0.0), own);
    ev.xd.reserve(3*(size_t)n_);
    ev.fd.reserve(3*(size_t)n_);
    mace.reserve(std::max<long>(j.size(), 1));
    CHECK(cudaStreamSynchronize(own));
    n = n_;
  }

  void forward(cudaStream_t stream, const double* x, void* M0, void* M1) override {
    auto& mace = ev.mace;
    use(stream);
    CHECK(cudaMemcpyAsync(ev.xd, x, 3*(size_t)n*sizeof(double), cudaMemcpyDeviceToDevice, stream));
    const Model<P> M = mace.model();
    const Graph<P> G = mace.graph();
    ev.compute_edges(M, G, atoms());
    with_preset(mace.num_channels, mace.L_max, mace.num_channels_node, [&](auto s) {
      mace.template compute_first_layer<decltype(s)>(M, G);
      mace.template compute_second_layer<decltype(s)>(M, G);
    }, mace.L_out);
    const size_t bytes = (size_t)n*num_LM*C*sizeof(P);
    CHECK(cudaMemcpyAsync(M0, G.M0, bytes, cudaMemcpyDeviceToDevice, stream));
    CHECK(cudaMemcpyAsync(M1, G.M1, bytes, cudaMemcpyDeviceToDevice, stream));
  }

  void backward(cudaStream_t stream, const void* dM0, const void* dM1, double* f) override {
    auto& mace = ev.mace;
    use(stream);
    const Model<P> M = mace.model();
    const Graph<P> G = mace.graph();
    const size_t bytes = (size_t)n*num_LM*C*sizeof(P);
    CHECK(cudaMemcpyAsync(G.M0s_adj, dM0, bytes, cudaMemcpyDeviceToDevice, stream));
    CHECK(cudaMemcpyAsync(G.M1_adj, dM1, bytes, cudaMemcpyDeviceToDevice, stream));
    // without ZBL, this sets the pair forces to zero
    k_zbl<<<blocks(mace.N, WARPS), 32*WARPS, 0, stream>>>(M, G);
    with_preset(mace.num_channels, mace.L_max, mace.num_channels_node, [&](auto s) {
      mace.template reverse_second_layer<decltype(s)>(M, G);
      mace.template reverse_first_layer<decltype(s)>(M, G);
    }, mace.L_out);
    ev.compute_forces(M, G, atoms());
    CHECK(cudaMemcpyAsync(f, ev.fd, 3*(size_t)n*sizeof(double), cudaMemcpyDeviceToDevice, stream));
  }
};

}  // namespace

std::shared_ptr<emle_symmetrix::Backbone> emle_symmetrix::backbone(const std::string& file, bool f64) {
  if (f64) return std::make_shared<BackboneImpl<double>>(file);
  return std::make_shared<BackboneImpl<float>>(file);
}
