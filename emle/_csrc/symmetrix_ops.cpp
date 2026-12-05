// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT
//
// torch.ops.emle_symmetrix.backbone: see symmetrix.h and emle/models/_symmetrix.py.

#include "symmetrix.h"

#include <c10/cuda/CUDAStream.h>
#include <torch/autograd.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <limits>
#include <map>
#include <mutex>

namespace {

using torch::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::tensor_list;

// shortcut: one set of atoms for each model, precision and state, so that a CUDA graph is invalid once another
// molecule is evaluated with the same three; key the entries by the atoms if molecules must coexist.
struct Entry {
  std::shared_ptr<emle_symmetrix::Backbone> backbone;
  Tensor numbers, rows;
};

Entry& entry(const std::string& file, bool f64, int64_t state) {
  static std::map<std::tuple<std::string, bool, int64_t>, Entry> entries;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  Entry& e = entries[{file, f64, state}];
  if (!e.backbone) e.backbone = emle_symmetrix::backbone(file, f64);
  return e;
}

class BackboneFunction : public torch::autograd::Function<BackboneFunction> {
 public:
  static tensor_list forward(AutogradContext* ctx, std::string file, int64_t state, Tensor numbers, Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 3, "The positions must be a CUDA tensor [n, 3]");
    const bool f64 = x.scalar_type() == torch::kFloat64;
    Entry& e = entry(file, f64, state);
    auto& b = *e.backbone;
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    // The atoms are read, and set if they have changed, outside CUDA graph capture only: reading them
    // synchronizes with the host. A graph keeps the atoms of the last call before its capture.
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture == cudaStreamCaptureStatusNone && !(e.numbers.defined() && torch::equal(e.numbers, numbers))) {
      const auto z = numbers.to(torch::kCPU, torch::kInt).contiguous();
      b.setup(int(z.numel()), z.data_ptr<int>());
      e.rows = torch::tensor(std::vector<int64_t>(b.rows.begin(), b.rows.end())).to(x.device());
      // In place where possible, for the check of the atoms in graphs captured before.
      if (e.numbers.defined() && e.numbers.sizes() == numbers.sizes()) e.numbers.copy_(numbers);
      else e.numbers = numbers.clone();
    }
    TORCH_CHECK(b.n == x.size(0), "Call the Symmetrix backbone with these atoms before capturing a CUDA graph");
    const auto xd = x.detach().to(torch::kFloat64).contiguous();
    const auto options = x.options().requires_grad(false);
    auto M0 = torch::empty({(int64_t)b.n*b.num_LM, b.C}, options);
    auto M1 = torch::empty({(int64_t)b.n*b.num_LM, b.C}, options);
    b.forward(stream, xd.data_ptr<double>(), M0.data_ptr(), M1.data_ptr());
    // NaN if a graph is replayed, or was captured, with other atoms (of the same number) than those set.
    M0.masked_fill_(e.numbers.ne(numbers).any(), std::numeric_limits<double>::quiet_NaN());
    ctx->saved_data["file"] = file;
    ctx->saved_data["f64"] = f64;
    ctx->saved_data["state"] = state;
    ctx->mark_non_differentiable({e.rows});
    return {M0, M1, e.rows};
  }

  static tensor_list backward(AutogradContext* ctx, tensor_list g) {
    TORCH_CHECK(!torch::GradMode::is_enabled(), "The Symmetrix backbone does not support double backward");
    const bool f64 = ctx->saved_data["f64"].toBool();
    auto& b = *entry(ctx->saved_data["file"].toStringRef(), f64, ctx->saved_data["state"].toInt()).backbone;
    const auto options = torch::TensorOptions().dtype(f64 ? torch::kFloat64 : torch::kFloat32).device(torch::kCUDA);
    for (int i = 0; i < 2; ++i)
      g[i] = g[i].defined() ? g[i].contiguous() : torch::zeros({(int64_t)b.n*b.num_LM, b.C}, options);
    auto f = torch::empty({(int64_t)b.n, (int64_t)3}, options.dtype(torch::kFloat64));
    b.backward(c10::cuda::getCurrentCUDAStream().stream(), g[0].data_ptr(), g[1].data_ptr(), f.data_ptr<double>());
    return {Tensor(), Tensor(), Tensor(), f.neg().to(options)};
  }
};

std::tuple<Tensor, Tensor, Tensor> backbone(std::string file, int64_t state, const Tensor& numbers, const Tensor& x) {
  auto r = BackboneFunction::apply(file, state, numbers, x);
  return {r[0], r[1], r[2]};
}

}  // namespace

TORCH_LIBRARY(emle_symmetrix, m) {
  m.def("backbone(str file, int state, Tensor numbers, Tensor x) -> (Tensor, Tensor, Tensor)", &backbone);
}
