// SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
// SPDX-License-Identifier: MIT
//
// Definitions shared by the CPU (ops.cpp) and CUDA (ops_cuda.cu) kernels.
#pragma once

#ifdef __CUDACC__
#define EMLE_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define EMLE_HOST_DEVICE inline
#endif
