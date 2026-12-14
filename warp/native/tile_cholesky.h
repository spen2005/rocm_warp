// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// tile_cholesky: cooperative scalar Cholesky factorization, solve helper, and
// adjoint, plus the tile_cholesky / tile_cholesky_inplace entry templates and
// the tile_cholesky adjoint dispatch.
//
// The native path also supports builds without libmathdx, and can be selected
// with the enable_mathdx_solver module option or wp.config.enable_mathdx_solver.

#pragma once

#include "tile.h"
#include "tile_matmul.h"
#include "tile_solve.h"

#ifdef __clang__
// disable warnings related to C++17 extensions on CPU JIT builds
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++17-extensions"
#endif  // __clang__

namespace wp {

namespace partitioned_gemm {


// Scalar Cholesky factorization, cooperative across WP_TILE_BLOCK_DIM threads.
//
// Upper=false: A = L L^T, L is lower triangular
// Upper=true:  A = U^T U, U is upper triangular
//
// FP64 CUDA blocks with idle warps share each diagonal computation. Smaller
// blocks retain the register-local diagonal: sharing adds communication without
// eliminating a whole warp's work. FP32 uses the same register-local path.
// All threads participate in the barriers, including cooperative CPU fibers.
template <bool Upper, bool ZeroOpposite = true, typename TileA, typename TileOut>
inline CUDA_CALLABLE void scalar_cholesky_impl(TileA& A, TileOut& Out)
{
    using T = typename TileA::Type;
    constexpr int n = TileA::Layout::Shape::dim(1);

    // Helper: index into the output triangle.
    // Lower: Out(row, col), Upper: Out(col, row)
    auto idx = [](int row, int col) { return Upper ? tile_coord(col, row) : tile_coord(row, col); };

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (is_same<T, float>::value && (n == 16 || n == 27) && WP_TILE_BLOCK_DIM == 32) {
        if (blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1) {
            // One lane owns each factor row. Pivot broadcasts preserve the order of
            // the scalar dot products and all lanes participate in each shuffle.
            const int row = threadIdx.x;
            auto broadcast_pivot = [](float value, int pivot) {
#if defined(__gfx1201__)
                // Every lane reads the same pivot. Use its scalar register value
                // directly instead of routing a constant-lane shuffle through LDS.
                if (__builtin_amdgcn_wavefrontsize() == 32)
                    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), pivot));
#endif
                return __shfl(value, pivot, 32);
            };
            T factors[n];
#pragma unroll
            for (int j = 0; j < n; ++j) {
                T value = row >= j && row < n ? A.data(idx(row, j)) : T {};
#pragma unroll
                for (int k = 0; k < j; ++k) {
                    const T pivot_factor = broadcast_pivot(factors[k], j);
                    value -= factors[k] * pivot_factor;
                }
                const T diagonal = wp::sqrt(broadcast_pivot(value, j));
                const T reciprocal = 1.0 / diagonal;
                factors[j] = row == j ? diagonal : value * reciprocal;
            }
            // All reads finish before the first store when A and Out alias.
            WP_TILE_SYNC();
            if (row < n) {
#pragma unroll
                for (int j = 0; j < n; ++j) {
                    if (row >= j)
                        Out.data(idx(row, j)) = factors[j];
                    else if constexpr (ZeroOpposite)
                        Out.data(idx(row, j)) = T {};
                }
            }
            WP_TILE_SYNC();
            return;
        }
    }
#if defined(__gfx1201__)
    if constexpr (is_same<T, float>::value && WP_TILE_BLOCK_DIM == 32 && n >= 2 && n <= 32 && n != 16 && n != 27) {
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1) {
            const int lane = threadIdx.x;
            auto readlane = [](float value, int source) {
                return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
            };
            auto wave32_sync = []() {
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
            };
            float factors[n];
#pragma unroll
            for (int j = 0; j < n; ++j) {
                float value = (lane >= j && lane < n) ? A.data(idx(lane, j)) : 0.0f;
#pragma unroll
                for (int k = 0; k < j; ++k) {
                    const float pivot_factor = readlane(factors[k], j);
                    value -= factors[k] * pivot_factor;
                }
                const float diag = wp::sqrt(readlane(value, j));
                const float inv_diag = 1.0f / diag;
                factors[j] = (lane == j) ? diag : value * inv_diag;
            }
            // All reads finish before the first store when A and Out alias.
            wave32_sync();
            if (lane < n) {
#pragma unroll
                for (int j = 0; j < n; ++j) {
                    if (lane >= j)
                        Out.data(idx(lane, j)) = factors[j];
                    else if constexpr (ZeroOpposite)
                        Out.data(idx(lane, j)) = 0.0f;
                }
            }
            wave32_sync();
            return;
        }
    } else if constexpr (is_same<T, float>::value && WP_TILE_BLOCK_DIM > 32 && n >= 2 && n <= 32) {
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x >= 32 && blockDim.y == 1 && blockDim.z == 1) {
            WP_TILE_SYNC();
            if (WP_TILE_THREAD_IDX < 32) {
                const int lane = WP_TILE_THREAD_IDX;
                auto readlane = [](float value, int source) {
                    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
                };
                float factors[n];
#pragma unroll
                for (int j = 0; j < n; ++j) {
                    float value = (lane >= j && lane < n) ? A.data(idx(lane, j)) : 0.0f;
#pragma unroll
                    for (int k = 0; k < j; ++k) {
                        const float pivot_factor = readlane(factors[k], j);
                        value -= factors[k] * pivot_factor;
                    }
                    const float diag = wp::sqrt(readlane(value, j));
                    const float inv_diag = 1.0f / diag;
                    factors[j] = (lane == j) ? diag : value * inv_diag;
                }
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
                if (lane < n) {
#pragma unroll
                    for (int j = 0; j < n; ++j) {
                        if (lane >= j)
                            Out.data(idx(lane, j)) = factors[j];
                        else if constexpr (ZeroOpposite)
                            Out.data(idx(lane, j)) = 0.0f;
                    }
                }
            }
            WP_TILE_SYNC();
            return;
        }
    } else if constexpr (is_same<T, float>::value && WP_TILE_BLOCK_DIM == 32 && n >= 33 && n <= 48) {
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1) {
            constexpr int r = n - 32;
            const int lane = threadIdx.x;
            auto readlane = [](float value, int source) {
                return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
            };
            auto wave32_sync = []() {
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
            };
            auto wave32_sum = [](float v) {
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
                const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
                const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
                return lo + hi;
            };

            // Step 1: Factorize top-left 32x32 block A_00 in registers.
            float factors[32];
            float my_inv_diag = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float value = (lane >= j) ? A.data(idx(lane, j)) : 0.0f;
#pragma unroll
                for (int k = 0; k < j; ++k) {
                    const float pivot_factor = readlane(factors[k], j);
                    value -= factors[k] * pivot_factor;
                }
                const float diag = wp::sqrt(readlane(value, j));
                const float inv_diag = 1.0f / diag;
                if (lane == j)
                    my_inv_diag = inv_diag;
                factors[j] = (lane == j) ? diag : value * inv_diag;
            }

            // Step 2: Solve L_00 * L_10^T = A_10^T (or U_00^T * U_01 = A_01) in registers.
            float u01[r];
#pragma unroll
            for (int c = 0; c < r; ++c) {
                u01[c] = A.data(idx(32 + c, lane));
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float lj = factors[j];
#pragma unroll
                for (int c = 0; c < r; ++c) {
                    if (lane == j)
                        u01[c] *= my_inv_diag;
                    const float pivot = readlane(u01[c], j);
                    if (lane > j)
                        u01[c] -= lj * pivot;
                }
            }

            // Load A_11 before any store so A and Out may alias safely.
            float tail[r];
#pragma unroll
            for (int j = 0; j < r; ++j) {
                tail[j] = (lane >= j && lane < r) ? A.data(idx(32 + lane, 32 + j)) : 0.0f;
            }

            wave32_sync();

            // Store L_00 (or U_00) and release factors[32] VGPRs.
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (lane >= j)
                    Out.data(idx(lane, j)) = factors[j];
                else if constexpr (ZeroOpposite)
                    Out.data(idx(lane, j)) = 0.0f;
            }

            // Store L_10 (or U_01) and zero opposite off-diagonal panel if requested.
#pragma unroll
            for (int c = 0; c < r; ++c) {
                Out.data(idx(32 + c, lane)) = u01[c];
                if constexpr (ZeroOpposite)
                    Out.data(idx(lane, 32 + c)) = 0.0f;
            }

            // Step 3: Schur complement S = A_11 - L_10 * L_10^T (or A_11 - U_01^T * U_01).
#pragma unroll
            for (int i = 0; i < r; ++i) {
#pragma unroll
                for (int j = 0; j <= i; ++j) {
                    const float dot = wave32_sum(u01[i] * u01[j]);
                    if (lane == i)
                        tail[j] -= dot;
                }
            }

            // Factorize r x r Schur complement on lanes 0..r-1.
#pragma unroll
            for (int j = 0; j < r; ++j) {
                float value = (lane >= j && lane < r) ? tail[j] : 0.0f;
#pragma unroll
                for (int k = 0; k < j; ++k) {
                    const float pivot_factor = readlane(tail[k], j);
                    value -= tail[k] * pivot_factor;
                }
                const float diag = wp::sqrt(readlane(value, j));
                const float inv_diag = 1.0f / diag;
                tail[j] = (lane == j) ? diag : value * inv_diag;
            }

            // Store L_11 (or U_11).
            if (lane < r) {
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    if (lane >= j)
                        Out.data(idx(32 + lane, 32 + j)) = tail[j];
                    else if constexpr (ZeroOpposite)
                        Out.data(idx(32 + lane, 32 + j)) = 0.0f;
                }
            }

            wave32_sync();
            return;
        }
    }
#endif
#endif

    // Ensure prior per-thread shared-tile writes are visible to all warps before
    // any thread reads A.data(j, j) (mirrors the leading WP_TILE_SYNC() in the
    // MathDx path).
    WP_TILE_SYNC();

    for (int j = 0; j < n; ++j) {
        T inv_s;
#if WP_TILE_DEVICE
        if constexpr (is_same<T, double>::value && WP_TILE_BLOCK_DIM > 32 && WP_TILE_BLOCK_DIM > n) {
            __shared__ T reciprocal;
            if (WP_TILE_THREAD_IDX == 0) {
                T diagonal = A.data(tile_coord(j, j));
                for (int k = 0; k < j; ++k) {
                    T value = Out.data(idx(j, k));
                    diagonal -= value * value;
                }
                diagonal = wp::sqrt(diagonal);
                Out.data(idx(j, j)) = diagonal;
                reciprocal = 1.0 / diagonal;
            }
            // Publish the diagonal and reciprocal before updating the column.
            WP_TILE_SYNC();
            inv_s = reciprocal;
        } else
#endif
        {
            T diagonal = A.data(tile_coord(j, j));

            // In-place callers alias A and Out. Every CPU fiber must read the
            // original diagonal before thread 0 overwrites it.
            WP_TILE_SYNC();

            for (int k = 0; k < j; ++k) {
                T value = Out.data(idx(j, k));
                diagonal -= value * value;
            }
            diagonal = wp::sqrt(diagonal);
            inv_s = 1.0 / diagonal;
            if (WP_TILE_THREAD_IDX == 0)
                Out.data(idx(j, j)) = diagonal;
        }

        // Row updates below the diagonal -- distributed across threads.
        for (int i = j + 1 + WP_TILE_THREAD_IDX; i < n; i += WP_TILE_BLOCK_DIM) {
            T s_i = Upper ? A.data(tile_coord(j, i)) : A.data(tile_coord(i, j));

            for (int k = 0; k < j; ++k) {
                s_i -= Out.data(idx(i, k)) * Out.data(idx(j, k));
            }

            Out.data(idx(i, j)) = s_i * inv_s;
        }

        // Zero out the opposite triangle in column j -- distributed.
        if constexpr (ZeroOpposite) {
            for (int k = j + 1 + WP_TILE_THREAD_IDX; k < n; k += WP_TILE_BLOCK_DIM) {
                Out.data(idx(j, k)) = T {};
            }
        }

        WP_TILE_SYNC();
    }
}


// Cooperative scalar Cholesky adjoint, mirrors the libmathdx adjoint
// structure but uses scalar inner kernels. Replaces the previous
// single-threaded scalar_cholesky_adj_impl (which gated to thread 0 at the
// call site -- correct but underutilized block_dim - 1 threads).
//
// Algorithm: Murray (2016) symmetric-matrix Cholesky derivative.
// Six thread-strided phases over __shared__ scratch buffers, mirroring
// adj_tile_cholesky_impl's libmathdx LTO path verbatim:
//   1. gemm into W1   = adj_Out @ Out^T (Upper) or Out^T @ adj_Out (Lower)
//   2. symmetrize W1, copy into W2 (mirror the stored triangle)
//   3. first triangular solve in-place on W2:  L^T X = W2 (Lower) or U X = W2 (Upper)
//   4. transpose W2 -> W1
//   5. second triangular solve in-place on W1:  L^T B = W1 (Lower) or U B = W1 (Upper)
//   6. accumulate W1 into adj_A.grad on the stored triangle, halving the diagonal.
//
// Each phase ends with WP_TILE_SYNC(). Intra-phase, every thread writes to a
// unique address.
//
// CPU blocks share W1 and W2 through the tile arena. The one-lane
// specialization retains the original local stack arrays.
//
// Upper=false: A = L L^T, Upper=true: A = U^T U
template <bool Upper, typename TileA, typename TileOut>
inline CUDA_CALLABLE void cooperative_scalar_cholesky_adj(TileA& adj_A, TileOut& adj_Out, TileOut& Out)
{
    using T = typename TileA::Type;
    constexpr int n = TileA::Layout::Shape::dim(1);

    // Helper: index into the output triangle.
    // Lower: Out(row, col), Upper: Out(col, row)
    auto idx = [](int row, int col) { return Upper ? tile_coord(col, row) : tile_coord(row, col); };

#if WP_TILE_DEVICE
    __shared__ T W1[n * n];
    __shared__ T W2[n * n];
#else
    T W1_local[WP_TILE_BLOCK_DIM == 1 ? n * n : 1];
    T W2_local[WP_TILE_BLOCK_DIM == 1 ? n * n : 1];
    T* W1;
    T* W2;
    if constexpr (WP_TILE_BLOCK_DIM == 1) {
        W1 = W1_local;
        W2 = W2_local;
    } else {
        W1 = (T*)tile_shared_storage_t::alloc(int(sizeof(T) * n * n));
        W2 = (T*)tile_shared_storage_t::alloc(int(sizeof(T) * n * n));
    }
#endif

    // Phase 1: gemm into W1.
    //   Upper: W1[i,j] = sum_k adj_Out[i,k] * Out[j,k]
    //   Lower: W1[i,j] = sum_k Out[k,i]    * adj_Out[k,j]
    for (int ij = WP_TILE_THREAD_IDX; ij < n * n; ij += WP_TILE_BLOCK_DIM) {
        int i = ij / n;
        int j = ij % n;
        T s = T(0);
        for (int k = 0; k < n; ++k) {
            if constexpr (Upper)
                s += adj_Out.grad(tile_coord(i, k)) * Out.data(tile_coord(j, k));
            else
                s += Out.data(tile_coord(k, i)) * adj_Out.grad(tile_coord(k, j));
        }
        W1[ij] = s;
    }
    WP_TILE_SYNC();

    // Phase 2: symmetrize W1 and copy into W2.
    //   Upper: keep triu, mirror to lower (W2[i,j] = W1[j,i] for i > j; else W1[i,j])
    //   Lower: keep tril, mirror to upper (W2[i,j] = W1[j,i] for i < j; else W1[i,j])
    for (int ij = WP_TILE_THREAD_IDX; ij < n * n; ij += WP_TILE_BLOCK_DIM) {
        int row = ij / n;
        int col = ij % n;
        bool mirror = Upper ? (row > col) : (row < col);
        W2[ij] = mirror ? W1[col * n + row] : W1[ij];
    }
    WP_TILE_SYNC();

    // Phase 3: solve L^T X = W2 (Lower) or U X = W2 (Upper) in-place into W2.
    //   Distribute over k columns; sequential descending i within column.
    for (int k = WP_TILE_THREAD_IDX; k < n; k += WP_TILE_BLOCK_DIM) {
        for (int i = n - 1; i >= 0; --i) {
            T s = W2[i * n + k];
            for (int j = i + 1; j < n; ++j)
                s -= Out.data(idx(j, i)) * W2[j * n + k];
            T diag = Out.data(tile_coord(i, i));
            W2[i * n + k] = (diag != T(0.0f)) ? s / diag : s;
        }
    }
    WP_TILE_SYNC();

    // Phase 4: transpose W2 into W1.
    for (int ij = WP_TILE_THREAD_IDX; ij < n * n; ij += WP_TILE_BLOCK_DIM) {
        int row = ij / n;
        int col = ij % n;
        W1[ij] = W2[col * n + row];
    }
    WP_TILE_SYNC();

    // Phase 5: solve L^T B = W1 (Lower) or U B = W1 (Upper) in-place into W1.
    for (int k = WP_TILE_THREAD_IDX; k < n; k += WP_TILE_BLOCK_DIM) {
        for (int i = n - 1; i >= 0; --i) {
            T s = W1[i * n + k];
            for (int j = i + 1; j < n; ++j)
                s -= Out.data(idx(j, i)) * W1[j * n + k];
            T diag = Out.data(tile_coord(i, i));
            W1[i * n + k] = (diag != T(0.0f)) ? s / diag : s;
        }
    }
    WP_TILE_SYNC();

    // Phase 6: accumulate W1 into adj_A.grad on the stored triangle.
    // Diagonal halved because B = A_bar + A_bar^T double-counts it. Writes via
    // tile_coord(row, col) directly (no Upper-swap) -- W1 and adj_A share the
    // same layout, so the gradient lands at the correct indices for both
    // Upper and Lower (the in_triangle predicate selects which half is
    // populated).
    for (int ij = WP_TILE_THREAD_IDX; ij < n * n; ij += WP_TILE_BLOCK_DIM) {
        int row = ij / n;
        int col = ij % n;
        bool in_triangle = Upper ? (row <= col) : (row >= col);
        if (in_triangle) {
            T scale = (row == col) ? T(0.5) : T(1);
            adj_A.grad(tile_coord(row, col)) += scale * W1[row * n + col];
        }
    }
    WP_TILE_SYNC();

#if !WP_TILE_DEVICE
    if constexpr (WP_TILE_BLOCK_DIM > 1) {
        tile_shared_storage_t::alloc(-int(sizeof(T) * n * n));
        tile_shared_storage_t::alloc(-int(sizeof(T) * n * n));
    }
#endif
}


}  // namespace partitioned_gemm


// Cholesky factorization (out-of-place) implementation.
// Upper=false: produces lower-triangular L s.t. A = L L^T, zeros upper triangle.
// Upper=true:  produces upper-triangular U s.t. A = U^T U, zeros lower triangle.
template <bool Upper, typename Fwd, typename TileA, typename TileOut>
CUDA_CALLABLE TileOut& tile_cholesky_impl(Fwd fun_forward, TileA& A, TileOut& Out)
{
    static_assert(TileA::Layout::Shape::N == 2, "Expected TileA::Layout::Shape::N == 2");
    static_assert(TileOut::Layout::Shape::N == 2, "Expected TileOut::Layout::Shape::N == 2");

    static_assert(TileA::Layout::Shape::dim(0) == TileA::Layout::Shape::dim(1), "Expected TileA to be square");
    static_assert(TileOut::Layout::Shape::dim(0) == TileOut::Layout::Shape::dim(1), "Expected TileOut to be square");
    static_assert(
        TileA::Layout::Shape::dim(0) == TileOut::Layout::Shape::dim(0),
        "Expected A and Out to have the same number of rows"
    );
    static_assert(
        TileA::Layout::Shape::dim(1) == TileOut::Layout::Shape::dim(1),
        "Expected A and Out to have the same number of columns"
    );

    Out = A;

#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    partitioned_gemm::scalar_cholesky_impl<Upper>(A, Out);
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        partitioned_gemm::scalar_cholesky_impl<Upper>(A, Out);
    } else {
        // TODO: for batched Cholesky, need one info per batch
        __shared__ int info[1];

        if (WP_TILE_THREAD_IDX == 0) {
            info[0] = 0;
        }

        WP_TILE_SYNC();

        fun_forward(Out.data.ptr, info);

        WP_TILE_SYNC();

        // TODO: for batched Cholesky, check all batches
#if defined(_DEBUG)
        if (WP_TILE_THREAD_IDX == 0 && info[0] != 0) {
            printf("Non-zero status in Cholesky factorization, got %d\n", info[0]);
        }
#endif

        // Zero-out the opposite triangular part
        WP_PRAGMA_UNROLL
        for (int i = WP_TILE_THREAD_IDX; i < TileOut::Layout::Size; i += WP_TILE_BLOCK_DIM) {
            auto c = TileOut::Layout::coord_from_linear(i);

            if (Upper ? (c[0] > c[1]) : (c[0] < c[1]))
                Out.data(c) = 0.0;
        }

        WP_TILE_SYNC();
    }
#endif

    return Out;
}


template <bool Upper, typename BkwdGemm, typename BkwdTrsm, typename TileA, typename TileOut>
CUDA_CALLABLE void
adj_tile_cholesky_impl(BkwdGemm fun_bkwd_gemm, BkwdTrsm fun_bkwd_trsm, TileOut& Out, TileA& adj_A, TileOut& adj_Out)
{
    using T = typename TileA::Type;
    constexpr int n = TileA::Layout::Shape::dim(1);

#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0

    // CPU (block_dim == 1) or GPU-without-mathdx: cooperative scalar adjoint.
    // Leading sync mirrors the libmathdx branch below: be defensive against
    // upstream hazards on Out / adj_Out before Phase 1 reads from them.
    WP_TILE_SYNC();
    partitioned_gemm::cooperative_scalar_cholesky_adj<Upper>(adj_A, adj_Out, Out);

#else

    if constexpr (wp_is_null_func<BkwdGemm>::value) {
        // GPU with mathdx build but backward LTOs absent (e.g. enable_backward
        // disabled, or enable_mathdx_solver=False at the module level):
        // cooperative scalar adjoint.
        WP_TILE_SYNC();
        partitioned_gemm::cooperative_scalar_cholesky_adj<Upper>(adj_A, adj_Out, Out);
    } else {
        __shared__ T W1[n * n];
        __shared__ T W2[n * n];

        T alpha_one = T(1);
        T beta_zero = T(0);
        WP_TILE_SYNC();

        // P = adj_Out @ Out^T (upper) or Out^T @ adj_Out (lower)
        if constexpr (Upper) {
            fun_bkwd_gemm(&alpha_one, adj_Out.grad.ptr, Out.data.ptr, &beta_zero, W1);
        } else {
            fun_bkwd_gemm(&alpha_one, Out.data.ptr, adj_Out.grad.ptr, &beta_zero, W1);
        }
        WP_TILE_SYNC();

        // Symmetrize P: mirror the stored triangle to the other side (preserving the diagonal).
        // Upper: keep triu, mirror to lower; Lower: keep tril, mirror to upper.
        for (int idx = WP_TILE_THREAD_IDX; idx < n * n; idx += WP_TILE_BLOCK_DIM) {
            int row = idx / n;
            int col = idx % n;
            bool mirror = Upper ? (row > col) : (row < col);
            if (mirror)
                W2[idx] = W1[col * n + row];
            else
                W2[idx] = W1[idx];
        }
        WP_TILE_SYNC();

        // Solve L^T X = S (lower) or U X = S (upper), in-place into W2
        fun_bkwd_trsm(Out.data.ptr, W2);
        WP_TILE_SYNC();

        // Transpose X into W1
        for (int idx = WP_TILE_THREAD_IDX; idx < n * n; idx += WP_TILE_BLOCK_DIM) {
            int row = idx / n;
            int col = idx % n;
            W1[idx] = W2[col * n + row];
        }
        WP_TILE_SYNC();

        // Solve L^T B = X^T (lower) or U B = X^T (upper), in-place into W1
        fun_bkwd_trsm(Out.data.ptr, W1);
        WP_TILE_SYNC();

        // Accumulate B into adj_A.grad (upper or lower triangle only).
        // Diagonal halved because B = A_bar + A_bar^T double-counts it.
        // W1 and adj_A share same layout so gradient accumulates at correct indices.
        for (int idx = WP_TILE_THREAD_IDX; idx < n * n; idx += WP_TILE_BLOCK_DIM) {
            int row = idx / n;
            int col = idx % n;
            bool in_triangle = Upper ? (row <= col) : (row >= col);
            if (in_triangle) {
                T scale = (row == col) ? T(0.5) : T(1);
                adj_A.grad(tile_coord(row, col)) += scale * W1[row * n + col];
            }
        }
    }

#endif

    WP_TILE_SYNC();
}

// Cholesky factorization (inplace) implementation.
template <bool Upper, bool ZeroOpposite, typename Fwd, typename TileA>
CUDA_CALLABLE void tile_cholesky_inplace_impl(Fwd fun_forward, TileA& A)
{
    static_assert(TileA::Layout::Shape::N == 2, "Expected TileA::Layout::Shape::N == 2");
    static_assert(TileA::Layout::Shape::dim(0) == TileA::Layout::Shape::dim(1), "Expected TileA to be square");

#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    partitioned_gemm::scalar_cholesky_impl<Upper, ZeroOpposite>(A, A);
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        partitioned_gemm::scalar_cholesky_impl<Upper, ZeroOpposite>(A, A);
    } else {
        // TODO: for batched Cholesky, need one info per batch
        __shared__ int info[1];

        if (WP_TILE_THREAD_IDX == 0) {
            info[0] = 0;
        }

        WP_TILE_SYNC();

        fun_forward(A.data.ptr, info);

        WP_TILE_SYNC();

        // TODO: for batched Cholesky, check all batches
#if defined(_DEBUG)
        if (WP_TILE_THREAD_IDX == 0 && info[0] != 0) {
            printf("Non-zero status in Cholesky factorization, got %d\n", info[0]);
        }
#endif

        // cuSolverDx leaves the opposite triangle as it was; the triangular solves don't read it
        if constexpr (ZeroOpposite) {
            WP_PRAGMA_UNROLL
            for (int i = WP_TILE_THREAD_IDX; i < TileA::Layout::Size; i += WP_TILE_BLOCK_DIM) {
                auto c = TileA::Layout::coord_from_linear(i);

                if (Upper ? (c[0] > c[1]) : (c[0] < c[1]))
                    A.data(c) = 0.0;
            }

            WP_TILE_SYNC();
        }
    }
#endif
}

// Cholesky (out-of-place): tile_cholesky<false>(...) for lower, tile_cholesky<true>(...) for upper
template <bool Upper, typename Fwd, typename BkwdGemm, typename BkwdTrsm, typename TileA, typename TileOut>
CUDA_CALLABLE TileOut&
tile_cholesky(Fwd fun_forward, BkwdGemm fun_bkwd_gemm, BkwdTrsm fun_bkwd_trsm, TileA& A, TileOut& Out)
{
    return tile_cholesky_impl<Upper>(fun_forward, A, Out);
}

// Adjoint of Cholesky (out-of-place, Murray 2016, "Differentiation of the Cholesky decomposition"):
// adj_tile_cholesky<false>(...) for lower, adj_tile_cholesky<true>(...) for upper
template <bool Upper, typename Fwd, typename BkwdGemm, typename BkwdTrsm, typename TileA, typename TileOut>
CUDA_CALLABLE void adj_tile_cholesky(
    Fwd fun_forward,
    BkwdGemm fun_bkwd_gemm,
    BkwdTrsm fun_bkwd_trsm,
    TileA& A,
    TileOut& Out,
    Fwd adj_fun_forward,
    BkwdGemm adj_fun_bkwd_gemm,
    BkwdTrsm adj_fun_bkwd_trsm,
    TileA& adj_A,
    TileOut& adj_Out,
    TileOut& adj_ret
)
{
    adj_tile_cholesky_impl<Upper>(fun_bkwd_gemm, fun_bkwd_trsm, Out, adj_A, adj_Out);
}

// Cholesky (inplace): tile_cholesky_inplace<Upper, ZeroOpposite>(...); Upper selects the factored triangle
template <bool Upper, bool ZeroOpposite, typename Fwd, typename TileA>
CUDA_CALLABLE void tile_cholesky_inplace(Fwd fun_forward, TileA& A)
{
    tile_cholesky_inplace_impl<Upper, ZeroOpposite>(fun_forward, A);
}

#if defined(__HIP_DEVICE_COMPILE__)
template <bool CachePivots = false, typename TileY, typename TileX, typename Load, typename Store>
inline CUDA_CALLABLE void hip_cholesky_solve_wave(float (&factors)[27], TileY& Y, TileX& X, Load load, Store store)
{
    constexpr int n = 27;
    const int lane = threadIdx.x;
    auto broadcast = [](float value, int source) {
#if defined(__gfx1201__) || defined(__gfx1036__)
        return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
#else
        return __shfl(value, source, 32);
#endif
    };
    float rhs = lane < n ? Y.data(tile_coord(lane)) : 0.0f;
#pragma unroll
    for (int j = 0; j < n; ++j) {
        float value = load(j);
#pragma unroll
        for (int k = 0; k < j; ++k)
            value -= factors[k] * broadcast(factors[k], j);
        const float diagonal = wp::sqrt(broadcast(value, j));
        const float reciprocal = 1.0 / diagonal;
        factors[j] = lane == j ? diagonal : value * reciprocal;
        if (lane == j && diagonal != 0.0f)
            rhs /= diagonal;
        const float pivot = broadcast(rhs, j);
        if (lane > j && lane < n)
            rhs -= factors[j] * pivot;
    }
    store();
#if defined(__gfx1201__) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS) && defined(__OPTIMIZE__) && defined(NDEBUG) && !defined(WP_VERIFY_FP)
#define WP_HIP_CACHE_SOLVED_PIVOTS
    float solved[CachePivots ? n : 1];
#endif
#pragma unroll
    for (int i = n - 1; i >= 0; --i) {
        float value = broadcast(rhs, i);
#pragma unroll
        for (int j = i + 1; j < n; ++j) {
#ifdef WP_HIP_CACHE_SOLVED_PIVOTS
            if constexpr (CachePivots) {
                const float factor = broadcast(factors[i], j);
                // Negate the factor to preserve the original RDNA4 FMA's NaN sign and payload.
                asm("s_fmac_f32 %0, %1, %2" : "+s"(value) : "s"(-factor), "s"(solved[j]));
            } else
#endif
            {
                value -= broadcast(factors[i], j) * broadcast(rhs, j);
            }
        }
        if (lane == i)
            rhs = factors[i] != 0.0f ? value / factors[i] : value;
#ifdef WP_HIP_CACHE_SOLVED_PIVOTS
        if constexpr (CachePivots)
            solved[i] = broadcast(rhs, i);
#undef WP_HIP_CACHE_SOLVED_PIVOTS
#endif
    }
    if (lane < n)
        X.data(tile_coord(lane)) = rhs;
    WP_TILE_SYNC();
}

// This source is emitted only for executables compiled and launched with a 32-thread tile.
// The first 27 lanes use uniform readlane sources, also valid in the first half of a wave64.
template <bool CachePivots = false, typename TileY, typename TileX>
inline CUDA_CALLABLE void hip_cholesky_solve_rows(float (&factors)[27], TileY& Y, TileX& X)
{
    hip_cholesky_solve_wave<CachePivots>(factors, Y, X, [&](int j) { return factors[j]; }, []() {});
}
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
// DPP row_share requires a constant column number.
template <int J> struct hip_chol_index {
    static constexpr int value = J;
};

template <int Count, int J = 0, typename F>
__device__ __forceinline__ void hip_chol_columns(F f)
{
    if constexpr (J < Count) {
        f(hip_chol_index<J>{});
        hip_chol_columns<Count, J + 1>(f);
    }
}

template <int J, int Rows>
__device__ __forceinline__ float hip_chol_update(float value, const float (&factors)[Rows])
{
#pragma unroll
    for (int k = 0; k < J; ++k) {
        const float x = factors[k];
#if defined(WP_HIP_FUSE_CHOL_ROWS)
        // Only lanes >= J and < Rows consume the result. When those lanes
        // share a 16-lane row, the FMA can broadcast its own second operand.
        if constexpr (Rows <= 16 || J >= 16) {
            asm("v_fmac_f32_dpp %0, -%1, %1 row_share:%2" : "+v"(value) : "v"(x), "n"(J & 15));
            continue;
        }
#endif
        const int pivot = __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), J);
        value -= x * __builtin_bit_cast(float, pivot);
    }
    return value;
}

template <int N, bool Upper, typename LoadTri, typename StoreL>
inline __device__ void hip_wave32_cholesky_solve_reg_core(
    float& val0, float& val1, LoadTri load_tri, StoreL store_l)
{
    static_assert(N >= 2 && N <= 48, "hip_wave32_cholesky_solve_reg_core supports 2 <= N <= 48");
    const int lane = threadIdx.x & 31;
    auto readlane = [](float value, int source) {
        return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
    };
    auto wave32_sum = [](float v) {
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
        v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
        const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
        const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
        return lo + hi;
    };

    if constexpr (N <= 32) {
        float factors[N];
        float my_solve_inv_diag = 1.0f;
        hip_chol_columns<N>([&](auto tag) {
            constexpr int j = decltype(tag)::value;
            float value = (lane >= j && lane < N) ? load_tri(lane, j) : 0.0f;
            value = hip_chol_update<j>(value, factors);
            const float diag_sq = readlane(value, j);
            const float inv_diag = (diag_sq > 0.0f) ? rsqrtf(diag_sq) : 0.0f;
            const float diag = diag_sq * inv_diag;
            const float solve_inv_diag = (diag_sq > 0.0f) ? inv_diag : 1.0f;
            if (lane == j)
                my_solve_inv_diag = solve_inv_diag;
            factors[j] = (lane == j) ? diag : value * inv_diag;
            if (lane == j)
                val0 *= solve_inv_diag;
            const float pivot = readlane(val0, j);
            if (lane > j && lane < N)
                val0 -= factors[j] * pivot;
            __builtin_amdgcn_sched_barrier(0);
        });
        store_l(factors, nullptr, nullptr);
        if (lane == N - 1)
            val0 *= my_solve_inv_diag;
#pragma unroll
        for (int i = N - 2; i >= 0; --i) {
            float dot;
            if (i == N - 2) {
                dot = readlane(factors[i] * val0, N - 1);
            } else if (i >= 15) {
                float v = (lane > i && lane < N) ? (factors[i] * val0) : 0.0f;
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
                dot = readlane(v, 16);
            } else {
                const float prod = (lane > i && lane < N) ? (factors[i] * val0) : 0.0f;
                dot = wave32_sum(prod);
            }
            if (lane == i)
                val0 = (val0 - dot) * my_solve_inv_diag;
        }
    } else {
        constexpr int r = N - 32;
        float factors[32];
        float my_inv_diag0 = 0.0f;
        float my_solve_inv_diag0 = 1.0f;
        hip_chol_columns<32>([&](auto tag) {
            constexpr int j = decltype(tag)::value;
            float value = (lane >= j) ? load_tri(lane, j) : 0.0f;
            value = hip_chol_update<j>(value, factors);
            const float diag_sq = readlane(value, j);
            const float inv_diag = (diag_sq > 0.0f) ? rsqrtf(diag_sq) : 0.0f;
            const float diag = diag_sq * inv_diag;
            const float solve_inv_diag = (diag_sq > 0.0f) ? inv_diag : 1.0f;
            if (lane == j) {
                my_inv_diag0 = inv_diag;
                my_solve_inv_diag0 = solve_inv_diag;
            }
            factors[j] = (lane == j) ? diag : value * inv_diag;
            if (lane == j)
                val0 *= solve_inv_diag;
            const float pivot = readlane(val0, j);
            if (lane > j)
                val0 -= factors[j] * pivot;
            __builtin_amdgcn_sched_barrier(0);
        });

        float u01[r];
#pragma unroll
        for (int c = 0; c < r; ++c) {
            u01[c] = load_tri(32 + c, lane);
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float lj = factors[j];
#pragma unroll
            for (int c = 0; c < r; ++c) {
                if (lane == j)
                    u01[c] *= my_inv_diag0;
                const float pivot = readlane(u01[c], j);
                if (lane > j)
                    u01[c] -= lj * pivot;
            }
        }

        float tail[r];
#pragma unroll
        for (int j = 0; j < r; ++j) {
            tail[j] = (lane >= j && lane < r) ? load_tri(32 + lane, 32 + j) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < r; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                const float dot = wave32_sum(u01[i] * u01[j]);
                if (lane == i)
                    tail[j] -= dot;
            }
        }

#pragma unroll
        for (int c = 0; c < r; ++c) {
            const float dot = wave32_sum(u01[c] * val0);
            if (lane == c)
                val1 -= dot;
        }

        float my_solve_inv_diag1 = 1.0f;
        hip_chol_columns<r>([&](auto tag) {
            constexpr int j = decltype(tag)::value;
            float value = (lane >= j && lane < r) ? tail[j] : 0.0f;
            value = hip_chol_update<j>(value, tail);
            const float diag_sq = readlane(value, j);
            const float inv_diag = (diag_sq > 0.0f) ? rsqrtf(diag_sq) : 0.0f;
            const float diag = diag_sq * inv_diag;
            const float solve_inv_diag = (diag_sq > 0.0f) ? inv_diag : 1.0f;
            if (lane == j)
                my_solve_inv_diag1 = solve_inv_diag;
            tail[j] = (lane == j) ? diag : value * inv_diag;
            if (lane == j)
                val1 *= solve_inv_diag;
            const float pivot = readlane(val1, j);
            if (lane > j && lane < r)
                val1 -= tail[j] * pivot;
        });

        store_l(factors, u01, tail);

        if (lane == r - 1)
            val1 *= my_solve_inv_diag1;
#pragma unroll
        for (int i = r - 2; i >= 0; --i) {
            float dot;
            if (i == r - 2) {
                dot = readlane(tail[i] * val1, r - 1);
            } else {
                float v = (lane > i && lane < r) ? (tail[i] * val1) : 0.0f;
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
                dot = readlane(v, 0);
            }
            if (lane == i)
                val1 = (val1 - dot) * my_solve_inv_diag1;
        }

#pragma unroll
        for (int c = 0; c < r; ++c) {
            const float xc = readlane(val1, c);
            val0 -= u01[c] * xc;
        }

        if (lane == 31)
            val0 *= my_solve_inv_diag0;
#pragma unroll
        for (int i = 30; i >= 0; --i) {
            float dot;
            if (i == 30) {
                dot = readlane(factors[30] * val0, 31);
            } else if (i >= 15) {
                float v = (lane > i) ? (factors[i] * val0) : 0.0f;
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x164, 0xf, 0xf, true));
                v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x168, 0xf, 0xf, true));
                dot = readlane(v, 16);
            } else {
                const float prod = (lane > i) ? (factors[i] * val0) : 0.0f;
                dot = wave32_sum(prod);
            }
            if (lane == i)
                val0 = (val0 - dot) * my_solve_inv_diag0;
        }
    }
}

template <int N, bool BoundsCheck>
inline __device__ void hip_wave32_load_1d(const array_t<float>& arr, int off, float& v0, float& v1)
{
    const int lane = threadIdx.x & 31;
    const int idx0 = off + lane;
    constexpr int n0 = N < 32 ? N : 32;
    if (lane < n0 && (!BoundsCheck || unsigned(idx0) < unsigned(arr.shape[0]))) {
        v0 = *reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(arr.data) + int64_t(idx0) * int64_t(arr.strides[0]));
    } else {
        v0 = 0.0f;
    }
    if constexpr (N > 32) {
        constexpr int r = N - 32;
        const int idx1 = off + 32 + lane;
        if (lane < r && (!BoundsCheck || unsigned(idx1) < unsigned(arr.shape[0]))) {
            v1 = *reinterpret_cast<const float*>(
                reinterpret_cast<const char*>(arr.data) + int64_t(idx1) * int64_t(arr.strides[0]));
        } else {
            v1 = 0.0f;
        }
    } else {
        v1 = 0.0f;
    }
}

template <int N, bool BoundsCheck>
inline __device__ void hip_wave32_store_1d(array_t<float>& arr, int off, float v0, float v1)
{
    const int lane = threadIdx.x & 31;
    const int idx0 = off + lane;
    constexpr int n0 = N < 32 ? N : 32;
    if (lane < n0 && (!BoundsCheck || unsigned(idx0) < unsigned(arr.shape[0]))) {
        *reinterpret_cast<float*>(
            reinterpret_cast<char*>(arr.data) + int64_t(idx0) * int64_t(arr.strides[0])) = v0;
    }
    if constexpr (N > 32) {
        constexpr int r = N - 32;
        const int idx1 = off + 32 + lane;
        if (lane < r && (!BoundsCheck || unsigned(idx1) < unsigned(arr.shape[0]))) {
            *reinterpret_cast<float*>(
                reinterpret_cast<char*>(arr.data) + int64_t(idx1) * int64_t(arr.strides[0])) = v1;
        }
    }
}

template <int N>
inline __device__ float hip_wave32_reduce_add(float v0, float v1)
{
    const int lane = threadIdx.x & 31;
    constexpr int n0 = N < 32 ? N : 32;
    float acc = (lane < n0) ? v0 : 0.0f;
    if constexpr (N > 32) {
        if (lane < (N - 32))
            acc += v1;
    }
    acc += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0xb1, 0xf, 0xf, true));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0x4e, 0xf, 0xf, true));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0x164, 0xf, 0xf, true));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, acc), 0x168, 0xf, 0xf, true));
    const float lo = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, acc), 0));
    const float hi = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, acc), 16));
    return lo + hi;
}

template <int N>
inline __device__ vec_t<2, float> hip_wave32_reduce_add(vec_t<2, float> v0, vec_t<2, float> v1)
{
    return vec_t<2, float>(
        hip_wave32_reduce_add<N>(v0[0], v1[0]),
        hip_wave32_reduce_add<N>(v0[1], v1[1]));
}

template <int N, bool Upper, bool MatBoundsCheck>
inline __device__ void hip_wave32_cholesky_solve_direct_reg(
    const array_t<float>& A_arr, int off0, int off1, float rhs0, float rhs1, float& sol0, float& sol1)
{
    sol0 = rhs0;
    sol1 = rhs1;
    const char* const base = reinterpret_cast<const char*>(A_arr.data);
    const int64_t s0 = int64_t(A_arr.strides[0]);
    const int64_t s1 = int64_t(A_arr.strides[1]);
    const int shape0 = A_arr.shape[0];
    const int shape1 = A_arr.shape[1];
    auto load_tri = [&](int row, int col) -> float {
        const int r_i = (Upper ? col : row) + off0;
        const int c_i = (Upper ? row : col) + off1;
        if constexpr (MatBoundsCheck) {
            if (unsigned(r_i) >= unsigned(shape0) || unsigned(c_i) >= unsigned(shape1))
                return 0.0f;
        }
        return *reinterpret_cast<const float*>(base + int64_t(r_i) * s0 + int64_t(c_i) * s1);
    };
    auto noop_store = [](const float*, const float*, const float*) {};
    hip_wave32_cholesky_solve_reg_core<N, Upper>(sol0, sol1, load_tri, noop_store);
}

template <int N, bool Upper, bool IdxBoundsCheck>
inline __device__ void hip_wave32_cholesky_solve_indexed_reg(
    const array_t<float>& M_arr,
    const array_t<int>& elemid_arr,
    int idx_off,
    int val_off,
    float rhs0,
    float rhs1,
    float& sol0,
    float& sol1)
{
    sol0 = rhs0;
    sol1 = rhs1;
    auto load_tri = [&](int row, int col) -> float {
        const int r_i = Upper ? col : row;
        const int c_i = Upper ? row : col;
        const int64_t idx_pos = int64_t(idx_off) + int64_t(r_i * N + c_i);
        if constexpr (IdxBoundsCheck) {
            if (idx_pos < 0 || idx_pos >= int64_t(elemid_arr.shape[0]))
                return 0.0f;
        }
        const int elem_idx = *reinterpret_cast<const int*>(
            reinterpret_cast<const char*>(elemid_arr.data) + idx_pos * int64_t(elemid_arr.strides[0]));
        const int64_t mapped = int64_t(val_off) + int64_t(elem_idx);
        if (mapped < 0 || mapped >= int64_t(M_arr.shape[0]))
            return 0.0f;
        return *reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(M_arr.data) + mapped * int64_t(M_arr.strides[0]));
    };
    auto noop_store = [](const float*, const float*, const float*) {};
    hip_wave32_cholesky_solve_reg_core<N, Upper>(sol0, sol1, load_tri, noop_store);
}

template <int N, bool Upper, bool MatBoundsCheck, typename TileY, typename TileX>
inline __device__ TileX& hip_wave32_cholesky_solve_direct(
    const array_t<float>& A_arr, int off0, int off1, TileY& Y, TileX& X)
{
    const int lane = threadIdx.x & 31;
    constexpr int n0 = N < 32 ? N : 32;
    float val0 = (lane < n0) ? Y.data(tile_coord(lane)) : 0.0f;
    float val1 = 0.0f;
    if constexpr (N > 32) {
        if (lane < (N - 32))
            val1 = Y.data(tile_coord(32 + lane));
    }
    hip_wave32_cholesky_solve_direct_reg<N, Upper, MatBoundsCheck>(A_arr, off0, off1, val0, val1, val0, val1);
    if (lane < n0)
        X.data(tile_coord(lane)) = val0;
    if constexpr (N > 32) {
        if (lane < (N - 32))
            X.data(tile_coord(32 + lane)) = val1;
    }
    WP_TILE_SYNC();
    return X;
}

template <int N, bool Upper, bool IdxBoundsCheck, typename TileY, typename TileX>
inline __device__ TileX& hip_wave32_cholesky_solve_indexed(
    const array_t<float>& M_arr, const array_t<int>& elemid_arr, int idx_off, int val_off, TileY& Y, TileX& X)
{
    const int lane = threadIdx.x & 31;
    constexpr int n0 = N < 32 ? N : 32;
    float val0 = (lane < n0) ? Y.data(tile_coord(lane)) : 0.0f;
    float val1 = 0.0f;
    if constexpr (N > 32) {
        if (lane < (N - 32))
            val1 = Y.data(tile_coord(32 + lane));
    }
    hip_wave32_cholesky_solve_indexed_reg<N, Upper, IdxBoundsCheck>(
        M_arr, elemid_arr, idx_off, val_off, val0, val1, val0, val1);
    if (lane < n0)
        X.data(tile_coord(lane)) = val0;
    if constexpr (N > 32) {
        if (lane < (N - 32))
            X.data(tile_coord(32 + lane)) = val1;
    }
    WP_TILE_SYNC();
    return X;
}
#endif

// Codegen pairs a shared factor with a fresh, disjoint vector RHS and result.
template <bool Upper, bool ZeroOpposite, typename TileA, typename TileY, typename TileX>
inline CUDA_CALLABLE TileX& hip_cholesky_factor_solve(TileA& A, TileY& Y, TileX& X)
{
    constexpr int n = TileA::Layout::Shape::dim(1);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1036__))
    if constexpr (n == 27) {
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1) {
            const int lane = threadIdx.x;
            auto index = [](int row, int col) { return Upper ? tile_coord(col, row) : tile_coord(row, col); };
            float factors[27];
            auto load = [&](int j) { return lane >= j && lane < 27 ? A.data(index(lane, j)) : 0.0f; };
            auto store = [&]() {
                // Keep the in-place factor visible to all later uses, including its aliases.
                if (lane < 27) {
#pragma unroll
                    for (int j = 0; j < 27; ++j) {
                        if (lane >= j)
                            A.data(index(lane, j)) = factors[j];
                        else if constexpr (ZeroOpposite)
                            A.data(index(lane, j)) = 0.0f;
                    }
                }
            };
            hip_cholesky_solve_wave(factors, Y, X, load, store);
            return X;
        }
    }
#if defined(__gfx1201__)
    else if constexpr (is_same<typename TileA::Type, float>::value && WP_TILE_BLOCK_DIM == 32 && n >= 2 && n <= 48 && n != 16) {
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1) {
            const int lane = threadIdx.x;
            auto index = [](int row, int col) { return Upper ? tile_coord(col, row) : tile_coord(row, col); };
            constexpr int n0 = n < 32 ? n : 32;
            float val0 = (lane < n0) ? Y.data(tile_coord(lane)) : 0.0f;
            float val1 = 0.0f;
            if constexpr (n > 32) {
                if (lane < (n - 32))
                    val1 = Y.data(tile_coord(32 + lane));
            }
            auto load_tri = [&](int row, int col) -> float { return A.data(index(row, col)); };
            auto store_l = [&](const float* factors, const float* u01, const float* tail) {
                WP_TILE_SYNC();
                if constexpr (n <= 32) {
                    if (lane < n) {
#pragma unroll
                        for (int j = 0; j < n; ++j) {
                            if (lane >= j)
                                A.data(index(lane, j)) = factors[j];
                            else if constexpr (ZeroOpposite)
                                A.data(index(lane, j)) = 0.0f;
                        }
                    }
                } else {
                    constexpr int r = n - 32;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        if (lane >= j)
                            A.data(index(lane, j)) = factors[j];
                        else if constexpr (ZeroOpposite)
                            A.data(index(lane, j)) = 0.0f;
                    }
#pragma unroll
                    for (int c = 0; c < r; ++c) {
                        A.data(index(32 + c, lane)) = u01[c];
                        if constexpr (ZeroOpposite)
                            A.data(index(lane, 32 + c)) = 0.0f;
                    }
                    if (lane < r) {
#pragma unroll
                        for (int j = 0; j < r; ++j) {
                            if (lane >= j)
                                A.data(index(32 + lane, 32 + j)) = tail[j];
                            else if constexpr (ZeroOpposite)
                                A.data(index(32 + lane, 32 + j)) = 0.0f;
                        }
                    }
                }
            };
            hip_wave32_cholesky_solve_reg_core<n, Upper>(val0, val1, load_tri, store_l);
            if (lane < n0)
                X.data(tile_coord(lane)) = val0;
            if constexpr (n > 32) {
                if (lane < (n - 32))
                    X.data(tile_coord(32 + lane)) = val1;
            }
            WP_TILE_SYNC();
            return X;
        }
    }
#endif
#endif
    tile_cholesky_inplace<Upper, ZeroOpposite>(0, A);
    return tile_cholesky_solve<Upper>(0, A, Y, X);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
namespace hip_blocked_cholesky_detail {

inline __device__ constexpr int off_idx(int tr, int tc) { return ((tr * (9 - tr)) >> 1) + (tc - 1); }

inline __device__ float readlane_f32(float value, int source)
{
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
}

inline __device__ void wave32_sync()
{
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");
}

constexpr int kTileElems = 256;
constexpr int kRhsElems = 96;
constexpr int kWorkspaceBytes = (3 * kTileElems + kRhsElems) * int(sizeof(float));  // 3,456 B

inline __device__ void load_tile_16x16(float* __restrict__ dst_lds, const float* src, int row_stride, int lane)
{
    const bool aligned4 = ((reinterpret_cast<size_t>(src) & 15u) == 0u) && ((row_stride & 3) == 0);
    if (aligned4) {
        const int c4 = (lane & 3) << 2;
        const int r_base = lane >> 2;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r0 = (step << 3) + r_base;
            const float4 v = *reinterpret_cast<const float4*>(src + r0 * row_stride + c4);
            *reinterpret_cast<float4*>(dst_lds + r0 * 16 + c4) = v;
        }
    } else {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r0 = (step << 1) + (lane >> 4);
            const int c0 = lane & 15;
            dst_lds[r0 * 16 + c0] = src[r0 * row_stride + c0];
        }
    }
}

inline __device__ void store_tile_16x16(float* dst, const float* __restrict__ src_lds, int row_stride, int lane)
{
    const bool aligned4 = ((reinterpret_cast<size_t>(dst) & 15u) == 0u) && ((row_stride & 3) == 0);
    if (aligned4) {
        const int c4 = (lane & 3) << 2;
        const int r_base = lane >> 2;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r0 = (step << 3) + r_base;
            const float4 v = *reinterpret_cast<const float4*>(src_lds + r0 * 16 + c4);
            *reinterpret_cast<float4*>(dst + r0 * row_stride + c4) = v;
        }
    } else {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r0 = (step << 1) + (lane >> 4);
            const int c0 = lane & 15;
            dst[r0 * row_stride + c0] = src_lds[r0 * 16 + c0];
        }
    }
}

inline __device__ void zero_tile_16x16(float* dst, int row_stride, int lane)
{
    const bool aligned4 = ((reinterpret_cast<size_t>(dst) & 15u) == 0u) && ((row_stride & 3) == 0);
    if (aligned4) {
        const int c4 = (lane & 3) << 2;
        const int r_base = lane >> 2;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r0 = (step << 3) + r_base;
            *reinterpret_cast<float4*>(dst + r0 * row_stride + c4) = z;
        }
    } else {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r0 = (step << 1) + (lane >> 4);
            const int c0 = lane & 15;
            dst[r0 * row_stride + c0] = 0.0f;
        }
    }
}

inline __device__ unsigned int load_tile_16x16_nz(
    float* __restrict__ dst_lds, const float* src, int row_stride, bool mask_last_col, int lane)
{
    unsigned int val_nz = 0u;
    const bool aligned4 = ((reinterpret_cast<size_t>(src) & 15u) == 0u) && ((row_stride & 3) == 0);
    if (aligned4) {
        const int c4 = (lane & 3) << 2;
        const int r_base = lane >> 2;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r0 = (step << 3) + r_base;
            float4 v = *reinterpret_cast<const float4*>(src + r0 * row_stride + c4);
            if (mask_last_col && c4 == 12)
                v.w = 0.0f;
            *reinterpret_cast<float4*>(dst_lds + r0 * 16 + c4) = v;
            val_nz |= (__builtin_bit_cast(unsigned int, v.x) & 0x7fffffffu);
            val_nz |= (__builtin_bit_cast(unsigned int, v.y) & 0x7fffffffu);
            val_nz |= (__builtin_bit_cast(unsigned int, v.z) & 0x7fffffffu);
            val_nz |= (__builtin_bit_cast(unsigned int, v.w) & 0x7fffffffu);
        }
    } else {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r0 = (step << 1) + (lane >> 4);
            const int c0 = lane & 15;
            const float val = (mask_last_col && c0 == 15) ? 0.0f : src[r0 * row_stride + c0];
            dst_lds[r0 * 16 + c0] = val;
            val_nz |= (__builtin_bit_cast(unsigned int, val) & 0x7fffffffu);
        }
    }
    return val_nz;
}

}  // namespace hip_blocked_cholesky_detail

// High-occupancy (18 waves/CU, 3,456 B dynamic LDS) 6x6 (16x16) blocked Cholesky
// augmented factorization + backward solve for wave32 gfx1201 (block_dim == 32).
// Uses a 15-bit SGPR sparsity mask to skip zero-tile loads/SYRK/GEMM/TRSM/GEMV
// while keeping U_out cached in L0/L1/L2 and smem_rhs[96] resident in LDS.
template <bool WithNewtonDecrement, int VectorSize>
inline __device__ bool hip_blocked_cholesky_augmented_factorize_solve_96(
    const array_t<float>& A,
    const array_t<float>& b,
    int matrix_size,
    array_t<float>& U_out,
    array_t<float>& result_out,
    vec_t<2, float>* ret_sums
)
{
    using namespace hip_blocked_cholesky_detail;
    if (__builtin_amdgcn_wavefrontsize() != 32 || blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1)
        return false;
    if (matrix_size <= 0 || matrix_size > 96 || (matrix_size & 15) != 0)
        return false;
    if (A.strides[1] != int(sizeof(float)) || (A.strides[0] & 3) != 0)
        return false;
    if (U_out.strides[1] != int(sizeof(float)) || (U_out.strides[0] & 3) != 0)
        return false;
    if ((b.strides[0] & 3) != 0 || (result_out.strides[0] & 3) != 0)
        return false;
    if constexpr (WithNewtonDecrement) {
        if (VectorSize <= 0 || VectorSize > 96)
            return false;
    }

    const int lane = threadIdx.x;
    const int ntiles = matrix_size >> 4;
    const int a_s0 = A.strides[0] >> 2;
    const int u_s0 = U_out.strides[0] >> 2;
    const int b_s0 = b.strides[0] >> 2;
    const int r_s0 = result_out.strides[0] >> 2;

    const float* a_ptr = A.data;
    float* u_ptr = U_out.data;
    const float* b_ptr = b.data;
    float* r_ptr = result_out.data;

    float* ws = reinterpret_cast<float*>(tile_shared_storage_t::alloc(kWorkspaceBytes));
    float* diag_tile = ws;
    float* work_tile = ws + kTileElems;
    float* u_tile_a = ws + 2 * kTileElems;
    float* u_tile_b = work_tile;
    float* smem_rhs = ws + 3 * kTileElems;

    // 1. Load b into smem_rhs[0..matrix_size-1] and zero padding [matrix_size..95] (matches tile_zeros(96, 1)).
    for (int i = lane; i < 96; i += 32)
        smem_rhs[i] = (i < matrix_size) ? b_ptr[i * b_s0] : 0.0f;
    wave32_sync();

    // 2. Blocked Cholesky factorization (A = U^T U) with 15-bit SGPR sparsity mask.
    const int bi = (lane >> 3) << 2;
    const int bj = (lane & 7) << 1;
    unsigned int nz_mask = 0u;

    for (int tk = 0; tk < ntiles; ++tk) {
        const int base_k = tk << 4;
        const bool k_is_last = (tk == ntiles - 1);

        // 2a. Load diagonal tile A[tk, tk] into diag_tile.
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r0 = (step << 1) + (lane >> 4);
            const int c0 = lane & 15;
            float val = a_ptr[(base_k + r0) * a_s0 + (base_k + c0)];
            if (k_is_last && c0 == 15)
                val = (r0 == 15) ? 1.0e30f : smem_rhs[base_k + r0];
            diag_tile[r0 * 16 + c0] = val;
        }
        WP_TILE_SYNC();

        // 2b. Diagonal SYRK: diag_tile -= sum_{tj < tk, nz(tj, tk)} U[tj, tk]^T * U[tj, tk]
        bool has_syrk = false;
        for (int tj = 0; tj < tk; ++tj)
            has_syrk |= ((nz_mask & (1u << off_idx(tj, tk))) != 0u);
        if (has_syrk) {
            float acc[4][2];
            if (bi <= bj + 1) {
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj)
                        acc[si][sj] = diag_tile[(bi + si) * 16 + (bj + sj)];
                }
            }
            for (int tj = 0; tj < tk; ++tj) {
                if (!(nz_mask & (1u << off_idx(tj, tk))))
                    continue;
                const int base_j = tj << 4;
                load_tile_16x16(u_tile_a, u_ptr + base_j * u_s0 + base_k, u_s0, lane);
                wave32_sync();
                if (bi <= bj + 1) {
#pragma unroll 2
                    for (int m = 0; m < 16; ++m) {
                        const float* row_m = u_tile_a + m * 16;
                        const float4 av = *reinterpret_cast<const float4*>(row_m + bi);
                        const float2 bv = *reinterpret_cast<const float2*>(row_m + bj);
                        acc[0][0] = fmaf(-av.x, bv.x, acc[0][0]);
                        acc[0][1] = fmaf(-av.x, bv.y, acc[0][1]);
                        acc[1][0] = fmaf(-av.y, bv.x, acc[1][0]);
                        acc[1][1] = fmaf(-av.y, bv.y, acc[1][1]);
                        acc[2][0] = fmaf(-av.z, bv.x, acc[2][0]);
                        acc[2][1] = fmaf(-av.z, bv.y, acc[2][1]);
                        acc[3][0] = fmaf(-av.w, bv.x, acc[3][0]);
                        acc[3][1] = fmaf(-av.w, bv.y, acc[3][1]);
                    }
                }
                wave32_sync();
            }
            if (bi <= bj + 1) {
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj) {
                        const int r = bi + si;
                        const int c = bj + sj;
                        if (r <= c)
                            diag_tile[r * 16 + c] = acc[si][sj];
                    }
                }
            }
            wave32_sync();
        }

        // 2c. Diagonal POTRF (wave32 readlane Cholesky) + cached store of U_out[tk, tk].
        {
            float factors[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float val = (lane >= j && lane < 16) ? diag_tile[j * 16 + lane] : 0.0f;
#pragma unroll
                for (int m = 0; m < j; ++m) {
                    const float pf = readlane_f32(factors[m], j);
                    val = fmaf(-factors[m], pf, val);
                }
                const float diag = wp::sqrt(readlane_f32(val, j));
                const float inv_diag = 1.0f / diag;
                factors[j] = (lane == j) ? diag : val * inv_diag;
            }
            if (lane < 16) {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    diag_tile[j * 16 + lane] = (j <= lane) ? factors[j] : 0.0f;
            }
            if (k_is_last && lane == 15) {
#pragma unroll
                for (int j = 0; j < 15; ++j)
                    smem_rhs[base_k + j] = factors[j];
                smem_rhs[base_k + 15] = 0.0f;
            }
            WP_TILE_SYNC();
            store_tile_16x16(u_ptr + base_k * u_s0 + base_k, diag_tile, u_s0, lane);
        }

        // 2d. Off-diagonal panel tiles (tk, ti), ti > tk.
        for (int ti = tk + 1; ti < ntiles; ++ti) {
            const int base_i = ti << 4;
            const bool i_is_last = (ti == ntiles - 1);
            unsigned int val_nz = 0u;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int r0 = (step << 1) + (lane >> 4);
                const int c0 = lane & 15;
                const float val = (i_is_last && c0 == 15) ? smem_rhs[base_k + r0]
                                                          : a_ptr[(base_k + r0) * a_s0 + (base_i + c0)];
                work_tile[r0 * 16 + c0] = val;
                val_nz |= (__builtin_bit_cast(unsigned int, val) & 0x7fffffffu) != 0u;
            }
            bool nz = (__ballot(val_nz != 0u) != 0ULL);

            bool has_gemm = false;
            for (int tj = 0; tj < tk; ++tj) {
                if ((nz_mask & (1u << off_idx(tj, tk))) && (nz_mask & (1u << off_idx(tj, ti)))) {
                    has_gemm = true;
                    break;
                }
            }

            if (has_gemm) {
                wave32_sync();
                float acc[4][2];
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj)
                        acc[si][sj] = nz ? work_tile[(bi + si) * 16 + (bj + sj)] : 0.0f;
                }
                wave32_sync();
                for (int tj = 0; tj < tk; ++tj) {
                    if (!(nz_mask & (1u << off_idx(tj, tk))) || !(nz_mask & (1u << off_idx(tj, ti))))
                        continue;
                    const int base_j = tj << 4;
                    load_tile_16x16(u_tile_a, u_ptr + base_j * u_s0 + base_k, u_s0, lane);
                    load_tile_16x16(u_tile_b, u_ptr + base_j * u_s0 + base_i, u_s0, lane);
                    wave32_sync();
#pragma unroll 2
                    for (int m = 0; m < 16; ++m) {
                        const float* row_k = u_tile_a + m * 16;
                        const float* row_i = u_tile_b + m * 16;
                        const float4 av = *reinterpret_cast<const float4*>(row_k + bi);
                        const float2 bv = *reinterpret_cast<const float2*>(row_i + bj);
                        acc[0][0] = fmaf(-av.x, bv.x, acc[0][0]);
                        acc[0][1] = fmaf(-av.x, bv.y, acc[0][1]);
                        acc[1][0] = fmaf(-av.y, bv.x, acc[1][0]);
                        acc[1][1] = fmaf(-av.y, bv.y, acc[1][1]);
                        acc[2][0] = fmaf(-av.z, bv.x, acc[2][0]);
                        acc[2][1] = fmaf(-av.z, bv.y, acc[2][1]);
                        acc[3][0] = fmaf(-av.w, bv.x, acc[3][0]);
                        acc[3][1] = fmaf(-av.w, bv.y, acc[3][1]);
                    }
                    wave32_sync();
                }
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj)
                        work_tile[(bi + si) * 16 + (bj + sj)] = acc[si][sj];
                }
                nz = true;
            }

            if (!nz) {
                if (u_ptr != a_ptr) {
#pragma unroll
                    for (int step = 0; step < 8; ++step) {
                        const int r0 = (step << 1) + (lane >> 4);
                        const int c0 = lane & 15;
                        u_ptr[(base_k + r0) * u_s0 + (base_i + c0)] = 0.0f;
                    }
                }
                continue;
            }

            WP_TILE_SYNC();
            if (lane < 16) {
                float solved[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float val = work_tile[i * 16 + lane];
#pragma unroll
                    for (int j = 0; j < i; ++j)
                        val = fmaf(-diag_tile[j * 16 + i], solved[j], val);
                    const float diag = diag_tile[i * 16 + i];
                    solved[i] = (diag != 0.0f) ? (val / diag) : val;
                    work_tile[i * 16 + lane] = solved[i];
                }
                if (i_is_last && lane == 15) {
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        smem_rhs[base_k + i] = solved[i];
                }
            }
            nz_mask |= (1u << off_idx(tk, ti));
            WP_TILE_SYNC();
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int r0 = (step << 1) + (lane >> 4);
                const int c0 = lane & 15;
                u_ptr[(base_k + r0) * u_s0 + (base_i + c0)] = work_tile[r0 * 16 + c0];
            }
            WP_TILE_SYNC();
        }
    }

    // 3. Backward solve: U x = y (skipping zero tiles via nz_mask, 32-lane split-K GEMV + wave32 readlane TRSV).
    const int v_row = lane & 15;
    const int v_half = lane >> 4;
    const int v_kbase = v_half * 8;

    for (int ti = ntiles - 1; ti >= 0; --ti) {
        const int base_i = ti << 4;
        float acc = 0.0f;
        for (int tj = ti + 1; tj < ntiles; ++tj) {
            if (!(nz_mask & (1u << off_idx(ti, tj))))
                continue;
            const int base_j = tj << 4;
            load_tile_16x16(u_tile_a, u_ptr + base_i * u_s0 + base_j, u_s0, lane);
            wave32_sync();
            const float* u_row = u_tile_a + v_row * 16;
            const float* x_j = smem_rhs + base_j;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_row[v_kbase + kk], x_j[v_kbase + kk], acc);
            wave32_sync();
        }
        const float sum_ij = acc + __shfl_xor(acc, 16, 32);

        // diag_tile already holds U_out[ntiles - 1, ntiles - 1] on the first iteration.
        if (ti < ntiles - 1) {
            load_tile_16x16(diag_tile, u_ptr + base_i * u_s0 + base_i, u_s0, lane);
            wave32_sync();
        }
        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
        float val = (lane < 16) ? (smem_rhs[base_i + lane] - sum_ij) : 0.0f;
#pragma unroll
        for (int j = 15; j >= 0; --j) {
            if (lane == j && diag != 0.0f)
                val *= inv_diag;
            const float pivot = readlane_f32(val, j);
            if (lane < j)
                val = fmaf(-diag_tile[lane * 16 + j], pivot, val);
        }
        if (lane < 16)
            smem_rhs[base_i + lane] = val;
        wave32_sync();
    }

    // 4. Write result_out + Newton decrement sums.
    vec_t<2, float> sums(0.0f, 0.0f);
    if constexpr (WithNewtonDecrement) {
        float ss = 0.0f;
        float gs = 0.0f;
        for (int i = lane; i < VectorSize; i += 32) {
            const float sol = smem_rhs[i];
            const float g = b_ptr[i * b_s0];
            ss = fmaf(sol, sol, ss);
            gs = fmaf(g, sol, gs);
            r_ptr[i * r_s0] = -sol;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss += __shfl_xor(ss, offset, 32);
            gs += __shfl_xor(gs, offset, 32);
        }
        sums[0] = ss;
        sums[1] = gs;
    } else {
        for (int i = lane; i < 96; i += 32)
            r_ptr[i * r_s0] = smem_rhs[i];
    }
    *ret_sums = sums;

    wave32_sync();
    tile_shared_storage_t::alloc(-kWorkspaceBytes);
    return true;
}

// RAII wave32 96-bit exact dirty-row sideband accumulator for incremental Hessian updates.
// Sideband layout per world (uint32[nworld, 4]):
//   word 0: bits [0..14] = u_nz_mask, bits [24..26] = ntiles, bit 29 = prev_zero_valid, bit 30 = valid_u, bit 31 = retry_full
//   word 1: exact dirty rows [0..31]  (panels 0 and 1)
//   word 2: exact dirty rows [32..63] (panels 2 and 3)
//   word 3: exact dirty rows [64..95] (panels 4 and 5)
struct HipCholSidebandDirtyAccum {
    uint32* sb_row;
    int world_idx;
    unsigned int dirty_r0;
    unsigned int dirty_r1;
    unsigned int dirty_r2;

    inline __device__ HipCholSidebandDirtyAccum(const array_t<uint32>& sb, int w)
        : sb_row(nullptr), world_idx(w), dirty_r0(0u), dirty_r1(0u), dirty_r2(0u)
    {
        if (sb.data != nullptr && sb.strides[1] == int(sizeof(uint32)) && (sb.strides[0] & 3) == 0 && w >= 0
            && w < sb.shape[0] && sb.shape[1] >= 4) {
            sb_row = sb.data + size_t(w) * size_t(sb.strides[0] >> 2);
        }
    }

    inline __device__ void mark_row(int idx)
    {
        if (unsigned(idx) < 32u)
            dirty_r0 |= (1u << idx);
        else if (unsigned(idx) < 64u)
            dirty_r1 |= (1u << (idx - 32));
        else if (unsigned(idx) < 96u)
            dirty_r2 |= (1u << (idx - 64));
    }

    inline __device__ void mark(int r, int c)
    {
        mark_row(r);
        mark_row(c);
    }

    inline __device__ ~HipCholSidebandDirtyAccum()
    {
        unsigned int r0 = dirty_r0;
        unsigned int r1 = dirty_r1;
        unsigned int r2 = dirty_r2;
        if (__any((r0 | r1 | r2) != 0u) && sb_row != nullptr) {
            const unsigned int active_mask = static_cast<unsigned int>(__activemask());
            if (active_mask == 0xffffffffu && __all(world_idx == __shfl(world_idx, 0, 32))) {
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    r0 |= __shfl_xor(r0, offset, 32);
                    r1 |= __shfl_xor(r1, offset, 32);
                    r2 |= __shfl_xor(r2, offset, 32);
                }
                if ((threadIdx.x & 31u) == 0u) {
                    if (r0 != 0u)
                        ::atomicOr(sb_row + 1, r0);
                    if (r1 != 0u)
                        ::atomicOr(sb_row + 2, r1);
                    if (r2 != 0u)
                        ::atomicOr(sb_row + 3, r2);
                }
            } else {
                if (r0 != 0u)
                    ::atomicOr(sb_row + 1, r0);
                if (r1 != 0u)
                    ::atomicOr(sb_row + 2, r1);
                if (r2 != 0u)
                    ::atomicOr(sb_row + 3, r2);
            }
        }
    }
};

// Lookup table mapping upper-triangular flat index e in [0, 527] (rownnz <= 32)
// to row index ii = floor((sqrt(8*e + 1) - 1) / 2).
inline __device__ int hip_inc_tri_c(int clamped)
{
    static constexpr unsigned char kTriC[528] = {
         0,  1,  1,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  4,  4,  5,
         5,  5,  5,  5,  5,  6,  6,  6,  6,  6,  6,  6,  7,  7,  7,  7,
         7,  7,  7,  7,  8,  8,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,
         9,  9,  9,  9,  9,  9,  9, 10, 10, 10, 10, 10, 10, 10, 10, 10,
        10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13,
        13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16,
        16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17,
        17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18,
        18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19,
        19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
        19, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21,
        21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22,
        22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22,
        22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23,
        23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24,
        24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
        24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25,
        25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 26,
        26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26,
        26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27,
        27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
        27, 27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28,
        28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28,
        28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29,
        29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29,
        29, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
        30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
        31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31,
        31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31,
    };
    if (clamped < 528)
        return static_cast<int>(kTriC[clamped]);
    return static_cast<int>((wp::sqrt(float(8 * clamped + 1)) - 1.0f) * 0.5f);
}

// Wave32-exclusive preloaded incremental Hessian scatter with 128-bit popcount distinctness proof
// (supports arbitrary column order including 2-body contacts) and O(1) per-row dirty_p marking.
inline __device__ bool hip_inc_hessian_sideband_wave(
    const array_t<int>& colind_arr,
    const array_t<float>& val_arr,
    array_t<float>& h_out,
    int world,
    int lane,
    int rownnz,
    int rowadr,
    int n_entries,
    float sign,
    HipCholSidebandDirtyAccum& sb_accum)
{
    if (rownnz <= 0 || n_entries <= 0)
        return true;
    if (rownnz > 32 || n_entries > 528 || (threadIdx.x & 31) != lane || __activemask() != 0xffffffffu)
        return false;
    const int h_rows = h_out.shape[1];
    const int h_cols = h_out.shape[2];
    if (h_rows <= 0 || h_cols <= 0 || h_rows > 128 || h_cols > 128)
        return false;
    if (colind_arr.strides[2] != int(sizeof(int)) || (colind_arr.strides[0] & 3) != 0
        || val_arr.strides[2] != int(sizeof(float)) || (val_arr.strides[0] & 3) != 0
        || h_out.strides[2] != int(sizeof(float)) || (h_out.strides[1] & 3) != 0 || (h_out.strides[0] & 3) != 0)
        return false;
    if (world < 0 || world >= h_out.shape[0] || world >= colind_arr.shape[0] || world >= val_arr.shape[0]
        || colind_arr.shape[1] <= 0 || val_arr.shape[1] <= 0)
        return false;
    const int flat_len = colind_arr.shape[2];
    if (rowadr < 0 || rowadr + rownnz > flat_len || rowadr + rownnz > val_arr.shape[2])
        return false;

    const int* c_ptr = colind_arr.data + size_t(world) * size_t(colind_arr.strides[0] >> 2) + rowadr;
    const float* j_ptr = val_arr.data + size_t(world) * size_t(val_arr.strides[0] >> 2) + rowadr;
    const int my_col = (lane < rownnz) ? c_ptr[lane] : -1;
    const float my_j = (lane < rownnz) ? j_ptr[lane] : 0.0f;

    const bool ok = (lane >= rownnz) || (my_col >= 0 && my_col < h_rows && my_col < h_cols);
    if (!__all(ok))
        return false;

    // 128-bit popcount proof of pairwise distinct column indices across all lanes (any order).
    unsigned long long lo = (lane < rownnz && my_col < 64) ? (1ull << my_col) : 0ull;
    unsigned long long hi = (lane < rownnz && my_col >= 64) ? (1ull << (my_col - 64)) : 0ull;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo |= __shfl_xor(lo, off, 32);
        hi |= __shfl_xor(hi, off, 32);
    }
    if (static_cast<int>(__popcll(lo) + __popcll(hi)) != rownnz)
        return false;

    if (sign == 0.0f)
        return true;

    sb_accum.dirty_r0 |= static_cast<unsigned int>(lo);
    sb_accum.dirty_r1 |= static_cast<unsigned int>(lo >> 32);
    sb_accum.dirty_r2 |= static_cast<unsigned int>(hi);

    float* h_plane = h_out.data + size_t(world) * size_t(h_out.strides[0] >> 2);
    const int h_s1 = h_out.strides[1] >> 2;
    for (int base = 0; base < n_entries; base += 32) {
        const int entry = base + lane;
        const int clamped = (entry < n_entries) ? entry : 0;
        const int ii = hip_inc_tri_c(clamped);
        const int jj = clamped - ((ii * (ii + 1)) >> 1);
        const float Ji = __shfl(my_j, ii, 32);
        const float Jj = __shfl(my_j, jj, 32);
        const int ci = __shfl(my_col, ii, 32);
        const int cj = __shfl(my_col, jj, 32);
        const float hval = sign * Ji * Jj;
        if (entry < n_entries && hval != 0.0f) {
            const int r = (ci < cj) ? ci : cj;
            const int c = (ci < cj) ? cj : ci;
            float* p = h_plane + r * h_s1 + c;
            *p = *p + hval;
        }
    }
    return true;
}

// Wave32-exclusive batched incremental Hessian scatter (up to 4 consecutive changed rows
// sharing identical rownnz <= 32 and colind[0..rownnz-1]).
// Returns 0 to fall back to the original atomic_add inner loop, or 1..4 rows consumed.
template <bool WithSideband>
inline __device__ int hip_inc_hessian_wave_batch_impl(
    const array_t<int>& changed_ids,
    const array_t<float>& D_arr,
    const array_t<int>& state_arr,
    const array_t<int>& rownnz_arr,
    const array_t<int>& rowadr_arr,
    const array_t<int>& colind_arr,
    const array_t<float>& val_arr,
    array_t<float>& h_out,
    int world,
    int lane,
    int change_idx,
    int n_changes,
    int slots,
    int rownnz,
    int rowadr,
    int n_entries,
    float sign,
    int active_value,
    const launch_bounds_t<3>& dim,
    HipCholSidebandDirtyAccum* sb_accum)
{
    if (rownnz <= 0 || n_entries <= 0)
        return 1;
    if (rownnz > 32 || n_entries > 528)
        return 0;
    if (slots != 1 || dim.shape[1] != 1 || dim.shape[2] != 32 || (blockDim.x & 31) != 0
        || __builtin_amdgcn_wavefrontsize() != 32 || (threadIdx.x & 31) != lane || __activemask() != 0xffffffffu)
        return 0;
    const int h_rows = h_out.shape[1];
    const int h_cols = h_out.shape[2];
    if (h_rows <= 0 || h_cols <= 0 || h_rows > 128 || h_cols > 128)
        return 0;
    if (colind_arr.strides[2] != int(sizeof(int)) || (colind_arr.strides[0] & 3) != 0
        || val_arr.strides[2] != int(sizeof(float)) || (val_arr.strides[0] & 3) != 0
        || h_out.strides[2] != int(sizeof(float)) || (h_out.strides[1] & 3) != 0 || (h_out.strides[0] & 3) != 0
        || h_out.data == val_arr.data)
        return 0;
    if (world < 0 || world >= h_out.shape[0] || world >= colind_arr.shape[0] || world >= val_arr.shape[0]
        || colind_arr.shape[1] <= 0 || val_arr.shape[1] <= 0)
        return 0;
    const int flat_len = colind_arr.shape[2];
    if (rowadr < 0 || rowadr + rownnz > flat_len || rowadr + rownnz > val_arr.shape[2])
        return 0;

    const int* c_base = colind_arr.data + size_t(world) * size_t(colind_arr.strides[0] >> 2);
    const float* j_base = val_arr.data + size_t(world) * size_t(val_arr.strides[0] >> 2);
    const int my_col = (lane < rownnz) ? c_base[rowadr + lane] : -1;
    const float my_j0 = (sign != 0.0f && lane < rownnz) ? j_base[rowadr + lane] : 0.0f;

    const bool ok = (lane >= rownnz) || (my_col >= 0 && my_col < h_rows && my_col < h_cols);
    if (!__all(ok))
        return 0;

    // 128-bit popcount proof of pairwise distinct column indices across all lanes (any order).
    unsigned long long lo = (lane < rownnz && my_col < 64) ? (1ull << my_col) : 0ull;
    unsigned long long hi = (lane < rownnz && my_col >= 64) ? (1ull << (my_col - 64)) : 0ull;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo |= __shfl_xor(lo, off, 32);
        hi |= __shfl_xor(hi, off, 32);
    }
    if (static_cast<int>(__popcll(lo) + __popcll(hi)) != rownnz)
        return 0;

    float s_k[4] = { sign, 0.0f, 0.0f, 0.0f };
    float j_k[4] = { my_j0, 0.0f, 0.0f, 0.0f };
    int batch_n = 1;
    bool any_nonzero_sign = (sign != 0.0f);

    if (world < changed_ids.shape[0] && world < D_arr.shape[0] && world < state_arr.shape[0]
        && world < rownnz_arr.shape[0] && world < rowadr_arr.shape[0] && change_idx >= 0) {
        const int max_batch = wp::min(4, n_changes - change_idx);
        for (int k = 1; k < max_batch; ++k) {
            const int next_idx = change_idx + k;
            if (next_idx >= changed_ids.shape[1])
                break;
            const int next_efc = *wp::address(changed_ids, world, next_idx);
            if (next_efc < 0 || next_efc >= rownnz_arr.shape[1] || next_efc >= rowadr_arr.shape[1]
                || next_efc >= D_arr.shape[1] || next_efc >= state_arr.shape[1])
                break;
            if (*wp::address(rownnz_arr, world, next_efc) != rownnz)
                break;
            const int next_adr = *wp::address(rowadr_arr, world, next_efc);
            if (next_adr < 0 || next_adr + rownnz > flat_len || next_adr + rownnz > val_arr.shape[2])
                break;
            const int next_col = (lane < rownnz) ? c_base[next_adr + lane] : -1;
            if (!__all(next_col == my_col))
                break;
            const float next_D = *wp::address(D_arr, world, next_efc);
            const int next_st = *wp::address(state_arr, world, next_efc);
            const float next_s = (next_st == active_value) ? next_D : -next_D;
            s_k[k] = next_s;
            j_k[k] = (next_s != 0.0f && lane < rownnz) ? j_base[next_adr + lane] : 0.0f;
            any_nonzero_sign = any_nonzero_sign || (next_s != 0.0f);
            batch_n = k + 1;
        }
    }

    if (!any_nonzero_sign)
        return batch_n;

    if (WithSideband) {
        sb_accum->dirty_r0 |= static_cast<unsigned int>(lo);
        sb_accum->dirty_r1 |= static_cast<unsigned int>(lo >> 32);
        sb_accum->dirty_r2 |= static_cast<unsigned int>(hi);
    }

    float* h_plane = h_out.data + size_t(world) * size_t(h_out.strides[0] >> 2);
    const int h_s1 = h_out.strides[1] >> 2;
    for (int base = 0; base < n_entries; base += 32) {
        const int entry = base + lane;
        const int clamped = (entry < n_entries) ? entry : 0;
        const int ii = hip_inc_tri_c(clamped);
        const int jj = clamped - ((ii * (ii + 1)) >> 1);
        const int ci = __shfl(my_col, ii, 32);
        const int cj = __shfl(my_col, jj, 32);
        float hval = s_k[0] * __shfl(j_k[0], ii, 32) * __shfl(j_k[0], jj, 32);
        if (batch_n > 1)
            hval += s_k[1] * __shfl(j_k[1], ii, 32) * __shfl(j_k[1], jj, 32);
        if (batch_n > 2)
            hval += s_k[2] * __shfl(j_k[2], ii, 32) * __shfl(j_k[2], jj, 32);
        if (batch_n > 3)
            hval += s_k[3] * __shfl(j_k[3], ii, 32) * __shfl(j_k[3], jj, 32);
        if (entry < n_entries && hval != 0.0f) {
            const int r = (ci < cj) ? ci : cj;
            const int c = (ci < cj) ? cj : ci;
            float* p = h_plane + r * h_s1 + c;
            *p = *p + hval;
        }
    }
    return batch_n;
}

inline __device__ int hip_inc_hessian_sideband_wave_batch(
    const array_t<int>& changed_ids,
    const array_t<float>& D_arr,
    const array_t<int>& state_arr,
    const array_t<int>& rownnz_arr,
    const array_t<int>& rowadr_arr,
    const array_t<int>& colind_arr,
    const array_t<float>& val_arr,
    array_t<float>& h_out,
    int world,
    int lane,
    int change_idx,
    int n_changes,
    int slots,
    int rownnz,
    int rowadr,
    int n_entries,
    float sign,
    int active_value,
    const launch_bounds_t<3>& dim,
    HipCholSidebandDirtyAccum& sb_accum)
{
    return hip_inc_hessian_wave_batch_impl<true>(
        changed_ids, D_arr, state_arr, rownnz_arr, rowadr_arr, colind_arr, val_arr, h_out, world, lane, change_idx,
        n_changes, slots, rownnz, rowadr, n_entries, sign, active_value, dim, &sb_accum);
}

inline __device__ int hip_inc_hessian_wave_nosideband(
    const array_t<int>& changed_ids,
    const array_t<float>& D_arr,
    const array_t<int>& state_arr,
    const array_t<int>& rownnz_arr,
    const array_t<int>& rowadr_arr,
    const array_t<int>& colind_arr,
    const array_t<float>& val_arr,
    array_t<float>& h_out,
    int world,
    int lane,
    int change_idx,
    int n_changes,
    int slots,
    int rownnz,
    int rowadr,
    int n_entries,
    float sign,
    int active_value,
    const launch_bounds_t<3>& dim)
{
    return hip_inc_hessian_wave_batch_impl<false>(
        changed_ids, D_arr, state_arr, rownnz_arr, rowadr_arr, colind_arr, val_arr, h_out, world, lane, change_idx,
        n_changes, slots, rownnz, rowadr, n_entries, sign, active_value, dim, nullptr);
}

// High-occupancy (18 waves/CU, 3,456 B dynamic LDS) 6x6 (16x16) blocked Cholesky
// augmented factorization + backward solve with 64-bit per-world sideband panel reuse.
//   Mode == 0 (chol_initial): full sparse-masked factorization + publish sideband[w, 0..1].
//   Mode == 1 (chol_loop):    propagate dirty_panel_mask through prev_u_nz, skip clean panels
//                             during factorization while running forward TRSV/GEMV on smem_rhs,
//                             and fall back to full factorization on any invalid/non-finite pivot.
template <bool WithNewtonDecrement, int VectorSize, int Mode, bool SkipZeroU = false>
inline __device__ bool hip_blocked_cholesky_augmented_factorize_solve_96_sideband(
    const array_t<float>& A,
    const array_t<float>& b,
    int matrix_size,
    array_t<float>& U_out,
    array_t<float>& result_out,
    const array_t<uint32>& sideband,
    int world_idx,
    vec_t<2, float>* ret_sums
)
{
    using namespace hip_blocked_cholesky_detail;
    if (__builtin_amdgcn_wavefrontsize() != 32 || blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1)
        return false;
    if (matrix_size <= 0 || matrix_size > 96 || (matrix_size & 15) != 0)
        return false;
    if (A.strides[1] != int(sizeof(float)) || (A.strides[0] & 3) != 0)
        return false;
    if (U_out.strides[1] != int(sizeof(float)) || (U_out.strides[0] & 3) != 0)
        return false;
    if ((b.strides[0] & 3) != 0 || (result_out.strides[0] & 3) != 0)
        return false;
    if constexpr (WithNewtonDecrement) {
        if (VectorSize <= 0 || VectorSize > 96)
            return false;
    }

    const int lane = threadIdx.x;
    const int ntiles = matrix_size >> 4;
    const int a_s0 = A.strides[0] >> 2;
    const int u_s0 = U_out.strides[0] >> 2;
    const int b_s0 = b.strides[0] >> 2;
    const int r_s0 = result_out.strides[0] >> 2;

    const float* a_ptr = A.data;
    float* u_ptr = U_out.data;
    const float* b_ptr = b.data;
    float* r_ptr = result_out.data;

    uint32* sb_row = nullptr;
    if (sideband.data != nullptr && sideband.strides[1] == int(sizeof(uint32)) && (sideband.strides[0] & 3) == 0
        && world_idx >= 0 && world_idx < sideband.shape[0] && sideband.shape[1] >= 4) {
        sb_row = sideband.data + size_t(world_idx) * size_t(sideband.strides[0] >> 2);
    }

    float* ws = reinterpret_cast<float*>(tile_shared_storage_t::alloc(kWorkspaceBytes));
    float* diag_tile = ws;
    float* work_tile = ws + kTileElems;
    float* u_tile_a = ws + 2 * kTileElems;
    float* u_tile_b = work_tile;
    float* smem_rhs = ws + 3 * kTileElems;

    static constexpr unsigned int kPrevZeroValidBit = 1u << 16;
    static constexpr unsigned int kCanReuseBit = 1u << 17;
    static constexpr unsigned int kRetryFullBit = 1u << 18;
    static constexpr unsigned int kPivotBadBit = 1u << 31;

    unsigned int sb_state = 0u;
    unsigned int h_nz_word = 0u;
    unsigned int dirty0 = 0xffffffffu;
    unsigned int dirty1 = 0xffffffffu;
    unsigned int dirty2 = 0xffffffffu;

    if (sb_row != nullptr && a_ptr != u_ptr) {
        const unsigned int s0 = sb_row[0];
        if (((s0 & (1u << 29)) != 0u) && ((s0 & (1u << 31)) == 0u)
            && (((s0 >> 24) & 7u) == static_cast<unsigned int>(ntiles))) {
            sb_state = (s0 & 0x7fffu) | kPrevZeroValidBit;
        }
        if constexpr (Mode == 0) {
            h_nz_word = sb_row[1];
        }
        if constexpr (Mode == 1) {
            if (((sb_state & kPrevZeroValidBit) != 0u) && ((s0 & (1u << 30)) != 0u)) {
                sb_state |= kCanReuseBit;
                dirty0 = sb_row[1];
                dirty1 = sb_row[2];
                dirty2 = sb_row[3];
            }
            if (sideband.shape[1] >= 5) {
                h_nz_word = sb_row[4];
            }
        }
    }

    auto get_dirty16 = [&](int t) -> unsigned int {
        const unsigned int w = (t < 2) ? dirty0 : ((t < 4) ? dirty1 : dirty2);
        return (w >> ((t & 1) * 16)) & 0xffffu;
    };
    auto or_dirty16 = [&](int t, unsigned int bits) {
        const unsigned int shifted = bits << ((t & 1) * 16);
        if (t < 2)
            dirty0 |= shifted;
        else if (t < 4)
            dirty1 |= shifted;
        else
            dirty2 |= shifted;
    };

    const int bi = (lane >> 3) << 2;
    const int bj = (lane & 7) << 1;
    const int v_row = lane & 15;
    const int v_half = lane >> 4;
    const int v_kbase = v_half * 8;

    unsigned int nz_mask = 0u;

    while (true) {
    // 1. Load b into smem_rhs[0..matrix_size-2] and zero padding [matrix_size-1..95].
    for (int i = lane; i < 96; i += 32)
        smem_rhs[i] = (i < matrix_size - 1) ? b_ptr[i * b_s0] : 0.0f;
    wave32_sync();

    nz_mask = 0u;

    // 2. Blocked Cholesky factorization (A = U^T U) fused with right-looking forward solve (U^T y = b).
    for (int tk = 0; tk < ntiles; ++tk) {
        const int base_k = tk << 4;
        const bool k_is_last = (tk == ntiles - 1);

        if constexpr (Mode == 1) {
            if (((sb_state & kCanReuseBit) != 0u) && (get_dirty16(tk) == 0u)) {
                // Clean panel: reuse cached U_out[tk, tk] and U_out[tk, ti], only advance smem_rhs.
                load_tile_16x16(diag_tile, u_ptr + base_k * u_s0 + base_k, u_s0, lane);
                wave32_sync();

                const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
                const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
                float val = (lane < 16) ? smem_rhs[base_k + lane] : 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (lane == j && diag != 0.0f)
                        val *= inv_diag;
                    const float pivot = readlane_f32(val, j);
                    if (lane > j && lane < 16)
                        val = fmaf(-diag_tile[j * 16 + lane], pivot, val);
                }
                if (lane < 16)
                    smem_rhs[base_k + lane] = (k_is_last && lane == 15) ? 0.0f : val;
                wave32_sync();

                for (int ti = tk + 1; ti < ntiles; ++ti) {
                    const unsigned int bit = 1u << off_idx(tk, ti);
                    if (!(sb_state & bit))
                        continue;
                    nz_mask |= bit;
                    const int base_i = ti << 4;
                    load_tile_16x16(u_tile_a, u_ptr + base_k * u_s0 + base_i, u_s0, lane);
                    wave32_sync();
                    float acc = 0.0f;
                    const float* y_k = smem_rhs + base_k;
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk)
                        acc = fmaf(u_tile_a[(v_kbase + kk) * 16 + v_row], y_k[v_kbase + kk], acc);
                    const float sum_ki = acc + __shfl_xor(acc, 16, 32);
                    if (lane < 16)
                        smem_rhs[base_i + lane] -= sum_ki;
                    wave32_sync();
                }
                continue;
            }
        }

        // 2a. Load diagonal tile A[tk, tk] into diag_tile (un-augmented: last col is [0..0, 1e30]).
        load_tile_16x16(diag_tile, a_ptr + base_k * a_s0 + base_k, a_s0, lane);
        wave32_sync();
        if (k_is_last && lane < 16)
            diag_tile[lane * 16 + 15] = (lane == 15) ? 1.0e30f : 0.0f;
        wave32_sync();

        // 2b. Diagonal SYRK: diag_tile -= sum_{tj < tk, nz(tj, tk)} U[tj, tk]^T * U[tj, tk]
        bool has_syrk = false;
        for (int tj = 0; tj < tk; ++tj)
            has_syrk |= ((nz_mask & (1u << off_idx(tj, tk))) != 0u);
        if (has_syrk) {
            float acc[4][2];
            if (bi <= bj + 1) {
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj)
                        acc[si][sj] = diag_tile[(bi + si) * 16 + (bj + sj)];
                }
            }
            for (int tj = 0; tj < tk; ++tj) {
                if (!(nz_mask & (1u << off_idx(tj, tk))))
                    continue;
                const int base_j = tj << 4;
                load_tile_16x16(u_tile_a, u_ptr + base_j * u_s0 + base_k, u_s0, lane);
                wave32_sync();
                if (bi <= bj + 1) {
#pragma unroll 2
                    for (int m = 0; m < 16; ++m) {
                        const float* row_m = u_tile_a + m * 16;
                        const float4 av = *reinterpret_cast<const float4*>(row_m + bi);
                        const float2 bv = *reinterpret_cast<const float2*>(row_m + bj);
                        acc[0][0] = fmaf(-av.x, bv.x, acc[0][0]);
                        acc[0][1] = fmaf(-av.x, bv.y, acc[0][1]);
                        acc[1][0] = fmaf(-av.y, bv.x, acc[1][0]);
                        acc[1][1] = fmaf(-av.y, bv.y, acc[1][1]);
                        acc[2][0] = fmaf(-av.z, bv.x, acc[2][0]);
                        acc[2][1] = fmaf(-av.z, bv.y, acc[2][1]);
                        acc[3][0] = fmaf(-av.w, bv.x, acc[3][0]);
                        acc[3][1] = fmaf(-av.w, bv.y, acc[3][1]);
                    }
                }
                wave32_sync();
            }
            if (bi <= bj + 1) {
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj) {
                        const int r = bi + si;
                        const int c = bj + sj;
                        if (r <= c)
                            diag_tile[r * 16 + c] = acc[si][sj];
                    }
                }
            }
            wave32_sync();
        }

        // 2c. Diagonal POTRF (wave32 readlane Cholesky) + cached store of U_out[tk, tk].
        {
            float factors[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float val = (lane >= j && lane < 16) ? diag_tile[j * 16 + lane] : 0.0f;
#pragma unroll
                for (int m = 0; m < j; ++m) {
                    const float pf = readlane_f32(factors[m], j);
                    val = fmaf(-factors[m], pf, val);
                }
                const float val_jj = readlane_f32(val, j);
                if (!(val_jj > 0.0f) || ((__builtin_bit_cast(unsigned int, val_jj) & 0x7f800000u) == 0x7f800000u))
                    nz_mask |= kPivotBadBit;
                const float diag = wp::sqrt(val_jj);
                const float inv_diag = 1.0f / diag;
                factors[j] = (lane == j) ? diag : val * inv_diag;
            }
            if constexpr (Mode == 1) {
                if (((sb_state & kCanReuseBit) != 0u) && ((nz_mask & kPivotBadBit) != 0u))
                    break;
            }
            if (lane < 16) {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    diag_tile[j * 16 + lane] = (j <= lane) ? factors[j] : 0.0f;
            }
            wave32_sync();
            store_tile_16x16(u_ptr + base_k * u_s0 + base_k, diag_tile, u_s0, lane);
        }

        // Forward TRSV on smem_rhs[base_k..base_k+15] using diag_tile (already in LDS).
        float inv_diag_k = 1.0f;
        {
            const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
            inv_diag_k = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
            float val = (lane < 16) ? smem_rhs[base_k + lane] : 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (lane == j && diag != 0.0f)
                    val *= inv_diag_k;
                const float pivot = readlane_f32(val, j);
                if (lane > j && lane < 16)
                    val = fmaf(-diag_tile[j * 16 + lane], pivot, val);
            }
            if (lane < 16)
                smem_rhs[base_k + lane] = (k_is_last && lane == 15) ? 0.0f : val;
            wave32_sync();
        }

        // 2d. Off-diagonal panel tiles (tk, ti), ti > tk.
        for (int ti = tk + 1; ti < ntiles; ++ti) {
            const int base_i = ti << 4;
            const bool i_is_last = (ti == ntiles - 1);
            bool nz = false;
            if (!(((h_nz_word & (1u << 15)) != 0u) && ((h_nz_word & (1u << off_idx(tk, ti))) == 0u))) {
                const unsigned int val_nz = load_tile_16x16_nz(work_tile, a_ptr + base_k * a_s0 + base_i, a_s0, i_is_last, lane);
                nz = (__ballot(val_nz != 0u) != 0ULL);
            }

            bool has_gemm = false;
            for (int tj = 0; tj < tk; ++tj) {
                if ((nz_mask & (1u << off_idx(tj, tk))) && (nz_mask & (1u << off_idx(tj, ti)))) {
                    has_gemm = true;
                    break;
                }
            }

            if (has_gemm) {
                wave32_sync();
                float acc[4][2];
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj)
                        acc[si][sj] = nz ? work_tile[(bi + si) * 16 + (bj + sj)] : 0.0f;
                }
                wave32_sync();
                for (int tj = 0; tj < tk; ++tj) {
                    if (!(nz_mask & (1u << off_idx(tj, tk))) || !(nz_mask & (1u << off_idx(tj, ti))))
                        continue;
                    const int base_j = tj << 4;
                    load_tile_16x16(u_tile_a, u_ptr + base_j * u_s0 + base_k, u_s0, lane);
                    load_tile_16x16(u_tile_b, u_ptr + base_j * u_s0 + base_i, u_s0, lane);
                    wave32_sync();
#pragma unroll 2
                    for (int m = 0; m < 16; ++m) {
                        const float* row_k = u_tile_a + m * 16;
                        const float* row_i = u_tile_b + m * 16;
                        const float4 av = *reinterpret_cast<const float4*>(row_k + bi);
                        const float2 bv = *reinterpret_cast<const float2*>(row_i + bj);
                        acc[0][0] = fmaf(-av.x, bv.x, acc[0][0]);
                        acc[0][1] = fmaf(-av.x, bv.y, acc[0][1]);
                        acc[1][0] = fmaf(-av.y, bv.x, acc[1][0]);
                        acc[1][1] = fmaf(-av.y, bv.y, acc[1][1]);
                        acc[2][0] = fmaf(-av.z, bv.x, acc[2][0]);
                        acc[2][1] = fmaf(-av.z, bv.y, acc[2][1]);
                        acc[3][0] = fmaf(-av.w, bv.x, acc[3][0]);
                        acc[3][1] = fmaf(-av.w, bv.y, acc[3][1]);
                    }
                    wave32_sync();
                }
#pragma unroll
                for (int si = 0; si < 4; ++si) {
#pragma unroll
                    for (int sj = 0; sj < 2; ++sj)
                        work_tile[(bi + si) * 16 + (bj + sj)] = acc[si][sj];
                }
                nz = true;
            }

            if (!nz) {
                const unsigned int bit = 1u << off_idx(tk, ti);
                if (u_ptr != a_ptr && !(((sb_state & kPrevZeroValidBit) != 0u) && ((sb_state & bit) == 0u))) {
                    if constexpr (!SkipZeroU)
                        zero_tile_16x16(u_ptr + base_k * u_s0 + base_i, u_s0, lane);
                    if constexpr (Mode == 1) {
                        if ((sb_state & kCanReuseBit) != 0u)
                            or_dirty16(ti, 0xffffu);
                    }
                }
                continue;
            }

            wave32_sync();
            {
                float solved[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float inv_d = readlane_f32(inv_diag_k, i);
                    if (lane < 16) {
                        float val = work_tile[i * 16 + lane];
#pragma unroll
                        for (int j = 0; j < i; ++j)
                            val = fmaf(-diag_tile[j * 16 + i], solved[j], val);
                        solved[i] = val * inv_d;
                        work_tile[i * 16 + lane] = solved[i];
                    }
                }
            }
            const unsigned int tile_bit = 1u << off_idx(tk, ti);
            nz_mask |= tile_bit;
            wave32_sync();

            bool skip_store = false;
            if constexpr (Mode == 1) {
                if ((sb_state & kCanReuseBit) != 0u) {
                    const unsigned int prev_ti_dirty = get_dirty16(ti);
                    if ((sb_state & tile_bit) == 0u) {
                        // Previously zero tile became non-zero: propagate only non-zero columns.
                        bool col_nz = false;
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                            col_nz |= (work_tile[(v_kbase + r) * 16 + v_row] != 0.0f);
                        const unsigned long long mask = __ballot(col_nz);
                        const unsigned int changed_cols = static_cast<unsigned int>((mask | (mask >> 16)) & 0xffffu);
                        or_dirty16(ti, changed_cols);
                    } else if (prev_ti_dirty != 0xffffu) {
                        // Compare against cached U_out[tk, ti] to propagate only exact changed columns.
                        // u_tile_a is dead here (work_tile aliases u_tile_b).
                        load_tile_16x16(u_tile_a, u_ptr + base_k * u_s0 + base_i, u_s0, lane);
                        wave32_sync();
                        bool col_diff = false;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int idx = (v_kbase + r) * 16 + v_row;
                            col_diff |= (work_tile[idx] != u_tile_a[idx]);
                        }
                        const unsigned long long mask = __ballot(col_diff);
                        const unsigned int changed_cols = static_cast<unsigned int>((mask | (mask >> 16)) & 0xffffu);
                        or_dirty16(ti, changed_cols);
                        skip_store = (changed_cols == 0u);
                    }
                }
            }
            if (!skip_store)
                store_tile_16x16(u_ptr + base_k * u_s0 + base_i, work_tile, u_s0, lane);
            // Right-looking forward RHS update using work_tile (already in LDS).
            {
                float acc = 0.0f;
                const float* y_k = smem_rhs + base_k;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk)
                    acc = fmaf(work_tile[(v_kbase + kk) * 16 + v_row], y_k[v_kbase + kk], acc);
                const float sum_ki = acc + __shfl_xor(acc, 16, 32);
                if (lane < 16)
                    smem_rhs[base_i + lane] -= sum_ki;
            }
            wave32_sync();
        }
    }

    if constexpr (Mode == 1) {
        if (((sb_state & kCanReuseBit) != 0u) && ((nz_mask & kPivotBadBit) != 0u)) {
            sb_state = (sb_state & ~kCanReuseBit) | kRetryFullBit;
            dirty0 = 0xffffffffu;
            dirty1 = 0xffffffffu;
            dirty2 = 0xffffffffu;
            continue;
        }
    }
    break;
    }

    // 3. Backward solve: U x = y (skipping zero tiles via nz_mask, 32-lane split-K GEMV + wave32 readlane TRSV).
    for (int ti = ntiles - 1; ti >= 0; --ti) {
        const int base_i = ti << 4;
        float acc = 0.0f;
        for (int tj = ti + 1; tj < ntiles; ++tj) {
            if (!(nz_mask & (1u << off_idx(ti, tj))))
                continue;
            const int base_j = tj << 4;
            load_tile_16x16(u_tile_a, u_ptr + base_i * u_s0 + base_j, u_s0, lane);
            wave32_sync();
            const float* u_row = u_tile_a + v_row * 16;
            const float* x_j = smem_rhs + base_j;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_row[v_kbase + kk], x_j[v_kbase + kk], acc);
            wave32_sync();
        }
        const float sum_ij = acc + __shfl_xor(acc, 16, 32);

        // diag_tile already holds U_out[ntiles - 1, ntiles - 1] on the first iteration.
        if (ti < ntiles - 1) {
            load_tile_16x16(diag_tile, u_ptr + base_i * u_s0 + base_i, u_s0, lane);
            wave32_sync();
        }
        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
        float val = (lane < 16) ? (smem_rhs[base_i + lane] - sum_ij) : 0.0f;
#pragma unroll
        for (int j = 15; j >= 0; --j) {
            if (lane == j && diag != 0.0f)
                val *= inv_diag;
            const float pivot = readlane_f32(val, j);
            if (lane < j)
                val = fmaf(-diag_tile[lane * 16 + j], pivot, val);
        }
        if (lane < 16)
            smem_rhs[base_i + lane] = val;
        wave32_sync();
    }

    // 4. Write result_out + Newton decrement sums + sideband update.
    vec_t<2, float> sums(0.0f, 0.0f);
    if constexpr (WithNewtonDecrement) {
        float ss = 0.0f;
        float gs = 0.0f;
        for (int i = lane; i < VectorSize; i += 32) {
            const float sol = smem_rhs[i];
            const float g = b_ptr[i * b_s0];
            ss = fmaf(sol, sol, ss);
            gs = fmaf(g, sol, gs);
            r_ptr[i * r_s0] = -sol;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss += __shfl_xor(ss, offset, 32);
            gs += __shfl_xor(gs, offset, 32);
        }
        sums[0] = ss;
        sums[1] = gs;
    } else {
        for (int i = lane; i < 96; i += 32)
            r_ptr[i * r_s0] = smem_rhs[i];
    }
    *ret_sums = sums;

    if (lane == 0 && sb_row != nullptr) {
        if (((sb_state & kRetryFullBit) != 0u) || ((nz_mask & kPivotBadBit) != 0u)) {
            sb_row[0] = (1u << 31);
        } else {
            sb_row[0] = (nz_mask & 0x7fffu) | (static_cast<unsigned int>(ntiles) << 24) | (1u << 29) | (1u << 30);
        }
        sb_row[1] = 0u;
        sb_row[2] = 0u;
        sb_row[3] = 0u;
    }

    wave32_sync();
    tile_shared_storage_t::alloc(-kWorkspaceBytes);
    return true;
}

// High-occupancy (18 waves/CU, 3,456 B dynamic LDS) 6x6 (16x16) blocked Cholesky
// forward + backward solve (A = U^T U) for wave32 gfx1201 (block_dim == 32).
// Records 15-bit SGPR sparsity mask during forward solve to skip zero-tile loads/GEMVs in backward solve.
template <bool WithNewtonDecrement, int VectorSize>
inline __device__ bool hip_blocked_cholesky_solve_96(
    const array_t<float>& U,
    const array_t<float>& b,
    int matrix_size,
    array_t<float>& result_out,
    vec_t<2, float>* ret_sums,
    unsigned int known_nz_mask = 0x7fffu
)
{
    using namespace hip_blocked_cholesky_detail;
    if (__builtin_amdgcn_wavefrontsize() != 32 || blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1)
        return false;
    if (matrix_size <= 0 || matrix_size > 96 || (matrix_size & 15) != 0)
        return false;
    if (U.strides[1] != int(sizeof(float)) || (U.strides[0] & 3) != 0)
        return false;
    if ((b.strides[0] & 3) != 0 || (result_out.strides[0] & 3) != 0)
        return false;
    if constexpr (WithNewtonDecrement) {
        if (VectorSize <= 0 || VectorSize > 96)
            return false;
    }

    const int lane = threadIdx.x;
    const int ntiles = matrix_size >> 4;
    const int u_s0 = U.strides[0] >> 2;
    const int b_s0 = b.strides[0] >> 2;
    const int r_s0 = result_out.strides[0] >> 2;

    const float* u_ptr = U.data;
    const float* b_ptr = b.data;
    float* r_ptr = result_out.data;

    float* ws = reinterpret_cast<float*>(tile_shared_storage_t::alloc(kWorkspaceBytes));
    float* diag_tile = ws;
    float* u_tile_a = ws + kTileElems;
    float* smem_rhs = ws + 3 * kTileElems;

    // 1. Load all 96 elements of b into smem_rhs (matches tile_load(b, (96, 1))).
    for (int i = lane; i < 96; i += 32)
        smem_rhs[i] = b_ptr[i * b_s0];
    wave32_sync();

    const int v_row = lane & 15;
    const int v_half = lane >> 4;
    const int v_kbase = v_half * 8;
    unsigned int nz_mask = 0u;

    // 2. Forward substitution: U^T y = b (build nz_mask as tiles are loaded).
    for (int ti = 0; ti < ntiles; ++ti) {
        const int base_i = ti << 4;
        float acc = 0.0f;
        for (int tj = 0; tj < ti; ++tj) {
            const unsigned int bit = 1u << off_idx(tj, ti);
            if (!(known_nz_mask & bit))
                continue;
            const int base_j = tj << 4;
            const unsigned int val_nz = load_tile_16x16_nz(u_tile_a, u_ptr + base_j * u_s0 + base_i, u_s0, false, lane);
            if (__ballot(val_nz != 0u) == 0ULL)
                continue;
            nz_mask |= bit;
            wave32_sync();
            const float* y_j = smem_rhs + base_j;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_tile_a[(v_kbase + kk) * 16 + v_row], y_j[v_kbase + kk], acc);
            wave32_sync();
        }
        const float sum_ji = acc + __shfl_xor(acc, 16, 32);

        load_tile_16x16(diag_tile, u_ptr + base_i * u_s0 + base_i, u_s0, lane);
        wave32_sync();

        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        float val = (lane < 16) ? (smem_rhs[base_i + lane] - sum_ji) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (lane == j && diag != 0.0f)
                val /= diag;
            const float pivot = readlane_f32(val, j);
            if (lane > j && lane < 16)
                val = fmaf(-diag_tile[j * 16 + lane], pivot, val);
        }
        if (lane < 16)
            smem_rhs[base_i + lane] = val;
        wave32_sync();
    }

    // 3. Backward substitution: U x = y (skip zero tiles using nz_mask).
    for (int ti = ntiles - 1; ti >= 0; --ti) {
        const int base_i = ti << 4;
        float acc = 0.0f;
        for (int tj = ti + 1; tj < ntiles; ++tj) {
            if (!(nz_mask & (1u << off_idx(ti, tj))))
                continue;
            const int base_j = tj << 4;
            load_tile_16x16(u_tile_a, u_ptr + base_i * u_s0 + base_j, u_s0, lane);
            wave32_sync();
            const float* u_row = u_tile_a + v_row * 16;
            const float* x_j = smem_rhs + base_j;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                acc = fmaf(u_row[v_kbase + kk], x_j[v_kbase + kk], acc);
            wave32_sync();
        }
        const float sum_ij = acc + __shfl_xor(acc, 16, 32);

        // diag_tile already holds U[ntiles - 1, ntiles - 1] on the first iteration.
        if (ti < ntiles - 1) {
            load_tile_16x16(diag_tile, u_ptr + base_i * u_s0 + base_i, u_s0, lane);
            wave32_sync();
        }

        const float diag = (lane < 16) ? diag_tile[lane * 16 + lane] : 0.0f;
        const float inv_diag = (lane < 16 && diag != 0.0f) ? (1.0f / diag) : 1.0f;
        float val = (lane < 16) ? (smem_rhs[base_i + lane] - sum_ij) : 0.0f;
#pragma unroll
        for (int j = 15; j >= 0; --j) {
            if (lane == j && diag != 0.0f)
                val *= inv_diag;
            const float pivot = readlane_f32(val, j);
            if (lane < j)
                val = fmaf(-diag_tile[lane * 16 + j], pivot, val);
        }
        if (lane < 16)
            smem_rhs[base_i + lane] = val;
        wave32_sync();
    }

    // 4. Write result_out + Newton decrement sums.
    vec_t<2, float> sums(0.0f, 0.0f);
    if constexpr (WithNewtonDecrement) {
        float ss = 0.0f;
        float gs = 0.0f;
        for (int i = lane; i < VectorSize; i += 32) {
            const float sol = smem_rhs[i];
            const float g = b_ptr[i * b_s0];
            ss = fmaf(sol, sol, ss);
            gs = fmaf(g, sol, gs);
            r_ptr[i * r_s0] = -sol;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss += __shfl_xor(ss, offset, 32);
            gs += __shfl_xor(gs, offset, 32);
        }
        sums[0] = ss;
        sums[1] = gs;
    } else {
        for (int i = lane; i < 96; i += 32)
            r_ptr[i * r_s0] = smem_rhs[i];
    }
    *ret_sums = sums;

    wave32_sync();
    tile_shared_storage_t::alloc(-kWorkspaceBytes);
    return true;
}
#endif

template <bool Upper, bool ZeroOpposite, typename Fwd, typename TileA, typename AdjFwd, typename AdjTileA>
CUDA_CALLABLE void adj_tile_cholesky_inplace(Fwd fun_forward, TileA& A, AdjFwd adj_fun_forward, AdjTileA& adj_A)
{
    // MISSINGADJOINT: apply Murray 2016 derivative in place; on entry A holds L
    // (lower) or U (upper), adj_A holds adj_L/adj_U; on exit adj_A holds adj of the original symmetric input
}


}  // namespace wp

#ifdef __clang__
#pragma clang diagnostic pop
#endif
