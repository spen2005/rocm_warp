// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// tile_solve: cooperative scalar triangular solves (forward / back
// substitution) and the tile_lower_solve / tile_upper_solve entry templates
// (and inplace variants).
//
// Performance: cooperative scalar vs cuSolverDx (L40, sm_89, fp64,
// block_dim=32, m_rhs=8, batch=64)
//
//   tile_lower_solve  (matrix RHS)
//     n   mathdx (us)   scalar (us)   scalar/mathdx
//     4         16.2          16.6         1.02x
//     8         16.2          18.2         1.12x
//    16         16.9          22.9         1.35x
//    32         19.3          36.8         1.90x
//    64         26.8          83.3         3.11x
//
//   tile_cholesky_solve  (full LL^T solve = forward + back substitution)
//     n   mathdx (us)   scalar (us)   scalar/mathdx
//     4         16.1          17.2         1.07x
//     8         16.7          21.1         1.27x
//    16         18.4          30.3         1.65x
//    32         22.4          58.0         2.60x
//    64         34.7         153.3         4.42x
//
// cuSolverDx wins at every size we measured. The gap is within noise at n<=8,
// modest at n=16 (~1.4x for trsm, ~1.7x for cholesky_solve), and grows
// quickly past that. Triangular solves are inherently serial in the row
// dimension; cooperative parallelism only helps the inner dot product (vector
// RHS) or the outer column dimension (matrix RHS), neither of which catches
// the cuSolverDx LTO at the sizes measured here.
//
// The cooperative scalar path is therefore primarily a correctness fallback
// for builds without libmathdx and for users who want to skip the slow LTO
// compilation cost during development. Users can route a kernel through the
// scalar path on a libmathdx-enabled build by setting the module option
// `enable_mathdx_solver=False` (or globally via
// `wp.config.enable_mathdx_solver = False`).

#pragma once

#include "tile.h"

#ifdef __clang__
// disable warnings related to C++17 extensions on CPU JIT builds
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++17-extensions"
#endif  // __clang__

namespace wp {

namespace partitioned_gemm {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
// Wave32 row-parallel triangular solve for n == 16 vector RHS (both 1D (16,)
// and 2D (16, 1) tiles). Lanes 0..15 each own one row of the triangular system
// and broadcast solved pivots via readlane with zero intra-loop barriers.
template <bool Backward, bool Rank1, typename TileA, typename TileX, typename TileY, typename Index>
inline __device__ bool try_wave32_vector_substitution(TileA& A, TileX& X, TileY& Y, Index index)
{
    using T = typename TileA::Type;
    constexpr int n = TileA::Layout::Shape::dim(1);
    constexpr int64 sx0 = TileX::Layout::Stride::dim(0);
    constexpr int64 sy0 = TileY::Layout::Stride::dim(0);
    constexpr int64 sa0 = TileA::Layout::Stride::dim(0);
    constexpr int64 sa1 = TileA::Layout::Stride::dim(1);
    if constexpr (
        is_same<T, float>::value && is_same<typename TileX::Type, T>::value && is_same<typename TileY::Type, T>::value
        && n == 16 && WP_TILE_BLOCK_DIM == 32 && sx0 > 0 && sy0 > 0 && sa0 > 0 && sa1 > 0
    ) {
        const auto x_base = reinterpret_cast<size_t>(X.data.ptr);
        const auto y_base = reinterpret_cast<size_t>(Y.data.ptr);
        const auto a_base = reinterpret_cast<size_t>(A.data.ptr);
        const auto x_end = x_base + static_cast<size_t>((n - 1) * sx0 + 1) * sizeof(T);
        const auto y_end = y_base + static_cast<size_t>((n - 1) * sy0 + 1) * sizeof(T);
        const auto a_end = a_base + static_cast<size_t>((n - 1) * (sa0 + sa1) + 1) * sizeof(T);
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1
            && ((x_base == y_base && sx0 == sy0) || x_end <= y_base || y_end <= x_base)
            && (x_end <= a_base || a_end <= x_base)) {
            const int lane = threadIdx.x;
            auto broadcast = [](T value, int source) {
                return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
            };
            auto vec_coord = [](int i) {
                if constexpr (Rank1)
                    return tile_coord(i);
                else
                    return tile_coord(i, 0);
            };
            const T diagonal = lane < n ? A.data(index(lane, lane)) : T {};
            T value = lane < n ? Y.data(vec_coord(lane)) : T {};
            if constexpr (Backward) {
#pragma unroll
                for (int j = n - 1; j >= 0; --j) {
                    if (lane == j && diagonal != T {})
                        value /= diagonal;
                    const T pivot = broadcast(value, j);
                    if (lane < j)
                        value -= A.data(index(lane, j)) * pivot;
                }
            } else {
#pragma unroll
                for (int j = 0; j < n; ++j) {
                    if (lane == j && diagonal != T {})
                        value /= diagonal;
                    const T pivot = broadcast(value, j);
                    if (lane > j && lane < n)
                        value -= A.data(index(lane, j)) * pivot;
                }
            }
            if (lane < n)
                X.data(vec_coord(lane)) = value;
            WP_TILE_SYNC();
            return true;
        }
    }
#if defined(__gfx1201__)
    else if constexpr (
        is_same<T, float>::value && is_same<typename TileX::Type, T>::value && is_same<typename TileY::Type, T>::value
        && WP_TILE_BLOCK_DIM == 32 && n >= 2 && n <= 32 && n != 16 && n != 27
        && sx0 > 0 && sy0 > 0 && sa0 > 0 && sa1 > 0
    ) {
        const auto x_base = reinterpret_cast<size_t>(X.data.ptr);
        const auto y_base = reinterpret_cast<size_t>(Y.data.ptr);
        const auto a_base = reinterpret_cast<size_t>(A.data.ptr);
        const auto x_end = x_base + static_cast<size_t>((n - 1) * sx0 + 1) * sizeof(T);
        const auto y_end = y_base + static_cast<size_t>((n - 1) * sy0 + 1) * sizeof(T);
        const auto a_end = a_base + static_cast<size_t>((n - 1) * (sa0 + sa1) + 1) * sizeof(T);
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1
            && ((x_base == y_base && sx0 == sy0) || x_end <= y_base || y_end <= x_base)
            && (x_end <= a_base || a_end <= x_base)) {
            const int lane = threadIdx.x;
            auto broadcast = [](T value, int source) {
                return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
            };
            auto vec_coord = [](int i) {
                if constexpr (Rank1)
                    return tile_coord(i);
                else
                    return tile_coord(i, 0);
            };
            const T diag = lane < n ? A.data(index(lane, lane)) : T {};
            const T inv_diag = (diag != T {}) ? (T(1) / diag) : T(1);
            T value = lane < n ? Y.data(vec_coord(lane)) : T {};
            if constexpr (Backward) {
#pragma unroll
                for (int j = n - 1; j >= 0; --j) {
                    if (lane == j)
                        value *= inv_diag;
                    const T pivot = broadcast(value, j);
                    if (lane < j)
                        value -= A.data(index(lane, j)) * pivot;
                }
            } else {
#pragma unroll
                for (int j = 0; j < n; ++j) {
                    if (lane == j)
                        value *= inv_diag;
                    const T pivot = broadcast(value, j);
                    if (lane > j && lane < n)
                        value -= A.data(index(lane, j)) * pivot;
                }
            }
            if (lane < n)
                X.data(vec_coord(lane)) = value;
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            return true;
        }
    } else if constexpr (
        is_same<T, float>::value && is_same<typename TileX::Type, T>::value && is_same<typename TileY::Type, T>::value
        && WP_TILE_BLOCK_DIM > 32 && n >= 2 && n <= 32
        && sx0 > 0 && sy0 > 0 && sa0 > 0 && sa1 > 0
    ) {
        const auto x_base = reinterpret_cast<size_t>(X.data.ptr);
        const auto y_base = reinterpret_cast<size_t>(Y.data.ptr);
        const auto a_base = reinterpret_cast<size_t>(A.data.ptr);
        const auto x_end = x_base + static_cast<size_t>((n - 1) * sx0 + 1) * sizeof(T);
        const auto y_end = y_base + static_cast<size_t>((n - 1) * sy0 + 1) * sizeof(T);
        const auto a_end = a_base + static_cast<size_t>((n - 1) * (sa0 + sa1) + 1) * sizeof(T);
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x >= 32 && blockDim.y == 1 && blockDim.z == 1
            && ((x_base == y_base && sx0 == sy0) || x_end <= y_base || y_end <= x_base)
            && (x_end <= a_base || a_end <= x_base)) {
            WP_TILE_SYNC();
            if (WP_TILE_THREAD_IDX < 32) {
                const int lane = WP_TILE_THREAD_IDX;
                auto broadcast = [](T value, int source) {
                    return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
                };
                auto vec_coord = [](int i) {
                    if constexpr (Rank1)
                        return tile_coord(i);
                    else
                        return tile_coord(i, 0);
                };
                const T diag = lane < n ? A.data(index(lane, lane)) : T {};
                const T inv_diag = (diag != T {}) ? (T(1) / diag) : T(1);
                T value = lane < n ? Y.data(vec_coord(lane)) : T {};
                if constexpr (Backward) {
#pragma unroll
                    for (int j = n - 1; j >= 0; --j) {
                        if (lane == j)
                            value *= inv_diag;
                        const T pivot = broadcast(value, j);
                        if (lane < j)
                            value -= A.data(index(lane, j)) * pivot;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < n; ++j) {
                        if (lane == j)
                            value *= inv_diag;
                        const T pivot = broadcast(value, j);
                        if (lane > j && lane < n)
                            value -= A.data(index(lane, j)) * pivot;
                    }
                }
                if (lane < n)
                    X.data(vec_coord(lane)) = value;
            }
            WP_TILE_SYNC();
            return true;
        }
    } else if constexpr (
        is_same<T, float>::value && is_same<typename TileX::Type, T>::value && is_same<typename TileY::Type, T>::value
        && WP_TILE_BLOCK_DIM == 32 && n >= 33 && n <= 64
        && sx0 > 0 && sy0 > 0 && sa0 > 0 && sa1 > 0
    ) {
        const auto x_base = reinterpret_cast<size_t>(X.data.ptr);
        const auto y_base = reinterpret_cast<size_t>(Y.data.ptr);
        const auto a_base = reinterpret_cast<size_t>(A.data.ptr);
        const auto x_end = x_base + static_cast<size_t>((n - 1) * sx0 + 1) * sizeof(T);
        const auto y_end = y_base + static_cast<size_t>((n - 1) * sy0 + 1) * sizeof(T);
        const auto a_end = a_base + static_cast<size_t>((n - 1) * (sa0 + sa1) + 1) * sizeof(T);
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1
            && ((x_base == y_base && sx0 == sy0) || x_end <= y_base || y_end <= x_base)
            && (x_end <= a_base || a_end <= x_base)) {
            constexpr int r = n - 32;
            const int lane = threadIdx.x;
            auto broadcast = [](T value, int source) {
                return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
            };
            auto vec_coord = [](int i) {
                if constexpr (Rank1)
                    return tile_coord(i);
                else
                    return tile_coord(i, 0);
            };
            const T diag0 = A.data(index(lane, lane));
            const T inv_diag0 = (diag0 != T {}) ? (T(1) / diag0) : T(1);
            T val0 = Y.data(vec_coord(lane));

            const T diag1 = (lane < r) ? A.data(index(lane + 32, lane + 32)) : T {};
            const T inv_diag1 = (diag1 != T {}) ? (T(1) / diag1) : T(1);
            T val1 = (lane < r) ? Y.data(vec_coord(lane + 32)) : T {};

            if constexpr (Backward) {
#pragma unroll
                for (int j = r - 1; j >= 0; --j) {
                    if (lane == j)
                        val1 *= inv_diag1;
                    const T pivot = broadcast(val1, j);
                    if (lane < j)
                        val1 -= A.data(index(lane + 32, j + 32)) * pivot;
                    val0 -= A.data(index(lane, j + 32)) * pivot;
                }
#pragma unroll
                for (int j = 31; j >= 0; --j) {
                    if (lane == j)
                        val0 *= inv_diag0;
                    const T pivot = broadcast(val0, j);
                    if (lane < j)
                        val0 -= A.data(index(lane, j)) * pivot;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    if (lane == j)
                        val0 *= inv_diag0;
                    const T pivot = broadcast(val0, j);
                    if (lane > j)
                        val0 -= A.data(index(lane, j)) * pivot;
                    if (lane < r)
                        val1 -= A.data(index(lane + 32, j)) * pivot;
                }
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    if (lane == j)
                        val1 *= inv_diag1;
                    const T pivot = broadcast(val1, j);
                    if (lane > j && lane < r)
                        val1 -= A.data(index(lane + 32, j + 32)) * pivot;
                }
            }
            X.data(vec_coord(lane)) = val0;
            if (lane < r)
                X.data(vec_coord(lane + 32)) = val1;
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            return true;
        }
    }
#endif
    return false;
}

// Small matrix-RHS triangular solves reuse every earlier solution up to 15 times.
// Keep those values in registers while preserving the ascending inner dot product
// and publishing each solved element at the same point as the scalar implementation.
template <bool Backward, typename TileA, typename TileX, typename TileY, typename Index>
inline __device__ bool try_register_substitution(TileA& A, TileX& X, TileY& Y, Index index)
{
    using T = typename TileA::Type;
    constexpr int n = TileA::Layout::Shape::dim(1);
    constexpr int m = TileX::Layout::Shape::dim(1);
    constexpr int64 sx = TileX::Layout::Stride::dim(0);
    constexpr int64 sy = TileX::Layout::Stride::dim(1);
    if constexpr (m == 1) {
        if (try_wave32_vector_substitution<Backward, false>(A, X, Y, index))
            return true;
    }
    if (__builtin_amdgcn_wavefrontsize() != 32)
        return false;
    // A broadcast or overlapping destination can replace an earlier solved entry.
    constexpr bool unique = m == 1 ? sx != 0
                                   : (sy > 0 && sx > (m - 1) * sy) || (sx > 0 && sy > (n - 1) * sx);
    if constexpr (
        is_same<T, float>::value && is_same<typename TileX::Type, T>::value
        && ((n == 16 && (m == 1 || m == 16) && WP_TILE_BLOCK_DIM == 32)
            || (n >= 2 && n <= 32 && m >= 2 && m <= 64 && WP_TILE_BLOCK_DIM >= 32))
        && unique
    ) {
        if constexpr (WP_TILE_BLOCK_DIM > 32)
            WP_TILE_SYNC();
        for (int col = WP_TILE_THREAD_IDX; col < m; col += WP_TILE_BLOCK_DIM) {
            T solved[n];
#pragma unroll
            for (int step = 0; step < n; ++step) {
                const int i = Backward ? n - 1 - step : step;
                T value = Y.data(tile_coord(i, col));
#pragma unroll
                for (int j = Backward ? i + 1 : 0; j < (Backward ? n : i); ++j)
                    value -= A.data(index(i, j)) * solved[j];
                const T diag = A.data(index(i, i));
                solved[i] = diag != T {} ? value / diag : value;
                X.data(tile_coord(i, col)) = solved[i];
            }
        }
        WP_TILE_SYNC();
        return true;
    }
    return false;
}
#endif


// Writes into X (the result vector or matrix).
//
// Two paths gated on the rank of TileY:
//   - Vector RHS (Shape::N == 1): the outer i loop is sequential (each x[i]
//     depends on x[0..i-1]); the only plausible parallelization opportunity
//     is the inner dot product. We intentionally keep that sequential too --
//     gating the whole path on a thread-0 + WP_TILE_SYNC -- to avoid the
//     per-row reduction overhead (n syncs) that does not obviously pay back
//     at typical tile sizes (n <= 64, block_dim = 32). Defer a benchmark-
//     gated reduction follow-up if profiling shows vector-RHS solves are a
//     bottleneck on GPU-without-mathdx.
//   - Matrix RHS (Shape::N == 2): the outer k loop iterates over m
//     independent columns; distribute that loop across threads. Each thread
//     runs the existing inner i loop sequentially.
//
// On CPU, WP_TILE_BLOCK_DIM == 1 collapses the matrix-RHS thread-strided loop
// to plain sequential, the vector-RHS thread-0 gate executes on the only
// thread, and WP_TILE_SYNC() is a no-op -- behaviour matches the prior
// single-threaded scalar fallback.
template <bool Upper, typename TileA, typename TileX, typename TileY>
inline CUDA_CALLABLE void scalar_cholesky_forward_substitution(TileA& A, TileX& X, TileY& Y)
{
    using T = typename TileA::Type;

    auto idx = [](int row, int col) { return Upper ? tile_coord(col, row) : tile_coord(row, col); };

    if constexpr (TileY::Layout::Shape::N == 1) {
        constexpr int n = TileA::Layout::Shape::dim(1);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if (try_wave32_vector_substitution<false, true>(A, X, Y, idx))
            return;
#endif

        WP_TILE_SYNC();
        if (WP_TILE_THREAD_IDX == 0) {
            for (int i = 0; i < n; ++i) {
                T s = Y.data(tile_coord(i));

                for (int j = 0; j < i; ++j)
                    s -= A.data(idx(i, j)) * X.data(tile_coord(j));

                T diag = A.data(idx(i, i));
                X.data(tile_coord(i)) = (diag != T(0.0f)) ? s / diag : s;
            }
        }
        WP_TILE_SYNC();
    } else if constexpr (TileY::Layout::Shape::N == 2) {
        constexpr int n = TileA::Layout::Shape::dim(1);
        constexpr int m = TileY::Layout::Shape::dim(1);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if (try_register_substitution<false>(A, X, Y, idx))
            return;
#endif

        WP_TILE_SYNC();
        for (int k = WP_TILE_THREAD_IDX; k < m; k += WP_TILE_BLOCK_DIM) {
            for (int i = 0; i < n; ++i) {
                T s = Y.data(tile_coord(i, k));

                for (int j = 0; j < i; ++j)
                    s -= A.data(idx(i, j)) * X.data(tile_coord(j, k));

                T diag = A.data(idx(i, i));
                X.data(tile_coord(i, k)) = (diag != T(0.0f)) ? s / diag : s;
            }
        }
        WP_TILE_SYNC();
    }
}

// Reads and writes X.
//
// Same cooperative split as scalar_cholesky_forward_substitution: vector RHS
// is fully gated on thread 0 (the outer i loop is sequential and the inner
// dot product alone doesn't pay for the reduction overhead at typical n);
// matrix RHS distributes the outer k loop across threads.
template <bool Upper, typename TileA, typename TileX>
inline CUDA_CALLABLE void scalar_cholesky_back_substitution(TileA& A, TileX& X)
{
    using T = typename TileA::Type;

    auto idx = [](int row, int col) { return Upper ? tile_coord(row, col) : tile_coord(col, row); };

    if constexpr (TileX::Layout::Shape::N == 1) {
        constexpr int n = TileA::Layout::Shape::dim(1);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if (try_wave32_vector_substitution<true, true>(A, X, X, idx))
            return;
#endif

        WP_TILE_SYNC();
        if (WP_TILE_THREAD_IDX == 0) {
            for (int i = n - 1; i >= 0; --i) {
                T s = X.data(tile_coord(i));

                for (int j = i + 1; j < n; ++j)
                    s -= A.data(idx(i, j)) * X.data(tile_coord(j));

                T diag = A.data(idx(i, i));
                X.data(tile_coord(i)) = (diag != T(0.0f)) ? s / diag : s;
            }
        }
        WP_TILE_SYNC();
    } else if constexpr (TileX::Layout::Shape::N == 2) {
        constexpr int n = TileA::Layout::Shape::dim(1);
        constexpr int m = TileX::Layout::Shape::dim(1);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if (try_register_substitution<true>(A, X, X, idx))
            return;
#endif

        WP_TILE_SYNC();
        for (int k = WP_TILE_THREAD_IDX; k < m; k += WP_TILE_BLOCK_DIM) {
            for (int i = n - 1; i >= 0; --i) {
                T s = X.data(tile_coord(i, k));

                for (int j = i + 1; j < n; ++j)
                    s -= A.data(idx(i, j)) * X.data(tile_coord(j, k));

                T diag = A.data(idx(i, i));
                X.data(tile_coord(i, k)) = (diag != T(0.0f)) ? s / diag : s;
            }
        }
        WP_TILE_SYNC();
    }
}

template <bool Upper, typename TileA, typename TileX, typename TileY>
inline CUDA_CALLABLE void scalar_cholesky_solve(TileA& A, TileX& X, TileY& Y)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1036__))
    using T = typename TileA::Type;
    constexpr int n = TileA::Layout::Shape::dim(1);
    if constexpr (is_same<T, float>::value && is_same<typename TileX::Type, T>::value
                  && is_same<typename TileY::Type, T>::value && TileX::Layout::Shape::N == 1
                  && TileY::Layout::Shape::N == 1 && n == 27 && WP_TILE_BLOCK_DIM == 32
                  && TileX::Layout::Stride::dim(0) == 1 && TileY::Layout::Stride::dim(0) == 1
                  && TileA::Layout::Stride::dim(0) == n && TileA::Layout::Stride::dim(1) == 1) {
        // A partially overlapping view can expose the scalar solver's intermediate writes.
        const auto x = reinterpret_cast<size_t>(X.data.ptr);
        const auto y = reinterpret_cast<size_t>(Y.data.ptr);
        const auto a = reinterpret_cast<size_t>(A.data.ptr);
        if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1
            && (x == y || x + n * sizeof(T) <= y || y + n * sizeof(T) <= x)
            && (a + n * n * sizeof(T) <= x || x + n * sizeof(T) <= a)) {
            const int lane = threadIdx.x;
            auto broadcast = [](T value, int source) {
                return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
            };
            // Lane r owns forward row r and backward column r of the transposed system.
            auto factor = [](int i, int j) { return Upper ? tile_coord(j, i) : tile_coord(i, j); };
            const T diagonal = lane < n ? A.data(tile_coord(lane, lane)) : T {};
            T value = lane < n ? Y.data(tile_coord(lane)) : T {};
#pragma unroll
            for (int i = 0; i < n; ++i) {
                if (lane == i && diagonal != T {})
                    value /= diagonal;
                const T pivot = broadcast(value, i);
                if (lane > i && lane < n)
                    value -= A.data(factor(lane, i)) * pivot;
            }
            // Each lane supplies one column of the current equation. Ascending
            // j preserves the scalar solver's sequence of fused operations.
#pragma unroll
            for (int i = n - 1; i >= 0; --i) {
                const T coefficient = lane > i && lane < n ? A.data(factor(lane, i)) : T {};
                T accumulator = broadcast(value, i);
#pragma unroll
                for (int j = i + 1; j < n; ++j)
                    accumulator -= broadcast(coefficient, j) * broadcast(value, j);
                if (lane == i)
                    value = diagonal != T {} ? accumulator / diagonal : accumulator;
            }
            if (lane < n)
                X.data(tile_coord(lane)) = value;
            WP_TILE_SYNC();
            return;
        }
    }
#if defined(__gfx1201__)
    constexpr bool rank1 = (TileX::Layout::Shape::N == 1 && TileY::Layout::Shape::N == 1);
    constexpr bool rank2 = (TileX::Layout::Shape::N == 2 && TileY::Layout::Shape::N == 2);
    if constexpr (
        is_same<T, float>::value && is_same<typename TileX::Type, T>::value && is_same<typename TileY::Type, T>::value
        && WP_TILE_BLOCK_DIM == 32 && (rank1 || rank2)
        && ((n >= 2 && n <= 32 && n != 16 && n != 27) || (n >= 33 && n <= 64))
    ) {
        constexpr int m = []() constexpr {
            if constexpr (rank1)
                return 1;
            else
                return TileY::Layout::Shape::dim(1);
        }();
        constexpr int64 sx0 = TileX::Layout::Stride::dim(0);
        constexpr int64 sy0 = TileY::Layout::Stride::dim(0);
        constexpr int64 sx1 = []() constexpr {
            if constexpr (rank1)
                return int64(1);
            else
                return TileX::Layout::Stride::dim(1);
        }();
        constexpr int64 sy1 = []() constexpr {
            if constexpr (rank1)
                return int64(1);
            else
                return TileY::Layout::Stride::dim(1);
        }();
        constexpr int64 sa0 = TileA::Layout::Stride::dim(0);
        constexpr int64 sa1 = TileA::Layout::Stride::dim(1);
        constexpr bool x_unique = (m == 1) ? (sx0 > 0)
                                           : ((sx1 > 0 && sx0 > (m - 1) * sx1) || (sx0 > 0 && sx1 > (n - 1) * sx0));
        if constexpr (
            sx0 > 0 && sy0 > 0 && sa0 > 0 && sa1 > 0 && (m == 1 || (sx1 > 0 && sy1 > 0)) && x_unique
        ) {
            const auto x_base = reinterpret_cast<size_t>(X.data.ptr);
            const auto y_base = reinterpret_cast<size_t>(Y.data.ptr);
            const auto a_base = reinterpret_cast<size_t>(A.data.ptr);
            const auto x_end = x_base + static_cast<size_t>((n - 1) * sx0 + (m - 1) * sx1 + 1) * sizeof(T);
            const auto y_end = y_base + static_cast<size_t>((n - 1) * sy0 + (m - 1) * sy1 + 1) * sizeof(T);
            const auto a_end = a_base + static_cast<size_t>((n - 1) * (sa0 + sa1) + 1) * sizeof(T);
            if (__builtin_amdgcn_wavefrontsize() == 32 && blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1
                && ((x_base == y_base && sx0 == sy0 && (m == 1 || sx1 == sy1)) || x_end <= y_base || y_end <= x_base)
                && (x_end <= a_base || a_end <= x_base)) {
                const int lane = threadIdx.x;
                auto broadcast = [](T value, int source) {
                    return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), source));
                };
                auto fwd_idx = [](int row, int col) { return Upper ? tile_coord(col, row) : tile_coord(row, col); };
                auto bwd_idx = [](int row, int col) { return Upper ? tile_coord(row, col) : tile_coord(col, row); };
                auto rhs_coord = [](int row, int col) {
                    if constexpr (rank1)
                        return tile_coord(row);
                    else
                        return tile_coord(row, col);
                };

                if constexpr (n <= 32) {
                    const T diag = lane < n ? A.data(tile_coord(lane, lane)) : T {};
                    const T inv_diag = (diag != T {}) ? (T(1) / diag) : T(1);
                    for (int col = 0; col < m; ++col) {
                        T val = lane < n ? Y.data(rhs_coord(lane, col)) : T {};
#pragma unroll
                        for (int j = 0; j < n; ++j) {
                            if (lane == j)
                                val *= inv_diag;
                            const T pivot = broadcast(val, j);
                            if (lane > j && lane < n)
                                val -= A.data(fwd_idx(lane, j)) * pivot;
                        }
#pragma unroll
                        for (int j = n - 1; j >= 0; --j) {
                            if (lane == j)
                                val *= inv_diag;
                            const T pivot = broadcast(val, j);
                            if (lane < j)
                                val -= A.data(bwd_idx(lane, j)) * pivot;
                        }
                        if (lane < n)
                            X.data(rhs_coord(lane, col)) = val;
                    }
                } else {
                    constexpr int r = n - 32;
                    const T diag0 = A.data(tile_coord(lane, lane));
                    const T inv_diag0 = (diag0 != T {}) ? (T(1) / diag0) : T(1);
                    const T diag1 = (lane < r) ? A.data(tile_coord(lane + 32, lane + 32)) : T {};
                    const T inv_diag1 = (diag1 != T {}) ? (T(1) / diag1) : T(1);

                    for (int col = 0; col < m; ++col) {
                        T val0 = Y.data(rhs_coord(lane, col));
                        T val1 = (lane < r) ? Y.data(rhs_coord(lane + 32, col)) : T {};

                        // Forward substitution (Phase 1: 0..31, Phase 2: 32..n-1)
#pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            if (lane == j)
                                val0 *= inv_diag0;
                            const T pivot = broadcast(val0, j);
                            if (lane > j)
                                val0 -= A.data(fwd_idx(lane, j)) * pivot;
                            if (lane < r)
                                val1 -= A.data(fwd_idx(lane + 32, j)) * pivot;
                        }
#pragma unroll
                        for (int j = 0; j < r; ++j) {
                            if (lane == j)
                                val1 *= inv_diag1;
                            const T pivot = broadcast(val1, j);
                            if (lane > j && lane < r)
                                val1 -= A.data(fwd_idx(lane + 32, j + 32)) * pivot;
                        }

                        // Backward substitution (Phase 1: n-1..32, Phase 2: 31..0)
#pragma unroll
                        for (int j = r - 1; j >= 0; --j) {
                            if (lane == j)
                                val1 *= inv_diag1;
                            const T pivot = broadcast(val1, j);
                            if (lane < j)
                                val1 -= A.data(bwd_idx(lane + 32, j + 32)) * pivot;
                            val0 -= A.data(bwd_idx(lane, j + 32)) * pivot;
                        }
#pragma unroll
                        for (int j = 31; j >= 0; --j) {
                            if (lane == j)
                                val0 *= inv_diag0;
                            const T pivot = broadcast(val0, j);
                            if (lane < j)
                                val0 -= A.data(bwd_idx(lane, j)) * pivot;
                        }

                        X.data(rhs_coord(lane, col)) = val0;
                        if (lane < r)
                            X.data(rhs_coord(lane + 32, col)) = val1;
                    }
                }
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
                return;
            }
        }
    }
#endif
#endif
    scalar_cholesky_forward_substitution<Upper>(A, X, Y);
    scalar_cholesky_back_substitution<Upper>(A, X);
}


}  // namespace partitioned_gemm


template <typename Fwd, typename Bkwd, typename TileL, typename TileY, typename TileZ>
CUDA_CALLABLE TileZ& tile_lower_solve(Fwd fun_forward, Bkwd fun_bkwd, TileL& L, TileY& y, TileZ& z)
{
    // Copy y to z
    z = y;

#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    partitioned_gemm::scalar_cholesky_forward_substitution<false>(L, z, y);
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        partitioned_gemm::scalar_cholesky_forward_substitution<false>(L, z, y);
    } else {
        WP_TILE_SYNC();
        fun_forward(L.data.ptr, z.data.ptr);
        WP_TILE_SYNC();
    }
#endif

    return z;
}

template <typename Fwd, typename TileL, typename TileY>
CUDA_CALLABLE void tile_lower_solve_inplace(Fwd fun_forward, TileL& L, TileY& y)
{
#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    partitioned_gemm::scalar_cholesky_forward_substitution<false>(L, y, y);
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        partitioned_gemm::scalar_cholesky_forward_substitution<false>(L, y, y);
    } else {
        WP_TILE_SYNC();
        fun_forward(L.data.ptr, y.data.ptr);
        WP_TILE_SYNC();
    }
#endif
}

// Adjoint of the out-of-place lower solve L z = y.
//
// Two leading func params (Fwd, Bkwd) mirror the two-func-var dispatch tuple in
// builtins.py (var_fwd, var_bkwd); Bkwd is the backward TRSM that solves the
// transposed system L^T w = adj_ret.
template <
    typename Fwd,
    typename Bkwd,
    typename TileL,
    typename TileY,
    typename TileZ,
    typename AdjFwd,
    typename AdjBkwd,
    typename AdjTileL,
    typename AdjTileY,
    typename AdjTileZ,
    typename AdjRet>
CUDA_CALLABLE void adj_tile_lower_solve(
    Fwd fun_forward,
    Bkwd fun_bkwd,
    TileL& L,
    TileY& y,
    TileZ& z,
    AdjFwd adj_fun_forward,
    AdjBkwd adj_fun_bkwd,
    AdjTileL& adj_L,
    AdjTileY& adj_y,
    AdjTileZ& adj_z,
    AdjRet& adj_ret
)
{
    using T = typename AdjRet::Type;

    // n = matrix dimension, nrhs = number of right-hand sides (1 for a vector RHS).
    constexpr int n = TileL::Layout::Shape::dim(1);
    constexpr int nrhs = (TileZ::Layout::Shape::N == 1) ? 1 : TileZ::Layout::Shape::dim(1);

    // Raw scratch for the transposed solve L^T W = adj_ret. Cooperative CPU
    // fibers must share this storage across their thread-strided phases.
#if WP_TILE_DEVICE
    __shared__ T W[n * nrhs];
#else
    T W_local[WP_TILE_BLOCK_DIM == 1 ? n * nrhs : 1];
    T* W;
    if constexpr (WP_TILE_BLOCK_DIM == 1)
        W = W_local;
    else
        W = (T*)tile_shared_storage_t::alloc(int(sizeof(T) * n * nrhs));
#endif

    // Give the scalar fallback tile indexing without allocating tile storage.
    using WLayout = tile_layout_strided_t<typename TileZ::Layout::Shape>;
    tile_shared_t<T, WLayout, false> W_tile(W);

    // Preload the incoming gradient adj_ret into W (row-major, contiguous).
    for (int idx = WP_TILE_THREAD_IDX; idx < n * nrhs; idx += WP_TILE_BLOCK_DIM) {
        if constexpr (TileZ::Layout::Shape::N == 1) {
            W[idx] = adj_ret.grad(tile_coord(idx));
        } else {
            W[idx] = adj_ret.grad(tile_coord(idx / nrhs, idx % nrhs));
        }
    }
    WP_TILE_SYNC();

#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    // scalar path
    partitioned_gemm::scalar_cholesky_back_substitution<false>(L, W_tile);
#else
    if constexpr (wp_is_null_func<Bkwd>::value) {
        partitioned_gemm::scalar_cholesky_back_substitution<false>(L, W_tile);
    } else {
        // MathDx path: in-place TRSM into the raw scratch.
        fun_bkwd(L.data.ptr, W);
        WP_TILE_SYNC();
    }
#endif

    // Accumulate the rhs gradient: adj_y += W (element-wise, any rank).
    for (int idx = WP_TILE_THREAD_IDX; idx < n * nrhs; idx += WP_TILE_BLOCK_DIM) {
        if constexpr (TileZ::Layout::Shape::N == 1) {
            adj_y.grad(tile_coord(idx)) += W[idx];
        } else {
            adj_y.grad(tile_coord(idx / nrhs, idx % nrhs)) += W[idx];
        }
    }
    WP_TILE_SYNC();

    // Accumulate the factor gradient: adj_L -= tril(W Z^T), lower triangle only.
    // Vector RHS (nrhs == 1) recovers adj_L[i, j] -= W[i] * z[j].
    for (int idx = WP_TILE_THREAD_IDX; idx < n * n; idx += WP_TILE_BLOCK_DIM) {
        int row = idx / n;
        int col = idx % n;
        if (row >= col) {
            T s = T(0);
            for (int k = 0; k < nrhs; ++k) {
                if constexpr (TileZ::Layout::Shape::N == 1) {
                    s += W[row] * z.data(tile_coord(col));
                } else {
                    s += W[row * nrhs + k] * z.data(tile_coord(col, k));
                }
            }
            adj_L.grad(tile_coord(row, col)) -= s;
        }
    }
    WP_TILE_SYNC();

#if !WP_TILE_DEVICE
    if constexpr (WP_TILE_BLOCK_DIM > 1)
        tile_shared_storage_t::alloc(-int(sizeof(T) * n * nrhs));
#endif
}

template <typename Fwd, typename TileL, typename TileY, typename AdjFwd, typename AdjTileL, typename AdjTileY>
CUDA_CALLABLE void adj_tile_lower_solve_inplace(
    Fwd fun_forward, TileL& L, TileY& y, AdjFwd adj_fun_forward, AdjTileL& adj_L, AdjTileY& adj_y
)
{
    // MISSINGADJOINT: same math as adj_tile_lower_solve but operating in place on
    // adj_y; adj_L -= outer(adj_y_new, y_pre_solve)
}


template <typename Fwd, typename TileU, typename TileZ, typename TileX>
CUDA_CALLABLE TileX& tile_upper_solve(Fwd fun_forward, TileU& U, TileZ& z, TileX& x)
{
    // Copy z to x
    x = z;

#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    {
        auto L = tile_transpose(U);
        partitioned_gemm::scalar_cholesky_back_substitution<false>(L, x);
    }
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        auto L = tile_transpose(U);
        partitioned_gemm::scalar_cholesky_back_substitution<false>(L, x);
    } else {
        WP_TILE_SYNC();
        fun_forward(U.data.ptr, x.data.ptr);
        WP_TILE_SYNC();
    }
#endif

    return x;
}

template <typename Fwd, typename TileU, typename TileZ>
CUDA_CALLABLE void tile_upper_solve_inplace(Fwd fun_forward, TileU& U, TileZ& z)
{
#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    {
        auto L = tile_transpose(U);
        partitioned_gemm::scalar_cholesky_back_substitution<false>(L, z);
    }
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        auto L = tile_transpose(U);
        partitioned_gemm::scalar_cholesky_back_substitution<false>(L, z);
    } else {
        WP_TILE_SYNC();
        fun_forward(U.data.ptr, z.data.ptr);
        WP_TILE_SYNC();
    }
#endif
}

template <
    typename Fwd,
    typename TileU,
    typename TileZ,
    typename TileX,
    typename AdjFwd,
    typename AdjTileU,
    typename AdjTileZ,
    typename AdjTileX,
    typename AdjRet>
CUDA_CALLABLE void adj_tile_upper_solve(
    Fwd fun_forward,
    TileU& U,
    TileZ& z,
    TileX& x,
    AdjFwd adj_fun_forward,
    AdjTileU& adj_U,
    AdjTileZ& adj_z,
    AdjTileX& adj_x,
    AdjRet& adj_ret
)
{
    // MISSINGADJOINT: adjoint is the transposed (lower) solve U^T y = adj_ret; then adj_z
    // += y and adj_U -= outer(x, y)
}

template <typename Fwd, typename TileU, typename TileZ, typename AdjFwd, typename AdjTileU, typename AdjTileZ>
CUDA_CALLABLE void adj_tile_upper_solve_inplace(
    Fwd fun_forward, TileU& U, TileZ& z, AdjFwd adj_fun_forward, AdjTileU& adj_U, AdjTileZ& adj_z
)
{
    // MISSINGADJOINT: same math as adj_tile_upper_solve but operating in place on
    // adj_z; adj_U -= outer(z_post_solve, adj_z_new)
}


template <bool Upper, typename Fwd, typename TileA, typename TileY, typename TileX>
CUDA_CALLABLE TileX& tile_cholesky_solve(Fwd fun_forward, TileA& A, TileY& Y, TileX& X)
{
#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    partitioned_gemm::scalar_cholesky_solve<Upper>(A, X, Y);
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        partitioned_gemm::scalar_cholesky_solve<Upper>(A, X, Y);
    } else {
        // Copy y to x for in-place MathDx solve
        X = Y;
        WP_TILE_SYNC();
        fun_forward(A.data.ptr, X.data.ptr);
        WP_TILE_SYNC();
    }
#endif

    return X;
}

template <bool Upper, typename Fwd, typename TileA, typename TileY>
CUDA_CALLABLE void tile_cholesky_solve_inplace(Fwd fun_forward, TileA& A, TileY& Y)
{
#if !defined(__CUDA_ARCH__) || WP_ENABLE_MATHDX == 0
    partitioned_gemm::scalar_cholesky_solve<Upper>(A, Y, Y);
#else
    if constexpr (wp_is_null_func<Fwd>::value) {
        partitioned_gemm::scalar_cholesky_solve<Upper>(A, Y, Y);
    } else {
        WP_TILE_SYNC();
        fun_forward(A.data.ptr, Y.data.ptr);
        WP_TILE_SYNC();
    }
#endif
}

template <
    bool Upper,
    typename Fwd,
    typename TileA,
    typename TileY,
    typename TileX,
    typename AdjFwd,
    typename AdjTileA,
    typename AdjTileY,
    typename AdjTileX,
    typename AdjRet>
CUDA_CALLABLE void adj_tile_cholesky_solve(
    Fwd fun_forward,
    TileA& A,
    TileY& Y,
    TileX& X,
    AdjFwd adj_fun_forward,
    AdjTileA& adj_A,
    AdjTileY& adj_Y,
    AdjTileX& adj_X,
    AdjRet& adj_ret
)
{
    // MISSINGADJOINT: implicit differentiation through A X = Y: solve A Z = adj_ret,
    // then adj_Y += Z and adj_A -= sym(outer(Z, X))
}

template <
    bool Upper,
    typename Fwd,
    typename TileA,
    typename TileY,
    typename AdjFwd,
    typename AdjTileA,
    typename AdjTileY>
CUDA_CALLABLE void adj_tile_cholesky_solve_inplace(
    Fwd fun_forward, TileA& A, TileY& Y, AdjFwd adj_fun_forward, AdjTileA& adj_A, AdjTileY& adj_Y
)
{
    // MISSINGADJOINT: same math as adj_tile_cholesky_solve operating in place
    // on adj_Y; adj_A -= sym(outer(adj_Y_new, Y_post_solve))
}


}  // namespace wp

#ifdef __clang__
#pragma clang diagnostic pop
#endif
