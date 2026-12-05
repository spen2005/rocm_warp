// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32)
namespace wp {

inline __device__ constexpr int hip_sparse_off_idx(int tr, int tc) { return ((tr * (9 - tr)) >> 1) + (tc - 1); }

template <typename T>
inline __device__ T* hip_row_ptr(const array_t<T>& a, int world_u)
{
    return reinterpret_cast<T*>(reinterpret_cast<char*>(a.data) + size_t(world_u) * size_t(a.strides[0]));
}

inline __device__ void hip_sparse_mark_nz(unsigned int& h_nz, int r, int c, int n)
{
    if (n <= 96 && r >= 0 && c > r && c < n) {
        const int tr = r >> 4;
        const int tc = c >> 4;
        if (tr < tc)
            h_nz |= (1u << hip_sparse_off_idx(tr, tc));
    }
}

// Seed the upper-triangular 8-word sectors of hessian[world, :, :] on a single
// wave32 (blockDim.x == 32, world = blockIdx.x, lane = threadIdx.x), matching
// the exact below-diagonal sector zeros, unit padded diagonals for r >= nv,
// lower-triangle sparse M, and optional DOF friction diagonal addition.
// Accumulates the 15-bit off-diagonal 16x16 tile non-zero mask in h_nz.
inline __device__ void hip_seed_sparse_h_wave(
    int world,
    int lane,
    int nv,
    const array_t<int>& m_elemid,
    const array_t<int>& nf,
    const array_t<float>& m_val,
    const array_t<float>& d_val,
    const array_t<int>& states,
    const array_t<int>& fric_id,
    const array_t<bool>& done,
    array_t<float>& hessian,
    int active_state,
    unsigned int& h_nz
)
{
    if (world < 0 || world >= hessian.shape[0] || world >= done.shape[0])
        return;
    if (*wp::address(done, world))
        return;

    const int n = hessian.shape[1];
    if (n <= 0 || hessian.shape[2] != n)
        return;

    const int world_u = __builtin_amdgcn_readfirstlane(world);
    const bool uniform_wave = __all(world == world_u);
    const int nf_w = (world < nf.shape[0]) ? *wp::address(nf, world) : 0;
    const bool dense_h = (hessian.strides[2] == int(sizeof(float)) && (hessian.strides[1] & 3) == 0
                          && (hessian.strides[0] & 3) == 0);
    const int h_s1 = dense_h ? (hessian.strides[1] >> 2) : 0;
    const int m_elem_s0 = (m_elemid.strides[0] >> 2);

    const bool dense_seed = dense_h && uniform_wave && (n & 7) == 0 && nv >= 0 && nv <= n
        && size_t(n) * size_t(h_s1) < 0x7fffffffULL
        && m_elemid.strides[1] == int(sizeof(int)) && (m_elemid.strides[0] & 3) == 0
        && m_elemid.shape[0] >= nv && m_elemid.shape[1] >= nv
        && size_t(nv) * size_t(m_elem_s0) < 0x7fffffffULL
        && m_val.strides[1] == int(sizeof(float)) && (m_val.strides[0] & 3) == 0
        && world_u < m_val.shape[0]
        && (nf_w <= 0
            || (fric_id.strides[1] == int(sizeof(int)) && (fric_id.strides[0] & 3) == 0
                && world_u < fric_id.shape[0] && fric_id.shape[1] >= nv
                && states.strides[1] == int(sizeof(int)) && (states.strides[0] & 3) == 0
                && world_u < states.shape[0]
                && d_val.strides[1] == int(sizeof(float)) && (d_val.strides[0] & 3) == 0
                && world_u < d_val.shape[0]));

    if (dense_seed) {
        float* const h_plane = hip_row_ptr(hessian, world_u);
        const int* const m_elem_data = m_elemid.data;
        const float* const m_row = hip_row_ptr(m_val, world_u);
        const bool track_nz = (n <= 96);
        const int r_lane = lane >> 3;
        const int c_off = lane & 7;

#pragma unroll 1
        for (int r_base = 0; r_base < n; r_base += 4) {
            const int b = r_base & ~7;
            const int r = r_base + r_lane;
            float* const h_row = h_plane + r * h_s1;
            if (r_base >= nv) {
#pragma unroll 1
                for (int c_base = b; c_base < n; c_base += 8) {
                    const int c = c_base + c_off;
                    h_row[c] = (r == c) ? 1.0f : 0.0f;
                }
            } else {
                const int tr = r >> 4;
                const int* const m_elem_r = m_elem_data + r;
#pragma unroll 1
                for (int c_base = b; c_base < n; c_base += 8) {
                    const int c = c_base + c_off;
                    float h = 0.0f;
                    if (c >= r) {
                        if (r >= nv) {
                            h = (r == c) ? 1.0f : 0.0f;
                        } else if (c < nv) {
                            const int elemid = m_elem_r[c * m_elem_s0];
                            if (elemid >= 0) {
                                h = m_row[elemid];
                                if (track_nz && tr < (c >> 4) && h != 0.0f) {
                                    h_nz |= (1u << hip_sparse_off_idx(tr, c >> 4));
                                }
                            }
                        }
                    }
                    h_row[c] = h;
                }
            }
        }

        if (nf_w > 0 && nv > 0) {
            const int* const fric_row = hip_row_ptr(fric_id, world_u);
            const int* const state_row = hip_row_ptr(states, world_u);
            const float* const d_row = hip_row_ptr(d_val, world_u);
            for (int r = lane; r < nv; r += 32) {
                const int efcid = fric_row[r];
                if (efcid >= 0 && state_row[efcid] == active_state) {
                    float* const diag = h_plane + r * h_s1 + r;
                    *diag = wp::add(*diag, d_row[efcid]);
                }
            }
        }

        asm volatile("" ::: "memory");
        return;
    }

    const int total_elems = n * n;
    for (int i = 0; i < n; ++i) {
        const int row_end = (i + 1) * n;
        const int first_sector = wp::max((i * n + 7) / 8, (i * n + i) / 8);
        const int last_sector = (row_end - 1) / 8;
        const int n_elems = (last_sector - first_sector + 1) * 8;
        for (int idx = lane; idx < n_elems; idx += 32) {
            const int s = first_sector + (idx >> 3);
            const int e = s * 8 + (idx & 7);
            if (e >= total_elems)
                continue;
            const bool next_row = (e >= row_end);
            const int r = next_row ? (i + 1) : i;
            const int c = e - r * n;
            float h = 0.0f;
            if (c >= r) {
                if (r >= nv) {
                    h = (r == c) ? 1.0f : 0.0f;
                } else if (c < nv) {
                    const int elemid = *wp::address(m_elemid, c, r);
                    if (elemid >= 0) {
                        h = *wp::address(m_val, world, elemid);
                    }
                    if (r == c && nf_w > 0) {
                        const int efcid = *wp::address(fric_id, world, r);
                        if (efcid >= 0 && *wp::address(states, world, efcid) == active_state) {
                            h = wp::add(h, *wp::address(d_val, world, efcid));
                        }
                    }
                }
            }
            *wp::address(hessian, world, r, c) = h;
            if (n <= 96 && r < c && (r >> 4) < (c >> 4) && h != 0.0f) {
                h_nz |= (1u << hip_sparse_off_idx(r >> 4, c >> 4));
            }
        }
    }

    asm volatile("" ::: "memory");
}

inline __device__ void hip_seed_sparse_h_publish_nz(
    array_t<uint32>& sb,
    int world,
    int lane,
    int n,
    unsigned int h_nz
)
{
    if (sb.data != nullptr && sb.strides[1] == int(sizeof(uint32)) && (sb.strides[0] & 3) == 0 && world >= 0
        && world < sb.shape[0] && sb.shape[1] >= 4 && n > 0 && n <= 96) {
        h_nz |= __shfl_xor(h_nz, 16, 32);
        h_nz |= __shfl_xor(h_nz, 8, 32);
        h_nz |= __shfl_xor(h_nz, 4, 32);
        h_nz |= __shfl_xor(h_nz, 2, 32);
        h_nz |= __shfl_xor(h_nz, 1, 32);
        if (lane == 0) {
            uint32* sb_row = sb.data + size_t(world) * size_t(sb.strides[0] >> 2);
            sb_row[1] = (h_nz & 0x7fffu) | (1u << 15);
        }
    }
}

// Process two equal 15-column supports on a full 32-lane wave. Stage the second
// result so every lane publishes all first-group atomics before any second-group ones.
inline __device__ bool hip_sparse_pair(
    int world,
    int lane,
    int group,
    int count,
    int slots,
    int head,
    int members,
    int base_address,
    int support,
    const array_t<int>& heads,
    const array_t<int>& sizes,
    const array_t<int>& addresses,
    const array_t<int>& widths,
    const array_t<int>& indices,
    const array_t<int>& states,
    const array_t<float>& values,
    const array_t<float>& weights,
    array_t<float>& hessian,
    int quadratic,
    size_t linear,
    const launch_bounds_t<3>& dim,
    unsigned int* h_nz_out = nullptr
)
{
    if (world < 0 || world >= dim.shape[0] || world >= heads.shape[0] || world >= sizes.shape[0]
        || world >= addresses.shape[0] || world >= widths.shape[0] || world >= indices.shape[0]
        || world >= states.shape[0] || world >= values.shape[0] || world >= weights.shape[0] || group < 0 || count <= 1
        || group >= count - 1 || group >= heads.shape[1] - 1 || group >= sizes.shape[1] - 1 || head < 0
        || head > states.shape[1] - 4 || head > weights.shape[1] - 4 || head > addresses.shape[1] - 4
        || base_address < 0 || base_address > indices.shape[2] - 15)
        return false;
    if (members == 4 && support == 15 && slots == 1 && group + 1 < count && dim.coord_mult == 1 && dim.shape[1] == 1
        && dim.shape[2] == 32 && (blockDim.x % 32) == 0 && __builtin_amdgcn_wavefrontsize() == 32
        && size_t(world) == linear / 32 && lane == static_cast<int>(threadIdx.x % 32)
        && __activemask() == 0xffffffffu
        && hessian.shape[0] == dim.shape[0] && hessian.shape[1] > 0 && hessian.shape[2] > 0 && hessian.strides[2] == 4
        && hessian.strides[1] >= 4ll * hessian.shape[2]
        && hessian.strides[0] >= 1ll * hessian.shape[1] * hessian.strides[1]) {
        const int g2 = group + 1;
        const int rows2 = *wp::address(sizes, world, g2);
        if (rows2 == 4) {
            const int head2 = *wp::address(heads, world, g2);
            if (head2 < 0 || head2 >= widths.shape[1] || head2 > states.shape[1] - 4 || head2 > weights.shape[1] - 4
                || head2 > addresses.shape[1] - 4)
                return false;
            const int width2 = *wp::address(widths, world, head2);
            if (width2 == 15) {
                const int adr2 = *wp::address(addresses, world, head2);
                if (adr2 < 0 || adr2 > indices.shape[2] - 15)
                    return false;
                int first = 0, second = 0;
                if (lane < 15) {
                    first = *wp::address(indices, world, 0, base_address + lane);
                    second = *wp::address(indices, world, 0, adr2 + lane);
                }
                const int pred = __shfl_up(first, 1, 32);
                if (__all(
                        lane >= 15
                        || (first == second && first >= 0 && first < hessian.shape[1] && first < hessian.shape[2]
                            && (lane == 0 || pred > first))
                    )) {
                    float jac[2][4], scale[2][4];
                    bool active[2][4];
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const int r = (b ? head2 : head) + m;
                            active[b][m] = *wp::address(states, world, r) == quadratic;
                            jac[b][m] = 0.0f;
                            scale[b][m] = 0.0f;
                            if (active[b][m]) {
                                scale[b][m] = *wp::address(weights, world, r);
                                const int base = *wp::address(addresses, world, r);
                                if (base < 0 || base > values.shape[2] - 15)
                                    return false;
                                if (lane < 15) {
                                    jac[b][m] = *wp::address(values, world, 0, base + lane);
                                }
                            }
                        }
                    }
                    // Bound all active preloaded operands before either paired group publishes.
                    // abs(x) <= 2^32 keeps the triple product and four-term reduction finite.
                    bool bounded = true;
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
#pragma unroll
                        for (int member = 0; member < 4; ++member) {
                            bounded &= (__float_as_uint(jac[g][member]) & 0x7fffffffu) <= 0x4f800000u;
                            bounded &= (__float_as_uint(scale[g][member]) & 0x7fffffffu) <= 0x4f800000u;
                        }
                    }
                    if (__all(bounded)) {
                        // This wave exclusively owns hessian[world, :, :] (dim=(worlds,1,32), host-proven
                        // non-aliasing dense layout) and pred > first guarantees strictly distinct (dr, dc)
                        // per lane (with r <= c => dr >= dc, so min=dc, max=dr).
                        float* h_plane = hessian.data + size_t(world) * size_t(hessian.strides[0] >> 2);
                        const int h_s1 = hessian.strides[1] >> 2;
                        static constexpr unsigned char kTriC[120] = {
                            0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4,
                            5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7,
                            7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8,
                            9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10,
                            10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11,
                            11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
                            12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
                            14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
                        };
#pragma unroll
                        for (int base = 0; base < 120; base += 32) {
                            const int e = wp::min(base + lane, 119);
                            const int c = static_cast<int>(kTriC[e]);
                            const int r = e - ((c * (c + 1)) >> 1);
                            const int dr = __shfl(first, r), dc = __shfl(first, c);
                            float v[2] = { 0.0f, 0.0f };
#pragma unroll
                            for (int b = 0; b < 2; ++b) {
#pragma unroll
                                for (int m = 0; m < 4; ++m) {
                                    const float jr = __shfl(jac[b][m], r), jc = __shfl(jac[b][m], c);
                                    if (active[b][m])
                                        v[b] = wp::add(v[b], wp::mul(wp::mul(jr, scale[b][m]), jc));
                                }
                            }
                            if (base + lane < 120) {
                                const bool do0 = (v[0] != 0.0f);
                                const bool do1 = (v[1] != 0.0f);
                                if (do0 || do1) {
                                    float* addr = h_plane + dc * h_s1 + dr;
                                    float cur = *addr;
                                    if (do0)
                                        cur = wp::add(cur, v[0]);
                                    if (do1)
                                        cur = wp::add(cur, v[1]);
                                    *addr = cur;
                                    if (h_nz_out != nullptr && hessian.shape[1] <= 96) {
                                        const int tr = dc >> 4;
                                        const int tc = dr >> 4;
                                        if (tr < tc)
                                            *h_nz_out |= (1u << hip_sparse_off_idx(tr, tc));
                                    }
                                }
                            }
                        }
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

}  // namespace wp
#endif
