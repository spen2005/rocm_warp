// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "bvh.h"
#include "cuda_util.h"
#include "error.h"
#include "mesh.h"
#include "scan.h"

extern CUcontext get_current_context();

namespace wp {

__global__ void compute_triangle_bounds_and_average_edge_length(
    int n,
    const vec3* WP_RESTRICT points,
    const int* WP_RESTRICT indices,
    vec3* WP_RESTRICT lowers,
    vec3* WP_RESTRICT uppers,
    Mesh* WP_RESTRICT mesh
)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float edge_sum = 0.0f;

    if (tid < n) {
        const int i = indices[tid * 3 + 0];
        const int j = indices[tid * 3 + 1];
        const int k = indices[tid * 3 + 2];

        const vec3 p = points[i];
        const vec3 q = points[j];
        const vec3 r = points[k];

        lowers[tid] = min(min(p, q), r);
        uppers[tid] = max(max(p, q), r);

        edge_sum = length(p - q) + length(p - r) + length(q - r);
    }

    // Block-level reduction for average edge length (warp shuffle + shared memory)
    __shared__ float sdata[32];
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;

    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        edge_sum += __shfl_down(edge_sum, offset);
#else
        edge_sum += __shfl_down_sync(0xffffffffu, edge_sum, offset);
#endif
    }
    if (lane == 0) {
        sdata[wid] = edge_sum;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        float val = (lane < num_warps) ? sdata[lane] : 0.0f;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
            val += __shfl_down(val, offset);
#else
            val += __shfl_down_sync(0xffffffffu, val, offset);
#endif
        }
        if (lane == 0 && n > 0) {
            const float contrib = val / (3.0f * (float)n);
            if (gridDim.x == 1) {
                mesh->average_edge_length = contrib;
            } else {
                atomicAdd(&mesh->average_edge_length, contrib);
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
struct MeshDeviceBlock {
    wp::Mesh mesh;
    int refit_block_counter;
    float refit_edge_accum;
};

__device__ __forceinline__ void bvh_store_node_xyz(BVHPackedNodeHalf* ptr, const vec3& v)
{
    const uint64_t xy = static_cast<uint64_t>(__float_as_uint(v[0]))
        | (static_cast<uint64_t>(__float_as_uint(v[1])) << 32);
    *reinterpret_cast<uint64_t*>(ptr) = xy;
    *(reinterpret_cast<uint32_t*>(ptr) + 2) = __float_as_uint(v[2]);
}

__device__ __forceinline__ void
bvh_load_node_xyz_coherent(const BVHPackedNodeHalf* ptr, float& x, float& y, float& z)
{
    const uint64_t xy = __hip_atomic_load(
        reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
    );
    const uint32_t zb = __hip_atomic_load(
        reinterpret_cast<const uint32_t*>(ptr) + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
    );
    x = __uint_as_float(static_cast<uint32_t>(xy));
    y = __uint_as_float(static_cast<uint32_t>(xy >> 32));
    z = __uint_as_float(zb);
}

__device__ __forceinline__ int bvh_find_sibling_lane(int parent, int lane, int level)
{
    if (level >= 5) {
        return -1;
    }
    const unsigned long long active = __ballot(true);
    if ((active & (active - 1ULL)) == 0ULL) {
        return -1;
    }

    // O(1) power-of-2 butterfly sibling check: level 0->xor1, 1->xor2, 2->xor4, 3->xor8, 4->xor16.
    const int xor_stride = 1 << level;
    const int partner_lane = lane ^ xor_stride;
    const int partner_parent = __shfl_xor(parent, xor_stride);
    if ((((active >> partner_lane) & 1ULL) != 0ULL) && (partner_parent == parent)) {
        return partner_lane;
    }
    return -1;
}

__device__ __forceinline__ void accumulate_mesh_average_edge_length(
    float edge_sum, int num_tris, Mesh* WP_RESTRICT mesh, int* WP_RESTRICT block_counter, float* WP_RESTRICT edge_accum
)
{
    __shared__ float sdata[32];
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;

    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        edge_sum += __shfl_down(edge_sum, offset);
    }
    if (lane == 0) {
        sdata[wid] = edge_sum;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        float val = (lane < num_warps) ? sdata[lane] : 0.0f;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            val += __shfl_down(val, offset);
        }
        if (lane == 0 && num_tris > 0) {
            if (gridDim.x == 1) {
                mesh->average_edge_length = val / (3.0f * (float)num_tris);
            } else {
                atomicAdd(edge_accum, val);
                const int done = __hip_atomic_fetch_add(block_counter, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (done == static_cast<int>(gridDim.x) - 1) {
                    const unsigned int total_bits = atomicExch(reinterpret_cast<unsigned int*>(edge_accum), 0u);
                    __hip_atomic_store(block_counter, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    mesh->average_edge_length = __uint_as_float(total_bits) / (3.0f * (float)num_tris);
                }
            }
        }
    }
}

// Fused mesh refit kernel: computes per-triangle AABBs (writing mesh lowers/uppers),
// accumulates average edge length via block reduction, and refits the entire BVH bottom-up
// in a single kernel launch (eliminating separate bounds pass and DRAM round-trip of item bounds).
// Uses intra-wave register sibling merging and L2-coherent cross-wave loads/stores (no global_inv).
template <bool HAS_MUTED_LEAVES>
__launch_bounds__(256)
__global__ void mesh_refit_bvh_kernel(
    int num_leaf_nodes,
    int num_tris,
    const int* __restrict__ parents,
    int* __restrict__ child_count,
    const int* __restrict__ primitive_indices,
    BVHPackedNodeHalf* __restrict__ node_lowers,
    BVHPackedNodeHalf* __restrict__ node_uppers,
    const vec3* WP_RESTRICT points,
    const int* WP_RESTRICT indices,
    vec3* WP_RESTRICT item_lowers,
    vec3* WP_RESTRICT item_uppers,
    Mesh* WP_RESTRICT mesh,
    int* WP_RESTRICT block_counter,
    float* WP_RESTRICT edge_accum
)
{
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    float edge_sum = 0.0f;
    vec3 cur_lo(FLT_MAX, FLT_MAX, FLT_MAX);
    vec3 cur_hi(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    bool has_written = false;
    bool is_active_leaf = false;

    if (index < num_leaf_nodes) {
        const float4 init_l_f4 = *reinterpret_cast<const float4*>(&node_lowers[index]);
        BVHPackedNodeHalf init_l = *reinterpret_cast<const BVHPackedNodeHalf*>(&init_l_f4);
        if (init_l.b) {
            is_active_leaf = true;
            const int init_parent = parents[index];
            if (!HAS_MUTED_LEAVES || init_parent == -1 || !node_lowers[init_parent].b) {
                const float4 init_u_f4 = *reinterpret_cast<const float4*>(&node_uppers[index]);
                BVHPackedNodeHalf init_u = *reinterpret_cast<const BVHPackedNodeHalf*>(&init_u_f4);
                const int start = init_l.i;
                const int end = init_u.i;

                vec3 b_lo(FLT_MAX, FLT_MAX, FLT_MAX);
                vec3 b_hi(-FLT_MAX, -FLT_MAX, -FLT_MAX);
                int pc = start;
                // Unroll 4-wide to overlap the 3-hop pointer chase (primitive_indices -> indices -> points).
                for (; pc + 3 < end; pc += 4) {
                    const int p0 = primitive_indices[pc + 0];
                    const int p1 = primitive_indices[pc + 1];
                    const int p2 = primitive_indices[pc + 2];
                    const int p3 = primitive_indices[pc + 3];

                    const int* t0 = indices + p0 * 3;
                    const int* t1 = indices + p1 * 3;
                    const int* t2 = indices + p2 * 3;
                    const int* t3 = indices + p3 * 3;
                    const int i0 = t0[0], j0 = t0[1], k0 = t0[2];
                    const int i1 = t1[0], j1 = t1[1], k1 = t1[2];
                    const int i2 = t2[0], j2 = t2[1], k2 = t2[2];
                    const int i3 = t3[0], j3 = t3[1], k3 = t3[2];

                    auto process_tri = [&](int prim, int ii, int jj, int kk) {
                        const vec3 p = points[ii];
                        const vec3 q = points[jj];
                        const vec3 r = points[kk];
                        const vec3 t_lo(
                            fminf(fminf(p[0], q[0]), r[0]),
                            fminf(fminf(p[1], q[1]), r[1]),
                            fminf(fminf(p[2], q[2]), r[2])
                        );
                        const vec3 t_hi(
                            fmaxf(fmaxf(p[0], q[0]), r[0]),
                            fmaxf(fmaxf(p[1], q[1]), r[1]),
                            fmaxf(fmaxf(p[2], q[2]), r[2])
                        );
                        item_lowers[prim] = t_lo;
                        item_uppers[prim] = t_hi;
                        b_lo = vec3(fminf(b_lo[0], t_lo[0]), fminf(b_lo[1], t_lo[1]), fminf(b_lo[2], t_lo[2]));
                        b_hi = vec3(fmaxf(b_hi[0], t_hi[0]), fmaxf(b_hi[1], t_hi[1]), fmaxf(b_hi[2], t_hi[2]));
                        edge_sum += length(p - q) + length(p - r) + length(q - r);
                    };
                    process_tri(p0, i0, j0, k0);
                    process_tri(p1, i1, j1, k1);
                    process_tri(p2, i2, j2, k2);
                    process_tri(p3, i3, j3, k3);
                }
                for (; pc < end; ++pc) {
                    const int prim = primitive_indices[pc];
                    const int* tri_idx = indices + prim * 3;
                    const int i = tri_idx[0];
                    const int j = tri_idx[1];
                    const int k = tri_idx[2];

                    const vec3 p = points[i];
                    const vec3 q = points[j];
                    const vec3 r = points[k];

                    const vec3 t_lo(
                        fminf(fminf(p[0], q[0]), r[0]),
                        fminf(fminf(p[1], q[1]), r[1]),
                        fminf(fminf(p[2], q[2]), r[2])
                    );
                    const vec3 t_hi(
                        fmaxf(fmaxf(p[0], q[0]), r[0]),
                        fmaxf(fmaxf(p[1], q[1]), r[1]),
                        fmaxf(fmaxf(p[2], q[2]), r[2])
                    );

                    item_lowers[prim] = t_lo;
                    item_uppers[prim] = t_hi;

                    b_lo = vec3(fminf(b_lo[0], t_lo[0]), fminf(b_lo[1], t_lo[1]), fminf(b_lo[2], t_lo[2]));
                    b_hi = vec3(fmaxf(b_hi[0], t_hi[0]), fmaxf(b_hi[1], t_hi[1]), fmaxf(b_hi[2], t_hi[2]));
                    edge_sum += length(p - q) + length(p - r) + length(q - r);
                }

                float4 out_l = init_l_f4;
                out_l.x = b_lo[0];
                out_l.y = b_lo[1];
                out_l.z = b_lo[2];
                *reinterpret_cast<float4*>(&node_lowers[index]) = out_l;

                float4 out_u = init_u_f4;
                out_u.x = b_hi[0];
                out_u.y = b_hi[1];
                out_u.z = b_hi[2];
                *reinterpret_cast<float4*>(&node_uppers[index]) = out_u;

                cur_lo = b_lo;
                cur_hi = b_hi;
                has_written = true;
            }
        }
    }

    // For compact trees without muted leaves, all edge lengths are already computed here:
    // perform the block reduction BEFORE the bottom-up walk so finished threads never wait
    // at a post-walk __syncthreads() for the single thread climbing to the root.
    if constexpr (!HAS_MUTED_LEAVES) {
        accumulate_mesh_average_edge_length(edge_sum, num_tris, mesh, block_counter, edge_accum);
    }

    if (is_active_leaf) {
        const int lane = threadIdx.x & (warpSize - 1);
        int parent = parents[index];
        int level = 0;

        // Walk up hierarchy
        while (parent != -1) {
            const int partner_lane = bvh_find_sibling_lane(parent, lane, level);
            ++level;
            float sib_lo_x = 0.0f, sib_lo_y = 0.0f, sib_lo_z = 0.0f;
            float sib_hi_x = 0.0f, sib_hi_y = 0.0f, sib_hi_z = 0.0f;
            if (__any(partner_lane >= 0)) {
                const int shfl_src = (partner_lane >= 0) ? partner_lane : lane;
                sib_lo_x = __shfl(cur_lo[0], shfl_src);
                sib_lo_y = __shfl(cur_lo[1], shfl_src);
                sib_lo_z = __shfl(cur_lo[2], shfl_src);
                sib_hi_x = __shfl(cur_hi[0], shfl_src);
                sib_hi_y = __shfl(cur_hi[1], shfl_src);
                sib_hi_z = __shfl(cur_hi[2], shfl_src);
            }

            if (partner_lane >= 0) {
                // Both siblings are active in the same wave: merge in registers (0 atomics, 0 global loads).
                if (lane > partner_lane) {
                    break;
                }
                if constexpr (HAS_MUTED_LEAVES) {
                    const BVHPackedNodeHalf pl = node_lowers[parent];
                    if (pl.b) {
                        const int parent_parent = parents[parent];
                        if (parent_parent == -1 || !node_lowers[parent_parent].b) {
                            const BVHPackedNodeHalf pu = node_uppers[parent];
                            const int start = pl.i;
                            const int end = pu.i;
                            vec3 b_lo(FLT_MAX, FLT_MAX, FLT_MAX);
                            vec3 b_hi(-FLT_MAX, -FLT_MAX, -FLT_MAX);
                            for (int pc = start; pc < end; ++pc) {
                                const int prim = primitive_indices[pc];
                                const int i = indices[prim * 3 + 0];
                                const int j = indices[prim * 3 + 1];
                                const int k = indices[prim * 3 + 2];
                                const vec3 p = points[i];
                                const vec3 q = points[j];
                                const vec3 r = points[k];
                                const vec3 t_lo(
                                    fminf(fminf(p[0], q[0]), r[0]),
                                    fminf(fminf(p[1], q[1]), r[1]),
                                    fminf(fminf(p[2], q[2]), r[2])
                                );
                                const vec3 t_hi(
                                    fmaxf(fmaxf(p[0], q[0]), r[0]),
                                    fmaxf(fmaxf(p[1], q[1]), r[1]),
                                    fmaxf(fmaxf(p[2], q[2]), r[2])
                                );
                                item_lowers[prim] = t_lo;
                                item_uppers[prim] = t_hi;
                                b_lo = vec3(fminf(b_lo[0], t_lo[0]), fminf(b_lo[1], t_lo[1]), fminf(b_lo[2], t_lo[2]));
                                b_hi = vec3(fmaxf(b_hi[0], t_hi[0]), fmaxf(b_hi[1], t_hi[1]), fmaxf(b_hi[2], t_hi[2]));
                                edge_sum += length(p - q) + length(p - r) + length(q - r);
                            }
                            float4 out_l = *reinterpret_cast<const float4*>(&pl);
                            out_l.x = b_lo[0];
                            out_l.y = b_lo[1];
                            out_l.z = b_lo[2];
                            *reinterpret_cast<float4*>(&node_lowers[parent]) = out_l;
                            float4 out_u = *reinterpret_cast<const float4*>(&pu);
                            out_u.x = b_hi[0];
                            out_u.y = b_hi[1];
                            out_u.z = b_hi[2];
                            *reinterpret_cast<float4*>(&node_uppers[parent]) = out_u;
                            cur_lo = b_lo;
                            cur_hi = b_hi;
                            has_written = true;
                        }
                        index = parent;
                        parent = parents[index];
                        continue;
                    }
                }
                cur_lo = vec3(fminf(cur_lo[0], sib_lo_x), fminf(cur_lo[1], sib_lo_y), fminf(cur_lo[2], sib_lo_z));
                cur_hi = vec3(fmaxf(cur_hi[0], sib_hi_x), fmaxf(cur_hi[1], sib_hi_y), fmaxf(cur_hi[2], sib_hi_z));
                bvh_store_node_xyz(&node_lowers[parent], cur_lo);
                bvh_store_node_xyz(&node_uppers[parent], cur_hi);
                has_written = true;
                index = parent;
                parent = parents[index];
                continue;
            }

            // Cross-wave merge: release our L2-coherent write and claim parent slot.
            const int finished = has_written
                ? __hip_atomic_fetch_add(&child_count[parent], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT)
                : __hip_atomic_fetch_add(&child_count[parent], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (finished == 1) {
                __hip_atomic_store(&child_count[parent], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

                int left_child, right_child;
                if constexpr (HAS_MUTED_LEAVES) {
                    const BVHPackedNodeHalf pl = node_lowers[parent];
                    const BVHPackedNodeHalf pu = node_uppers[parent];
                    if (pl.b) {
                        const int parent_parent = parents[parent];
                        if (parent_parent == -1 || !node_lowers[parent_parent].b) {
                            const int start = pl.i;
                            const int end = pu.i;
                            vec3 b_lo(FLT_MAX, FLT_MAX, FLT_MAX);
                            vec3 b_hi(-FLT_MAX, -FLT_MAX, -FLT_MAX);
                            for (int pc = start; pc < end; ++pc) {
                                const int prim = primitive_indices[pc];
                                const int i = indices[prim * 3 + 0];
                                const int j = indices[prim * 3 + 1];
                                const int k = indices[prim * 3 + 2];
                                const vec3 p = points[i];
                                const vec3 q = points[j];
                                const vec3 r = points[k];
                                const vec3 t_lo(
                                    fminf(fminf(p[0], q[0]), r[0]),
                                    fminf(fminf(p[1], q[1]), r[1]),
                                    fminf(fminf(p[2], q[2]), r[2])
                                );
                                const vec3 t_hi(
                                    fmaxf(fmaxf(p[0], q[0]), r[0]),
                                    fmaxf(fmaxf(p[1], q[1]), r[1]),
                                    fmaxf(fmaxf(p[2], q[2]), r[2])
                                );
                                item_lowers[prim] = t_lo;
                                item_uppers[prim] = t_hi;
                                b_lo = vec3(fminf(b_lo[0], t_lo[0]), fminf(b_lo[1], t_lo[1]), fminf(b_lo[2], t_lo[2]));
                                b_hi = vec3(fmaxf(b_hi[0], t_hi[0]), fmaxf(b_hi[1], t_hi[1]), fmaxf(b_hi[2], t_hi[2]));
                                edge_sum += length(p - q) + length(p - r) + length(q - r);
                            }
                            bvh_store_node_xyz(&node_lowers[parent], b_lo);
                            bvh_store_node_xyz(&node_uppers[parent], b_hi);
                            cur_lo = b_lo;
                            cur_hi = b_hi;
                            has_written = true;
                        }
                        index = parent;
                        parent = parents[index];
                        continue;
                    }
                    left_child = pl.i;
                    right_child = pu.i;
                } else {
                    left_child = static_cast<int>(*(reinterpret_cast<const uint32_t*>(&node_lowers[parent]) + 3) & 0x7fffffffu);
                    right_child = static_cast<int>(*(reinterpret_cast<const uint32_t*>(&node_uppers[parent]) + 3) & 0x7fffffffu);
                }

                // Targeted L2-coherent load of sibling bounds only (no global_inv L0/L1 flush).
                const int sibling = (index == left_child) ? right_child : left_child;

                float sl_x, sl_y, sl_z, su_x, su_y, su_z;
                bvh_load_node_xyz_coherent(&node_lowers[sibling], sl_x, sl_y, sl_z);
                bvh_load_node_xyz_coherent(&node_uppers[sibling], su_x, su_y, su_z);

                cur_lo = vec3(fminf(cur_lo[0], sl_x), fminf(cur_lo[1], sl_y), fminf(cur_lo[2], sl_z));
                cur_hi = vec3(fmaxf(cur_hi[0], su_x), fmaxf(cur_hi[1], su_y), fmaxf(cur_hi[2], su_z));

                bvh_store_node_xyz(&node_lowers[parent], cur_lo);
                bvh_store_node_xyz(&node_uppers[parent], cur_hi);
                has_written = true;
                index = parent;
                parent = parents[index];
            } else {
                break;
            }
        }
    }

    if constexpr (HAS_MUTED_LEAVES) {
        accumulate_mesh_average_edge_length(edge_sum, num_tris, mesh, block_counter, edge_accum);
    }
}
#endif

__global__ void bvh_refit_with_solid_angle_kernel(
    int n,
    const int* __restrict__ parents,
    int* __restrict__ child_count,
    BVHPackedNodeHalf* __restrict__ node_lowers,
    BVHPackedNodeHalf* __restrict__ node_uppers,
    const vec3* WP_RESTRICT points,
    const int* WP_RESTRICT indices,
    const int* WP_RESTRICT primitive_indices,
    SolidAngleProps* WP_RESTRICT solid_angle_props
)
{
    int index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < n) {
        bool leaf = node_lowers[index].b;
        int parent = parents[index];

        if (leaf) {
            BVHPackedNodeHalf& lower = node_lowers[index];
            BVHPackedNodeHalf& upper = node_uppers[index];

            // update the leaf node
            bool true_leaf = true;

            if (parent != -1) {
                true_leaf = !node_lowers[parent].b;
            }

            if (true_leaf) {
                SolidAngleProps node_solid_angle_props;

                const int start = lower.i;
                const int end = upper.i;

                // loops through primitives in the leaf
                for (int primitive_counter = start; primitive_counter < end; primitive_counter++) {
                    int primitive_index = primitive_indices[primitive_counter];
                    if (primitive_counter == start) {
                        precompute_triangle_solid_angle_props(
                            points[indices[primitive_index * 3 + 0]], points[indices[primitive_index * 3 + 1]],
                            points[indices[primitive_index * 3 + 2]], node_solid_angle_props
                        );
                    } else {
                        SolidAngleProps triangle_solid_angle_props;
                        precompute_triangle_solid_angle_props(
                            points[indices[primitive_index * 3 + 0]], points[indices[primitive_index * 3 + 1]],
                            points[indices[primitive_index * 3 + 2]], triangle_solid_angle_props
                        );
                        node_solid_angle_props = combine_precomputed_solid_angle_props(
                            &node_solid_angle_props, &triangle_solid_angle_props
                        );
                    }
                }

                (vec3&)lower = node_solid_angle_props.box.lower;
                (vec3&)upper = node_solid_angle_props.box.upper;
                solid_angle_props[index] = node_solid_angle_props;
            }
        }

        else {
            // only keep leaf threads
            return;
        }

        // update hierarchy
        for (;;) {
            parent = parents[index];

            // reached root
            if (parent == -1)
                return;

            // ensure all writes are visible and claim parent slot
#if defined(__HIP_PLATFORM_AMD__)
            int finished = __hip_atomic_fetch_add(&child_count[parent], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
            __threadfence();

            int finished = atomicAdd(&child_count[parent], 1);
#endif

            // if we have are the last thread (such that the parent node is now complete)
            // then update its bounds and move onto the next parent in the hierarchy
            if (finished == 1) {
#if defined(__HIP_PLATFORM_AMD__)
                __hip_atomic_store(&child_count[parent], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
                BVHPackedNodeHalf& parent_lower = node_lowers[parent];
                BVHPackedNodeHalf& parent_upper = node_uppers[parent];
                if (parent_lower.b)
                // a packed leaf node can still be a parent in LBVH, we need to recompute its bounds
                // since we've lost its left and right child node index in the muting process
                {
                    int parent_parent = parents[parent];
                    ;
                    // only need to compute bound when this is a valid leaf node
                    bool true_leaf = true;

                    if (parent_parent != -1) {
                        true_leaf = !node_lowers[parent_parent].b;
                    }

                    if (true_leaf) {
                        SolidAngleProps node_solid_angle_props;
                        const int start = parent_lower.i;
                        const int end = parent_upper.i;
                        // loops through primitives in the leaf
                        for (int primitive_counter = start; primitive_counter < end; primitive_counter++) {
                            int primitive_index = primitive_indices[primitive_counter];
                            if (primitive_counter == start) {
                                precompute_triangle_solid_angle_props(
                                    points[indices[primitive_index * 3 + 0]], points[indices[primitive_index * 3 + 1]],
                                    points[indices[primitive_index * 3 + 2]], node_solid_angle_props
                                );
                            } else {
                                SolidAngleProps triangle_solid_angle_props;
                                precompute_triangle_solid_angle_props(
                                    points[indices[primitive_index * 3 + 0]], points[indices[primitive_index * 3 + 1]],
                                    points[indices[primitive_index * 3 + 2]], triangle_solid_angle_props
                                );
                                node_solid_angle_props = combine_precomputed_solid_angle_props(
                                    &node_solid_angle_props, &triangle_solid_angle_props
                                );
                            }
                        }

                        (vec3&)parent_lower = node_solid_angle_props.box.lower;
                        (vec3&)parent_upper = node_solid_angle_props.box.upper;
                        solid_angle_props[parent] = node_solid_angle_props;
                    }
                } else {
                    // printf("Compute non-leaf at %d\n", index);
                    const int left_child = node_lowers[parent].i;
                    const int right_child = node_uppers[parent].i;

                    vec3 left_lower = (vec3&)(node_lowers[left_child]);
                    vec3 left_upper = (vec3&)(node_uppers[left_child]);
                    vec3 right_lower = (vec3&)(node_lowers[right_child]);
                    vec3 right_upper = (vec3&)(node_uppers[right_child]);

                    // union of child bounds
                    vec3 lower = min(left_lower, right_lower);
                    vec3 upper = max(left_upper, right_upper);

                    // write new BVH nodes
                    (vec3&)parent_lower = lower;
                    (vec3&)parent_upper = upper;

                    // combine
                    SolidAngleProps* left_child_data = &solid_angle_props[left_child];
                    SolidAngleProps* right_child_data
                        = (left_child != right_child) ? &solid_angle_props[right_child] : NULL;

                    combine_precomputed_solid_angle_props(solid_angle_props[parent], left_child_data, right_child_data);
                }
                // move onto processing the parent
                index = parent;
            } else {
                // parent not ready (we are the first child), terminate thread
                break;
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Refit of the nodes at one depth, deepest level first, giving bvh_refit_with_solid_angle_kernel's results: a leaf or
// packed leaf takes its triangles' solid angle data unless its parent is a packed leaf; an internal node combines its
// children's.
__global__ void refit_tree_with_solid_angle_at_depth(
    int num_nodes,
    int depth,
    const int* __restrict__ depths,
    const int* __restrict__ parents,
    BVHPackedNodeHalf* __restrict__ node_lowers,
    BVHPackedNodeHalf* __restrict__ node_uppers,
    const vec3* points,
    const int* indices,
    const int* primitive_indices,
    SolidAngleProps* solid_angle_props
)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= num_nodes || depths[index] != depth)
        return;

    BVHPackedNodeHalf& lower = node_lowers[index];
    BVHPackedNodeHalf& upper = node_uppers[index];
    if (lower.b) {
        const int parent = parents[index];
        if (parent != -1 && node_lowers[parent].b)
            return;

        SolidAngleProps node_solid_angle_props;
        const int start = lower.i;
        const int end = upper.i;
        for (int primitive_counter = start; primitive_counter < end; primitive_counter++) {
            int primitive_index = primitive_indices[primitive_counter];
            if (primitive_counter == start) {
                precompute_triangle_solid_angle_props(
                    points[indices[primitive_index * 3 + 0]], points[indices[primitive_index * 3 + 1]],
                    points[indices[primitive_index * 3 + 2]], node_solid_angle_props
                );
            } else {
                SolidAngleProps triangle_solid_angle_props;
                precompute_triangle_solid_angle_props(
                    points[indices[primitive_index * 3 + 0]], points[indices[primitive_index * 3 + 1]],
                    points[indices[primitive_index * 3 + 2]], triangle_solid_angle_props
                );
                node_solid_angle_props
                    = combine_precomputed_solid_angle_props(&node_solid_angle_props, &triangle_solid_angle_props);
            }
        }

        (vec3&)lower = node_solid_angle_props.box.lower;
        (vec3&)upper = node_solid_angle_props.box.upper;
        solid_angle_props[index] = node_solid_angle_props;
    } else {
        const int left_child = lower.i;
        const int right_child = upper.i;
        (vec3&)lower = min((vec3&)node_lowers[left_child], (vec3&)node_lowers[right_child]);
        (vec3&)upper = max((vec3&)node_uppers[left_child], (vec3&)node_uppers[right_child]);

        SolidAngleProps* left_child_data = &solid_angle_props[left_child];
        SolidAngleProps* right_child_data = (left_child != right_child) ? &solid_angle_props[right_child] : NULL;
        combine_precomputed_solid_angle_props(solid_angle_props[index], left_child_data, right_child_data);
    }
}
#endif

void bvh_refit_with_solid_angle_device(BVH& bvh, Mesh& mesh)
{
    ContextGuard guard(bvh.context);

#if defined(__HIP_PLATFORM_AMD__)
    // as in bvh_refit_device: one depth level at a time on large trees, where the walk's __threadfence() dominates;
    // the heavier solid angle work moves the break-even to about 65k triangles (LBVH trees count every item as a leaf)
    if (bvh.num_items >= 65536 && bvh_use_depth_refit(bvh)) {
        for (int depth = bvh_refit_max_depth(bvh); depth >= 1; depth--) {
            wp_launch_device(
                WP_CURRENT_CONTEXT, refit_tree_with_solid_angle_at_depth, bvh.max_nodes,
                (bvh.max_nodes, depth, bvh.node_counts, bvh.node_parents, bvh.node_lowers, bvh.node_uppers, mesh.points,
                 mesh.indices, bvh.primitive_indices, mesh.solid_angle_props)
            );
        }
        return;
    }
#endif
    // clear child counters
    wp_memset_device(WP_CURRENT_CONTEXT, bvh.node_counts, 0, sizeof(int) * bvh.max_nodes);
    wp_launch_device(
        WP_CURRENT_CONTEXT, bvh_refit_with_solid_angle_kernel, bvh.num_leaf_nodes,
        (bvh.num_leaf_nodes, bvh.node_parents, bvh.node_counts, bvh.node_lowers, bvh.node_uppers, mesh.points,
         mesh.indices, bvh.primitive_indices, mesh.solid_angle_props)
    );
}

}  // namespace wp


static void wp_mesh_free_device_allocations(wp::Mesh& mesh, wp::Mesh* mesh_device)
{
    if (mesh.lowers) {
        wp_free_device(WP_CURRENT_CONTEXT, mesh.lowers);
        mesh.lowers = nullptr;
    }
    if (mesh.uppers) {
        wp_free_device(WP_CURRENT_CONTEXT, mesh.uppers);
        mesh.uppers = nullptr;
    }
    if (mesh.solid_angle_props) {
        wp_free_device(WP_CURRENT_CONTEXT, mesh.solid_angle_props);
        mesh.solid_angle_props = nullptr;
    }
    if (mesh_device) {
        wp_free_device(WP_CURRENT_CONTEXT, mesh_device);
    }
}

uint64_t wp_mesh_create_device(
    void* context,
    wp::array_t<wp::vec3> points,
    wp::array_t<wp::vec3> velocities,
    wp::array_t<int> indices,
    int num_points,
    int num_tris,
    int support_winding_number,
    int constructor_type,
    int* groups,
    int bvh_leaf_size
)
{
    WP_CHECK_DEVICE_WORK(context, 0);
    ContextGuard guard(context);

    wp::Mesh mesh(points, velocities, indices, num_points, num_tris);
    const bool use_cubql = (constructor_type == BVH_CONSTRUCTOR_CUBQL);

    mesh.context = context ? context : wp_cuda_context_get_current();

    // create lower upper arrays expected by GPU BVH builder
    mesh.lowers = (wp::vec3*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(wp::vec3) * num_tris, "(native:mesh)");
    mesh.uppers = (wp::vec3*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(wp::vec3) * num_tris, "(native:mesh)");

    if (support_winding_number && !use_cubql) {
        int num_bvh_nodes = 2 * num_tris;
        mesh.solid_angle_props = (wp::SolidAngleProps*)wp_alloc_device(
            WP_CURRENT_CONTEXT, sizeof(wp::SolidAngleProps) * num_bvh_nodes, "(native:mesh)"
        );
    }

#if defined(__HIP_PLATFORM_AMD__)
    wp::MeshDeviceBlock host_block {};
    host_block.mesh = mesh;
    host_block.refit_block_counter = 0;
    host_block.refit_edge_accum = 0.0f;
    wp::MeshDeviceBlock* block_device = (wp::MeshDeviceBlock*)wp_alloc_device(
        WP_CURRENT_CONTEXT, sizeof(wp::MeshDeviceBlock), "(native:mesh)"
    );
    wp_memcpy_h2d(WP_CURRENT_CONTEXT, block_device, &host_block, sizeof(wp::MeshDeviceBlock));
    wp::Mesh* mesh_device = &block_device->mesh;
#else
    wp::Mesh* mesh_device = (wp::Mesh*)wp_alloc_device(WP_CURRENT_CONTEXT, sizeof(wp::Mesh), "(native:mesh)");
    wp_memcpy_h2d(WP_CURRENT_CONTEXT, mesh_device, &mesh, sizeof(wp::Mesh));
#endif

    // save descriptor
    uint64_t mesh_id = (uint64_t)mesh_device;

    // Compute triangle bounds and average edge length in a single fused kernel
    // (average_edge_length is used by mesh_query_point_sign_normal() for welding epsilon).
    if (mesh.num_tris > 0) {
        if (mesh.num_tris > 256) {
            wp_memset_device(WP_CURRENT_CONTEXT, &mesh_device->average_edge_length, 0, sizeof(float));
        }
        wp_launch_device(
            WP_CURRENT_CONTEXT, wp::compute_triangle_bounds_and_average_edge_length, mesh.num_tris,
            (mesh.num_tris, mesh.points, mesh.indices, mesh.lowers, mesh.uppers, mesh_device)
        );
    }
#ifndef WP_DISABLE_CUBQL
    if (use_cubql) {
        wp::cubql_bvh_create_device(mesh.context, mesh.lowers, mesh.uppers, num_tris, bvh_leaf_size, mesh.bvh);
        if ((!mesh.bvh.node_lowers || !mesh.bvh.primitive_indices) && num_tris > 0) {
            wp::cubql_bvh_destroy_device(mesh.bvh);
            wp_mesh_free_device_allocations(mesh, mesh_device);
            return 0;
        }
#if defined(__HIP_PLATFORM_AMD__)
        if (mesh.bvh.node_counts && mesh.bvh.max_nodes > 0) {
            wp_memset_device(WP_CURRENT_CONTEXT, mesh.bvh.node_counts, 0, sizeof(int) * mesh.bvh.max_nodes);
        }
#endif
        wp_memcpy_h2d(WP_CURRENT_CONTEXT, &(mesh_device->bvh), &mesh.bvh, sizeof(wp::BVH));
    } else
#else
    if (use_cubql) {
        wp::set_error_string("Warp error: cuBQL support disabled (WP_DISABLE_CUBQL)");
        wp_mesh_free_device_allocations(mesh, mesh_device);
        return 0;
    }
#endif
    {
        wp::bvh_create_device(
            mesh.context, mesh.lowers, mesh.uppers, num_tris, constructor_type, groups, bvh_leaf_size, mesh.bvh
        );
        // we need to overwrite mesh.bvh because it is not initialized when we construct it on device
        wp_memcpy_h2d(WP_CURRENT_CONTEXT, &(mesh_device->bvh), &mesh.bvh, sizeof(wp::BVH));
    }

    mesh_add_descriptor(mesh_id, mesh);

    if (support_winding_number && !use_cubql)
        wp_mesh_refit_device(mesh_id);

    return mesh_id;
}

void wp_mesh_destroy_device(uint64_t id)
{
    wp::Mesh mesh;
    if (wp::mesh_get_descriptor(id, mesh)) {
        ContextGuard guard(mesh.context);

        wp::bvh_destroy_device(mesh.bvh);

        wp_free_device(WP_CURRENT_CONTEXT, mesh.lowers);
        wp_free_device(WP_CURRENT_CONTEXT, mesh.uppers);
        wp_free_device(WP_CURRENT_CONTEXT, (wp::Mesh*)id);

        if (mesh.solid_angle_props) {
            wp_free_device(WP_CURRENT_CONTEXT, mesh.solid_angle_props);
        }
        wp::mesh_rem_descriptor(id);
    }
}

void mesh_update_stats(uint64_t id) { }

int wp_mesh_refit_device(uint64_t id)
{
    // recompute triangle bounds
    wp::Mesh m;
    if (mesh_get_descriptor(id, m)) {
        ContextGuard guard(m.context);

#if defined(__HIP_PLATFORM_AMD__)
        if (!m.solid_angle_props && m.num_tris > 0 && m.bvh.node_lowers && m.bvh.node_uppers && m.bvh.node_parents
            && m.bvh.node_counts && m.bvh.primitive_indices && m.bvh.num_leaf_nodes > 0
            && !wp::bvh_use_depth_refit(m.bvh)) {
            wp::MeshDeviceBlock* block_device = (wp::MeshDeviceBlock*)id;
            wp::Mesh* mesh_device = &block_device->mesh;
            const bool has_muted_leaves = (m.bvh.constructor_type == BVH_CONSTRUCTOR_LBVH);
            if (has_muted_leaves) {
                wp_launch_device(
                    WP_CURRENT_CONTEXT, wp::mesh_refit_bvh_kernel<true>, m.bvh.num_leaf_nodes,
                    (m.bvh.num_leaf_nodes, m.num_tris, m.bvh.node_parents, m.bvh.node_counts, m.bvh.primitive_indices,
                     m.bvh.node_lowers, m.bvh.node_uppers, m.points, m.indices, m.lowers, m.uppers, mesh_device,
                     &block_device->refit_block_counter, &block_device->refit_edge_accum)
                );
            } else {
                wp_launch_device(
                    WP_CURRENT_CONTEXT, wp::mesh_refit_bvh_kernel<false>, m.bvh.num_leaf_nodes,
                    (m.bvh.num_leaf_nodes, m.num_tris, m.bvh.node_parents, m.bvh.node_counts, m.bvh.primitive_indices,
                     m.bvh.node_lowers, m.bvh.node_uppers, m.points, m.indices, m.lowers, m.uppers, mesh_device,
                     &block_device->refit_block_counter, &block_device->refit_edge_accum)
                );
            }
            return 1;
        }
#endif

        // Recompute triangle bounds and average edge length in a single fused kernel
        // (eliminates separate edge-length pass, hipCUB scan, and average kernel).
        if (m.num_tris > 0) {
            wp::Mesh* mesh_device = (wp::Mesh*)id;
            if (m.num_tris > 256) {
                wp_memset_device(WP_CURRENT_CONTEXT, &mesh_device->average_edge_length, 0, sizeof(float));
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, wp::compute_triangle_bounds_and_average_edge_length, m.num_tris,
                (m.num_tris, m.points, m.indices, m.lowers, m.uppers, mesh_device)
            );
        }

        if (m.solid_angle_props) {
            // update solid angle data
            bvh_refit_with_solid_angle_device(m.bvh, m);
        } else {
            wp::bvh_refit_device(m.bvh);
        }
        return 1;
    }

    wp::set_error_string("Warp error: invalid mesh id");
    return 0;
}

int wp_mesh_set_points_device(uint64_t id, wp::array_t<wp::vec3> points)
{
    wp::Mesh m;
    if (mesh_get_descriptor(id, m)) {
        if (points.ndim != 1 || points.shape[0] != m.points.shape[0]) {
            wp::set_error_string(
                "Warp error: new points input for wp_mesh_set_points_device does not match the original points shape"
            );
            return 0;
        }

        m.points = points;

        wp::Mesh* mesh_device = (wp::Mesh*)id;
        wp_memcpy_h2d(WP_CURRENT_CONTEXT, mesh_device, &m, sizeof(wp::Mesh));

        // update the cpu copy as well
        mesh_set_descriptor(id, m);

        return wp_mesh_refit_device(id);
    } else {
        wp::set_error_string("Warp error: invalid mesh id");
        return 0;
    }
}

void wp_mesh_set_velocities_device(uint64_t id, wp::array_t<wp::vec3> velocities)
{
    wp::Mesh m;
    if (mesh_get_descriptor(id, m)) {
        if (velocities.ndim != 1 || velocities.shape[0] != m.velocities.shape[0]) {
            wp::set_error_string(
                "Warp error: new velocities input for wp_mesh_set_velocities_device does not match the original "
                "velocities shape"
            );
            return;
        }

        m.velocities = velocities;

        wp::Mesh* mesh_device = (wp::Mesh*)id;
        wp_memcpy_h2d(WP_CURRENT_CONTEXT, mesh_device, &m, sizeof(wp::Mesh));
        mesh_set_descriptor(id, m);
    } else {
        wp::set_error_string("Warp error: invalid mesh id");
        return;
    }
}
