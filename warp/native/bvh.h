// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "builtin.h"

#include "intersect.h"

// Scratch-backed traversal stacks: the slab comes from caller-bound scratch
// (bvh_bind_scratch_stacks) and is strided by the runtime block size.
// Requires BVH_SHARED_STACK.
#ifndef BVH_SCRATCH_STACK
#define BVH_SCRATCH_STACK 0
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define BVH_SHARED_STACK 1
#else
#define BVH_SHARED_STACK 0
#endif

#if BVH_SCRATCH_STACK && !BVH_SHARED_STACK
#error "BVH_SCRATCH_STACK requires BVH_SHARED_STACK"
#endif

#define SAH_NUM_BUCKETS (16)
#define USE_LOAD4
#define BVH_QUERY_STACK_SIZE (32)


#define BVH_CONSTRUCTOR_SAH (0)
#define BVH_CONSTRUCTOR_MEDIAN (1)
#define BVH_CONSTRUCTOR_LBVH (2)
#define BVH_CONSTRUCTOR_CUBQL (-1)

#ifndef WP_BVH_BLOCK_DIM
#define WP_BVH_BLOCK_DIM 256
#endif

namespace wp {

// std_min() / std_max() follow C++ std::min() / std::max() semantics: first-argument wins on tie and on unordered
// comparison. Faster than wp::min / wp::max when inputs are known to be finite (BVH/mesh builders, refit loops, AABB
// queries on real geometry).
template <typename T> CUDA_CALLABLE inline T std_min(T a, T b) { return (b < a) ? b : a; }
template <typename T> CUDA_CALLABLE inline T std_max(T a, T b) { return (b > a) ? b : a; }

template <unsigned Length, typename Type>
CUDA_CALLABLE inline vec_t<Length, Type> std_min(const vec_t<Length, Type>& a, const vec_t<Length, Type>& b)
{
    vec_t<Length, Type> ret;
    for (unsigned i = 0; i < Length; ++i) {
        ret[i] = std_min(a[i], b[i]);
    }
    return ret;
}

template <unsigned Length, typename Type>
CUDA_CALLABLE inline vec_t<Length, Type> std_max(const vec_t<Length, Type>& a, const vec_t<Length, Type>& b)
{
    vec_t<Length, Type> ret;
    for (unsigned i = 0; i < Length; ++i) {
        ret[i] = std_max(a[i], b[i]);
    }
    return ret;
}

struct bounds3 {
    CUDA_CALLABLE inline bounds3()
        : lower(FLT_MAX)
        , upper(-FLT_MAX)
    {
    }

    CUDA_CALLABLE inline bounds3(const vec3& lower, const vec3& upper)
        : lower(lower)
        , upper(upper)
    {
    }

    CUDA_CALLABLE inline vec3 center() const { return 0.5f * (lower + upper); }
    CUDA_CALLABLE inline vec3 edges() const { return upper - lower; }

    CUDA_CALLABLE inline void expand(float r)
    {
        lower -= vec3(r);
        upper += vec3(r);
    }

    CUDA_CALLABLE inline void expand(const vec3& r)
    {
        lower -= r;
        upper += r;
    }

    CUDA_CALLABLE inline bool empty() const
    {
        return lower[0] >= upper[0] || lower[1] >= upper[1] || lower[2] >= upper[2];
    }

    CUDA_CALLABLE inline bool overlaps(const vec3& p) const
    {
        if (p[0] < lower[0] || p[1] < lower[1] || p[2] < lower[2] || p[0] > upper[0] || p[1] > upper[1]
            || p[2] > upper[2]) {
            return false;
        } else {
            return true;
        }
    }

    CUDA_CALLABLE inline bool overlaps(const bounds3& b) const
    {
        if (lower[0] > b.upper[0] || lower[1] > b.upper[1] || lower[2] > b.upper[2] || upper[0] < b.lower[0]
            || upper[1] < b.lower[1] || upper[2] < b.lower[2]) {
            return false;
        } else {
            return true;
        }
    }

    CUDA_CALLABLE inline bool overlaps(const vec3& b_lower, const vec3& b_upper) const
    {
        if (lower[0] > b_upper[0] || lower[1] > b_upper[1] || lower[2] > b_upper[2] || upper[0] < b_lower[0]
            || upper[1] < b_lower[1] || upper[2] < b_lower[2]) {
            return false;
        } else {
            return true;
        }
    }

    CUDA_CALLABLE inline void add_point(const vec3& p)
    {
        lower = std_min(lower, p);
        upper = std_max(upper, p);
    }

    CUDA_CALLABLE inline void add_bounds(const vec3& lower_other, const vec3& upper_other)
    {
        // lower_other will only impact the lower of the new bounds
        // upper_other will only impact the upper of the new bounds
        // this costs only half of the computation of adding lower_other and upper_other separately
        lower = std_min(lower, lower_other);
        upper = std_max(upper, upper_other);
    }

    CUDA_CALLABLE inline float area() const
    {
        vec3 e = upper - lower;
        return 2.0f * (e[0] * e[1] + e[0] * e[2] + e[1] * e[2]);
    }

    vec3 lower;
    vec3 upper;
};

CUDA_CALLABLE inline bounds3 bounds_union(const bounds3& a, const vec3& b)
{
    return bounds3(std_min(a.lower, b), std_max(a.upper, b));
}

CUDA_CALLABLE inline bounds3 bounds_union(const bounds3& a, const bounds3& b)
{
    return bounds3(std_min(a.lower, b.lower), std_max(a.upper, b.upper));
}

CUDA_CALLABLE inline bounds3 bounds_intersection(const bounds3& a, const bounds3& b)
{
    return bounds3(std_max(a.lower, b.lower), std_min(a.upper, b.upper));
}

struct BVHPackedNodeHalf {
    float x;
    float y;
    float z;
    // For non-leaf nodes:
    // - 'lower.i' represents the index of the left child node.
    // - 'upper.i' represents the index of the right child node.
    //
    // For leaf nodes:
    // - 'lower.i' indicates the start index of the primitives in 'primitive_indices'.
    // - 'upper.i' indicates the index just after the last primitive in 'primitive_indices'
    unsigned int i : 31;
    unsigned int b : 1;
};

struct BVH {
    BVHPackedNodeHalf* WP_RESTRICT node_lowers;
    BVHPackedNodeHalf* WP_RESTRICT node_uppers;

    // used for fast refits
    int* WP_RESTRICT node_parents;
    int* WP_RESTRICT node_counts;
    // reordered primitive indices corresponds to the ordering of leaf nodes
    int* WP_RESTRICT primitive_indices;

    int max_depth;
    int max_nodes;
    int num_nodes;
    // since we use packed leaf nodes, the number of them is no longer the number of items, but variable
    int num_leaf_nodes;

    // pointer (CPU or GPU) to a single integer index in node_lowers, node_uppers
    // representing the root of the tree, this is not always the first node
    // for bottom-up builders
    int* WP_RESTRICT root;

    // item bounds are not owned by the BVH but by the caller
    vec3* WP_RESTRICT item_lowers;
    vec3* WP_RESTRICT item_uppers;
    int* WP_RESTRICT item_groups;
    int num_items;
    int leaf_size;
    int constructor_type;

    // cuda context
    void* context;
};


CUDA_CALLABLE inline BVHPackedNodeHalf make_node(const vec3& bound, int child, bool leaf)
{
    BVHPackedNodeHalf n;
    n.x = bound[0];
    n.y = bound[1];
    n.z = bound[2];
    n.i = (unsigned int)child;
    n.b = (unsigned int)(leaf ? 1 : 0);

    return n;
}

// variation of make_node through volatile pointers used in build_hierarchy
CUDA_CALLABLE inline void make_node(volatile BVHPackedNodeHalf* n, const vec3& bound, int child, bool leaf)
{
    n->x = bound[0];
    n->y = bound[1];
    n->z = bound[2];
    n->i = (unsigned int)child;
    n->b = (unsigned int)(leaf ? 1 : 0);
}

// These load helpers are CUDA_CALLABLE (__host__ __device__) rather than split
// into separate __device__/host overloads via #ifdef __CUDA_ARCH__. HIP/clang
// parses __global__ kernel bodies during the host pass too (where
// __HIP_DEVICE_COMPILE__ is undefined), so a device-only overload would be
// invisible there and calls from kernels would fail to compile. A single
// host+device function with an internal device/host branch compiles cleanly
// under both nvcc and hipRTC.
#if defined(__HIP_DEVICE_COMPILE__)
#define WP_GLOBAL_AS __attribute__((address_space(1)))
#else
#define WP_GLOBAL_AS
#endif

CUDA_CALLABLE inline wp::BVHPackedNodeHalf bvh_load_node(const wp::BVHPackedNodeHalf* nodes, int index)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(USE_LOAD4)
    const float4 WP_GLOBAL_AS* p = reinterpret_cast<const float4 WP_GLOBAL_AS*>(
        reinterpret_cast<uint64_t>(nodes) + static_cast<uint64_t>(index) * sizeof(float4)
    );
    float4 f4 = *p;
    return (const wp::BVHPackedNodeHalf&)f4;
#elif defined(__CUDA_ARCH__) && defined(USE_LOAD4)
    float4 f4 = __ldg(reinterpret_cast<const float4*>(nodes) + index);
    return (const wp::BVHPackedNodeHalf&)f4;
#else
    return nodes[index];
#endif
}

// read-only loads for the remaining BVH/mesh query inputs (primitive indices,
// item bounds, mesh vertex indices); plain pointer dereferences compile to
// generic loads because the arrays are reached through a descriptor pointer,
// whereas __ldg uses the read-only data path. AABB queries also load the
// candidate bounds into locals up front so the short-circuit overlap test
// compiles to a single predicate chain instead of a branch per component;
// the eager loads stay gated to the AABB instantiations because the extra
// live registers measurably hurt the heavier sphere/capsule instantiations
CUDA_CALLABLE inline uint32_t bvh_load_node_meta(const wp::BVHPackedNodeHalf* nodes, int index)
{
    static_assert(sizeof(wp::BVHPackedNodeHalf) == 16, "BVHPackedNodeHalf must be 16 bytes");
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t WP_GLOBAL_AS* p = reinterpret_cast<const uint32_t WP_GLOBAL_AS*>(
        reinterpret_cast<uint64_t>(nodes) + static_cast<uint64_t>(index) * sizeof(wp::BVHPackedNodeHalf) + 12u
    );
    return *p;
#elif defined(__CUDA_ARCH__)
    return __ldg(reinterpret_cast<const uint32_t*>(nodes + index) + 3);
#else
    return *(reinterpret_cast<const uint32_t*>(nodes + index) + 3);
#endif
}

CUDA_CALLABLE inline int bvh_load_int(const int* data, int index)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const int WP_GLOBAL_AS* p = reinterpret_cast<const int WP_GLOBAL_AS*>(
        reinterpret_cast<uint64_t>(data) + static_cast<uint64_t>(index) * sizeof(int)
    );
    return *p;
#elif defined(__CUDA_ARCH__)
    return __ldg(data + index);
#else
    return data[index];
#endif
}

CUDA_CALLABLE inline vec3 bvh_load_vec3(const vec3* data, int index)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const float WP_GLOBAL_AS* p = reinterpret_cast<const float WP_GLOBAL_AS*>(
        reinterpret_cast<uint64_t>(data) + static_cast<uint64_t>(index) * sizeof(vec3)
    );
    return vec3(p[0], p[1], p[2]);
#elif defined(__CUDA_ARCH__)
    const float* p = reinterpret_cast<const float*>(data + index);
    return vec3(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2));
#else
    return data[index];
#endif
}

CUDA_CALLABLE inline int clz(int x)
{
    int n;
    if (x == 0)
        return 32;
    for (n = 0; ((x & 0x80000000) == 0); n++, x <<= 1)
        ;
    return n;
}

CUDA_CALLABLE inline uint32_t part1by2(uint32_t n)
{
    n = (n ^ (n << 16)) & 0xff0000ff;
    n = (n ^ (n << 8)) & 0x0300f00f;
    n = (n ^ (n << 4)) & 0x030c30c3;
    n = (n ^ (n << 2)) & 0x09249249;

    return n;
}

// Takes values in the range [0, 1] and assigns an index based Morton codes of length 3*lwp2(dim) bits
template <int dim> CUDA_CALLABLE inline uint32_t morton3(float x, float y, float z)
{
    uint32_t ux = clamp(int(x * dim), 0, dim - 1);
    uint32_t uy = clamp(int(y * dim), 0, dim - 1);
    uint32_t uz = clamp(int(z * dim), 0, dim - 1);

    return (part1by2(uz) << 2) | (part1by2(uy) << 1) | part1by2(ux);
}

// making the class accessible from python

CUDA_CALLABLE inline const BVH WP_GLOBAL_AS* bvh_get_ptr(uint64_t id)
{
    return reinterpret_cast<const BVH WP_GLOBAL_AS*>(id);
}

CUDA_CALLABLE inline BVH bvh_get(uint64_t id) { return *bvh_get_ptr(id); }

CUDA_CALLABLE inline int bvh_get_num_bounds(uint64_t id)
{
    BVH bvh = bvh_get(id);
    return bvh.num_items;
}

CUDA_CALLABLE inline int get_leaf_group(const BVH& bvh, int leaf)
{
    if (!bvh.item_groups)
        return 0;
    return bvh.item_groups[bvh.primitive_indices[bvh.node_lowers[leaf].i]];
}

CUDA_CALLABLE inline int lower_bound_group(const BVH& bvh, int group)
{
    int lo = 0;
    int hi = bvh.num_leaf_nodes;

    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (get_leaf_group(bvh, mid) < group) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if (lo == bvh.num_leaf_nodes || (get_leaf_group(bvh, lo)) != group)
        return -1;

    return lo;
}

CUDA_CALLABLE inline int upper_bound_group(const BVH& bvh, int group)
{
    int lo = 0;
    int hi = bvh.num_leaf_nodes;

    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (get_leaf_group(bvh, mid) <= group) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    return lo;
}

CUDA_CALLABLE inline uint64_t bvh_query_node_pack(const BVHPackedNodeHalf& lower, const BVHPackedNodeHalf& upper)
{
    return (uint64_t(lower.b) << 62) | (uint64_t(upper.i) << 31) | uint64_t(lower.i);
}

CUDA_CALLABLE inline uint64_t bvh_query_node_load(const BVH& bvh, int node_index)
{
    const BVHPackedNodeHalf lower = bvh_load_node(bvh.node_lowers, node_index);
    const BVHPackedNodeHalf upper = bvh_load_node(bvh.node_uppers, node_index);
    return bvh_query_node_pack(lower, upper);
}

CUDA_CALLABLE inline bool bvh_query_node_is_leaf(uint64_t node) { return (node >> 62) != 0; }

CUDA_CALLABLE inline int bvh_query_node_lower_payload(uint64_t node) { return int(node & 0x7fffffffu); }

CUDA_CALLABLE inline int bvh_query_node_upper_payload(uint64_t node) { return int((node >> 31) & 0x7fffffffu); }

CUDA_CALLABLE inline int lca(int node_a, int node_b, const int* parent)
{
    int da = 0, db = 0;
    for (int t = node_a; t != -1; t = parent[t])
        ++da;
    for (int t = node_b; t != -1; t = parent[t])
        ++db;

    if (da > db) {
        int diff = da - db;
        while (diff-- && node_a != -1)
            node_a = parent[node_a];
    } else if (db > da) {
        int diff = db - da;
        while (diff-- && node_b != -1)
            node_b = parent[node_b];
    }

    while (node_a != node_b) {
        if (node_a == -1 || node_b == -1)
            return -1;
        node_a = parent[node_a];
        node_b = parent[node_b];
    }
    return node_a;  // either the LCA or -1
}

// this function requires all the leaf nodes to be stored as the first bvh.num_leaf_nodes nodes
// and sorted by their group ids
CUDA_CALLABLE inline int bvh_get_group_root(uint64_t id, int group_id)
{
    BVH bvh = bvh_get(id);
    // locate first leaf of the current group
    const int first = lower_bound_group(bvh, group_id);
    if (first < 0)
        return -1;

    // find the first leaf with a greater group id to locate the last leaf of the current group
    const int last = upper_bound_group(bvh, group_id) - 1;

    return lca(first, last, bvh.node_parents);
}

// Scalar HIP launches with small blocks can be promoted to a full wave.
// The LDS allocation and its depth stride must cover every launched lane.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && WP_TILE_BLOCK_DIM < 32
static constexpr int bvh_stack_width = 32;
#else
static constexpr int bvh_stack_width = WP_TILE_BLOCK_DIM;
#endif

// represents a strided stack in shared memory
// so each level of the stack is stored contiguously
// across the block
struct bvh_stack_t {
#if BVH_SCRATCH_STACK
    int stride;
    CUDA_CALLABLE inline int operator[](int depth) const { return ptr[depth * stride]; }
    CUDA_CALLABLE inline int& operator[](int depth) { return ptr[depth * stride]; }
#else
    CUDA_CALLABLE inline int operator[](int depth) const { return ptr[depth * bvh_stack_width]; }
    CUDA_CALLABLE inline int& operator[](int depth) { return ptr[depth * bvh_stack_width]; }
#endif

    int* WP_RESTRICT ptr;
};

#if BVH_SCRATCH_STACK
// Per-thread traversal stacks served from caller-provided scratch instead of
// static shared memory. The caller (a foreign-function wrapper) binds one slab
// for BVH queries and one for mesh queries before any query runs, each
// BVH_QUERY_STACK_SIZE * sizeof(int) * <max block size> bytes; every thread
// uses its own column, strided by the block size. Passing nullptr for a
// family leaves its current binding in place. Every thread performs the bind
// itself; no barrier is used (thread-scope callers may not synchronize).
CUDA_CALLABLE inline int*& bvh_scratch_stack_slab()
{
    __shared__ int* slab;
    return slab;
}

CUDA_CALLABLE inline int*& mesh_scratch_stack_slab()
{
    __shared__ int* slab;
    return slab;
}

CUDA_CALLABLE inline void bvh_bind_scratch_stacks(void* bvh_base, void* mesh_base)
{
    if (bvh_base)
        bvh_scratch_stack_slab() = static_cast<int*>(bvh_base);
    if (mesh_base)
        mesh_scratch_stack_slab() = static_cast<int*>(mesh_base);
}

CUDA_CALLABLE inline int bvh_scratch_stack_stride()
{
    return static_cast<int>(blockDim.x) * static_cast<int>(blockDim.y) * static_cast<int>(blockDim.z);
}
#endif

// Query kind, used two ways: as the compile-time tag instantiating bvh_query_test and
// bvh_query_next_impl (selected at Warp codegen time via the distinct Python types
// _BvhQueryAabb / _BvhQueryRay / _BvhQueryCapsule / _BvhQuerySphere), and stored in
// bvh_query_t::kind for the code paths shared across kinds at runtime
// (bvh_query_next_dynamic and the CPU tiled fallback in tile_bvh.h).
enum class BvhQueryKind : uint8_t { AABB = 0, RAY = 1, CAPSULE = 2, SPHERE = 3 };

// stores state required to traverse the BVH nodes that overlap with a query.
struct bvh_query_t {
    CUDA_CALLABLE bvh_query_t()
        : bvh_id(0)
        , stack()
        , count(0)
        , prim_cur(0)
        , prim_end(0)
        , input_lower()
        , input_upper()
        , bounds_nr(0)
        , last_query_valid(true)
        , kind(BvhQueryKind::AABB)
        , radius(0.0f)
        , radius_sq(0.0f)
    {
    }

    // Required for adjoint computations.
    CUDA_CALLABLE inline bvh_query_t& operator+=(const bvh_query_t& other) { return *this; }

    static constexpr int shared_depth = BVH_QUERY_STACK_SIZE;
    static constexpr bool use_shared_stack = (BVH_SHARED_STACK != 0);
    static constexpr bool has_full_bvh = false;
    static constexpr bool use_ray_packed_stack = false;

    uint64_t bvh_id;

    // BVH traversal stack:
#if BVH_SHARED_STACK
    bvh_stack_t stack;
#else
    int stack_top;
    int stack[BVH_QUERY_STACK_SIZE];
#endif

    int count;

    // primitive range of the packed leaf currently being enumerated;
    // when prim_cur < prim_end the query resumes mid-leaf on the next
    // bvh_query_next() call, without re-visiting the leaf node
    int prim_cur;
    int prim_end;

    // inputs
    wp::vec3 input_lower;  // start for ray
    wp::vec3 input_upper;  // dir for ray

    int bounds_nr;
    // Tracks whether the most recent bvh_query_next() / tile_bvh_query_next() call
    // produced a valid index. Seeded to true on construction so an initial
    // tile_query_valid() check (before any next() call) reports valid.
    bool last_query_valid;
    // Read only by the paths that serve every kind and therefore need a runtime
    // discriminant: bvh_query_next_dynamic (kind-erased queries) and the CPU tiled
    // fallback in tile_bvh.h. The codegen-selected per-kind iterators never read it.
    BvhQueryKind kind;
    // Minkowski-offset: sphere radius, or ray inflation radius (0 => plain ray / aabb).
    float radius;
    float radius_sq;  // pre-computed radius*radius for sphere/capsule node tests
};

// Local-stack variant (zero LDS, register top cache) used on gfx1201
// when a kernel already has other LDS pressure or block_dim > 64.
// Stores only the 8B BVH descriptor pointer (`bvh_id`, uniform scalar on GPU)
// instead of copying 40B-112B of BVH pointers into live registers across
// noinline device calls (e.g. mesh_query_ray_impl).
struct bvh_query_local_t {
    CUDA_CALLABLE bvh_query_local_t()
        : bvh_id(0)
        , ray_top_cnt(0)
        , count(0)
        , prim_cur(0)
        , prim_end(0)
        , input_lower()
        , input_upper()
        , bounds_nr(0)
        , last_query_valid(true)
        , kind(BvhQueryKind::AABB)
        , radius(0.0f)
        , radius_sq(0.0f)
    {
    }

    CUDA_CALLABLE inline bvh_query_local_t& operator+=(const bvh_query_local_t& other) { return *this; }

    static constexpr bool use_shared_stack = false;
    static constexpr bool has_full_bvh = false;
    static constexpr bool use_ray_packed_stack = true;

    uint64_t bvh_id;

    int stack_top;
    int stack[BVH_QUERY_STACK_SIZE];

    // Packed (node_meta, t) stack + 1-slot register top cache for RAY queries.
    // Separate fields from `stack` allow LLVM SROA to dead-eliminate the unused
    // stack arrays per statically-typed query kind.
    uint64_t ray_top0_node;
    float ray_top0_t;
    int ray_top_cnt;
    uint64_t ray_stack_nodes[BVH_QUERY_STACK_SIZE];
    float ray_stack_t[BVH_QUERY_STACK_SIZE];

    int count;
    int prim_cur;
    int prim_end;

    wp::vec3 input_lower;
    wp::vec3 input_upper;

    int bounds_nr;
    bool last_query_valid;
    BvhQueryKind kind;
    float radius;
    float radius_sq;
};

// Node/primitive overlap test, specialized per query kind at compile time: `if constexpr`
// discards the untaken branches, so each instantiation folds to a dispatch-free test.
// The ray variants also apply the max_dist predicate (closed endpoint for capsules,
// half-open for plain rays, matching the original behavior of each).
template <BvhQueryKind QUERY_KIND, typename QueryT>
CUDA_CALLABLE inline bool
bvh_query_test(const QueryT& query, const vec3& node_lower, const vec3& node_upper, const float& max_dist)
{
    if constexpr (QUERY_KIND == BvhQueryKind::SPHERE) {
        // exact sphere-AABB node test using pre-computed radius_sq
        return intersect_sphere_aabb(query.input_lower, query.radius_sq, node_lower, node_upper);
    } else if constexpr (QUERY_KIND == BvhQueryKind::CAPSULE) {
        // Capsule: inflate bounds by radius and use the robust slab test so axis-aligned
        // directions (rcp_dir = ±inf) correctly handle tangent slabs instead of 0*inf = NaN.
        // Closed endpoint: contact exactly at max_dist is kept.
        float t = FLT_MAX;
        bool hit = intersect_ray_aabb_robust(
            query.input_lower,
            vec3(1.0f / query.input_upper[0], 1.0f / query.input_upper[1], 1.0f / query.input_upper[2]),
            query.input_upper, node_lower - vec3(query.radius), node_upper + vec3(query.radius), t
        );
        return hit && !(t > max_dist);
    } else if constexpr (QUERY_KIND == BvhQueryKind::RAY) {
        // Plain ray: FMA slab test using precomputed neg_origin_rcp (input_lower) and rcp_dir (input_upper).
        float t = FLT_MAX;
        return intersect_ray_aabb_fma_max_t(query.input_upper, query.input_lower, node_lower, node_upper, max_dist, t);
    } else {
        return intersect_aabb_aabb(query.input_lower, query.input_upper, node_lower, node_upper);
    }
}


// Keep the first eight entries in LDS. The caller owns the overflow array
// so that copying the cursor never forces the entire array into scratch.
// External scratch slabs continue to supply all entries.
struct bvh_query_short_ray_t : bvh_query_t {
    static constexpr int shared_depth = BVH_SCRATCH_STACK ? BVH_QUERY_STACK_SIZE : 8;
    static constexpr int tail_size = BVH_SCRATCH_STACK ? 1 : BVH_QUERY_STACK_SIZE - shared_depth;
    int* tail = nullptr;
};

template <typename QueryT>
CUDA_CALLABLE inline void bvh_query_push(QueryT& query, int node_idx)
{
    if constexpr (QueryT::use_shared_stack) {
        if constexpr (QueryT::shared_depth < BVH_QUERY_STACK_SIZE) {
            if (query.count >= QueryT::shared_depth) {
                query.tail[query.count++ - QueryT::shared_depth] = node_idx;
                return;
            }
        }
        query.stack[query.count++] = node_idx;
    } else {
        if (query.count > 0) {
            query.stack[query.count - 1] = query.stack_top;
        }
        query.stack_top = node_idx;
        ++query.count;
    }
}

template <typename QueryT>
CUDA_CALLABLE inline int bvh_query_pop(QueryT& query)
{
    if constexpr (QueryT::use_shared_stack) {
        --query.count;
        if constexpr (QueryT::shared_depth < BVH_QUERY_STACK_SIZE) {
            if (query.count >= QueryT::shared_depth)
                return query.tail[query.count - QueryT::shared_depth];
        }
        return query.stack[query.count];
    } else {
        const int res = query.stack_top;
        --query.count;
        if (query.count > 0) {
            query.stack_top = query.stack[query.count - 1];
        }
        return res;
    }
}

template <typename QueryT>
CUDA_CALLABLE inline QueryT bvh_query_impl(uint64_t id, const vec3& lower, const vec3& upper, int root)
{
    // initialize empty
    QueryT query;

    if constexpr (QueryT::use_shared_stack) {
#if BVH_SHARED_STACK
        // threadIdx.x is only unique within a 1D block. Flatten the block coordinates
        // so external multidimensional launches still select one stack per thread.
        const int linear_thread_idx = static_cast<int>(threadIdx.x)
            + static_cast<int>(blockDim.x)
                * (static_cast<int>(threadIdx.y) + static_cast<int>(blockDim.y) * static_cast<int>(threadIdx.z));
#if BVH_SCRATCH_STACK
        query.stack.stride = bvh_scratch_stack_stride();
        query.stack.ptr = &bvh_scratch_stack_slab()[linear_thread_idx];
#else
        __shared__ int stack[QueryT::shared_depth * bvh_stack_width];
        query.stack.ptr = &stack[linear_thread_idx];
#endif
#endif
    }

    query.bounds_nr = -1;

    if constexpr (QueryT::has_full_bvh) {
        BVH bvh = bvh_get(id);
        query.bvh = bvh;
        const int root_idx = root == -1 ? bvh_load_int(bvh.root, 0) : root;
        if constexpr (QueryT::use_shared_stack) {
            query.stack[0] = root_idx;
        } else {
            query.stack_top = root_idx;
        }
    } else {
        query.bvh_id = id;
        const int root_idx = root == -1 ? bvh_load_int(bvh_get_ptr(id)->root, 0) : root;
        if constexpr (QueryT::use_shared_stack) {
            query.stack[0] = root_idx;
        } else {
            query.stack_top = root_idx;
        }
    }
    query.count = 1;
    query.input_lower = lower;
    query.input_upper = upper;

    return query;
}

CUDA_CALLABLE inline bvh_query_t bvh_query(uint64_t id, const vec3& lower, const vec3& upper, int root)
{
    return bvh_query_impl<bvh_query_t>(id, lower, upper, root);
}

template <typename QueryT>
CUDA_CALLABLE inline QueryT bvh_query_aabb_impl(uint64_t id, const vec3& lower, const vec3& upper, int root)
{
    QueryT query = bvh_query_impl<QueryT>(id, lower, upper, root);
    if (query.count > 0) {
        int root_idx;
        if constexpr (QueryT::use_shared_stack) {
            root_idx = query.stack[0];
        } else {
            root_idx = query.stack_top;
        }
        if (root_idx < 0) {
            query.count = 0;
        } else {
            const BVHPackedNodeHalf* node_lowers;
            const BVHPackedNodeHalf* node_uppers;
            if constexpr (QueryT::has_full_bvh) {
                node_lowers = query.bvh.node_lowers;
                node_uppers = query.bvh.node_uppers;
            } else {
                const BVH WP_GLOBAL_AS* bvh_ptr = bvh_get_ptr(query.bvh_id);
                node_lowers = bvh_ptr->node_lowers;
                node_uppers = bvh_ptr->node_uppers;
            }
            const BVHPackedNodeHalf nl = bvh_load_node(node_lowers, root_idx);
            const BVHPackedNodeHalf nu = bvh_load_node(node_uppers, root_idx);
            if (!intersect_aabb_aabb(
                    lower, upper, reinterpret_cast<const vec3&>(nl), reinterpret_cast<const vec3&>(nu)
                )) {
                query.count = 0;
            }
        }
    }
    return query;
}

CUDA_CALLABLE inline bvh_query_t bvh_query_aabb(uint64_t id, const vec3& lower, const vec3& upper, int root)
{
    return bvh_query_aabb_impl<bvh_query_t>(id, lower, upper, root);
}

CUDA_CALLABLE inline bvh_query_local_t bvh_query_aabb_local(uint64_t id, const vec3& lower, const vec3& upper, int root)
{
    return bvh_query_aabb_impl<bvh_query_local_t>(id, lower, upper, root);
}

// Only used by nonescaping, forward-only ray queries. Keep the dynamically
// indexed storage separate so the compiler can allocate the cursor in registers.
struct bvh_query_ray_stack_t {
    uint64_t nodes[BVH_QUERY_STACK_SIZE];
    float distances[BVH_QUERY_STACK_SIZE];
};

struct bvh_query_ray_cursor_t {
    static constexpr bool has_full_bvh = false;
    static constexpr bool use_ray_packed_stack = true;
    static constexpr bool use_shared_stack = false;
    uint64_t bvh_id, ray_top0_node;
    float ray_top0_t;
    int ray_top_cnt, count, prim_cur, prim_end, bounds_nr;
    uint64_t* ray_stack_nodes;
    float* ray_stack_t;
    wp::vec3 input_lower, input_upper;
    BvhQueryKind kind;
};

CUDA_CALLABLE inline void bvh_ray_inputs(const vec3& start, const vec3& dir, vec3& rcp_dir, vec3& neg_origin_rcp)
{
    const vec3 safe_dir(
        dir[0] == 0.0f ? 1.0e-20f : dir[0],
        dir[1] == 0.0f ? 1.0e-20f : dir[1],
        dir[2] == 0.0f ? 1.0e-20f : dir[2]
    );
    rcp_dir = vec3(1.0f / safe_dir[0], 1.0f / safe_dir[1], 1.0f / safe_dir[2]);
    neg_origin_rcp = vec3(-start[0] * rcp_dir[0], -start[1] * rcp_dir[1], -start[2] * rcp_dir[2]);
}

template <typename QueryT>
CUDA_CALLABLE inline void bvh_query_ray_init_packed(QueryT& query, uint64_t id, const vec3& start, const vec3& dir, int root)
{
    vec3 rcp_dir, neg_origin_rcp;
    bvh_ray_inputs(start, dir, rcp_dir, neg_origin_rcp);
    query.ray_top_cnt = query.count = query.prim_cur = query.prim_end = 0;
    query.bounds_nr = -1;
    query.kind = BvhQueryKind::RAY;
    query.input_lower = neg_origin_rcp;
    query.input_upper = rcp_dir;
    query.bvh_id = id;

    const BVH WP_GLOBAL_AS* bvh_ptr = bvh_get_ptr(id);
    const int root_idx = (root == -1) ? bvh_load_int(bvh_ptr->root, 0) : root;
    if (root_idx >= 0) {
        const BVHPackedNodeHalf rl = bvh_load_node(bvh_ptr->node_lowers, root_idx);
        const BVHPackedNodeHalf ru = bvh_load_node(bvh_ptr->node_uppers, root_idx);
        float root_t = FLT_MAX;
        if (intersect_ray_aabb_fma_max_t(
                rcp_dir, neg_origin_rcp, reinterpret_cast<const vec3&>(rl), reinterpret_cast<const vec3&>(ru),
                FLT_MAX, root_t
            )) {
            query.ray_top0_node = bvh_query_node_pack(rl, ru);
            query.ray_top0_t = root_t;
            query.ray_top_cnt = 1;
        }
    }
}

template <typename QueryT>
CUDA_CALLABLE inline QueryT bvh_query_ray_impl(uint64_t id, const vec3& start, const vec3& dir, int root)
{
    if constexpr (QueryT::use_ray_packed_stack) {
        QueryT query;
        bvh_query_ray_init_packed(query, id, start, dir, root);
        return query;
    } else {
        vec3 rcp_dir, neg_origin_rcp;
        bvh_ray_inputs(start, dir, rcp_dir, neg_origin_rcp);
        QueryT query = bvh_query_impl<QueryT>(id, neg_origin_rcp, rcp_dir, root);
        query.kind = BvhQueryKind::RAY;
        return query;
    }
}

CUDA_CALLABLE inline bvh_query_short_ray_t bvh_query_short_ray(uint64_t id, const vec3& start, const vec3& dir, int root)
{
    return bvh_query_ray_impl<bvh_query_short_ray_t>(id, start, dir, root);
}

CUDA_CALLABLE inline bvh_query_t bvh_query_ray(uint64_t id, const vec3& start, const vec3& dir, int root)
{
    return bvh_query_ray_impl<bvh_query_t>(id, start, dir, root);
}

CUDA_CALLABLE inline bvh_query_local_t bvh_query_ray_local(uint64_t id, const vec3& start, const vec3& dir, int root)
{
    return bvh_query_ray_impl<bvh_query_local_t>(id, start, dir, root);
}

template <typename QueryT>
CUDA_CALLABLE inline QueryT
bvh_query_capsule_impl(uint64_t id, const vec3& start, const vec3& dir, float radius, int root)
{
    QueryT query = bvh_query_impl<QueryT>(id, start, 1.0f / dir, root);
    query.kind = BvhQueryKind::CAPSULE;
    query.radius = max(radius, 0.0f);
    query.radius_sq = query.radius * query.radius;
    return query;
}

CUDA_CALLABLE inline bvh_query_t
bvh_query_capsule(uint64_t id, const vec3& start, const vec3& dir, float radius, int root)
{
    return bvh_query_capsule_impl<bvh_query_t>(id, start, dir, radius, root);
}

CUDA_CALLABLE inline bvh_query_local_t
bvh_query_capsule_local(uint64_t id, const vec3& start, const vec3& dir, float radius, int root)
{
    return bvh_query_capsule_impl<bvh_query_local_t>(id, start, dir, radius, root);
}

// Sphere query: returns all bounds within `radius` of `center` using an exact sphere-AABB
// node test. Reuses the shared bvh_query_next() iterator.
template <typename QueryT>
CUDA_CALLABLE inline QueryT bvh_query_sphere_impl(uint64_t id, const vec3& center, float radius, int root)
{
    QueryT query = bvh_query_impl<QueryT>(id, center, center, root);
    query.kind = BvhQueryKind::SPHERE;
    query.radius = max(radius, 0.0f);
    query.radius_sq = query.radius * query.radius;
    return query;
}

CUDA_CALLABLE inline bvh_query_t bvh_query_sphere(uint64_t id, const vec3& center, float radius, int root)
{
    return bvh_query_sphere_impl<bvh_query_t>(id, center, radius, root);
}

CUDA_CALLABLE inline bvh_query_local_t bvh_query_sphere_local(uint64_t id, const vec3& center, float radius, int root)
{
    return bvh_query_sphere_impl<bvh_query_local_t>(id, center, radius, root);
}

// Shared traversal skeleton for all bvh query kinds, written once and instantiated per
// query type. Each instantiation compiles to a dispatch-free loop (bvh_query_test folds
// the query-kind branches at compile time), matching the original per-kind behavior.
template <BvhQueryKind QUERY_KIND, typename QueryT>
CUDA_CALLABLE inline bool bvh_query_next_impl(QueryT& query, int& index, const float& max_dist)
{
    const BVHPackedNodeHalf* node_lowers;
    const BVHPackedNodeHalf* node_uppers;
    const int* primitive_indices;
    if constexpr (QueryT::has_full_bvh) {
        node_lowers = query.bvh.node_lowers;
        node_uppers = query.bvh.node_uppers;
        primitive_indices = query.bvh.primitive_indices;
    } else {
        const BVH WP_GLOBAL_AS* bvh_ptr = bvh_get_ptr(query.bvh_id);
        node_lowers = bvh_ptr->node_lowers;
        node_uppers = bvh_ptr->node_uppers;
        primitive_indices = bvh_ptr->primitive_indices;
    }

    // A single flat loop: every iteration either emits one primitive from the
    // packed leaf currently being enumerated, or pops and processes one node.
    for (;;) {
        if (query.prim_cur < query.prim_end) {
            const int primitive_index = bvh_load_int(primitive_indices, query.prim_cur++);
            const vec3* item_lowers;
            const vec3* item_uppers;
            if constexpr (QueryT::has_full_bvh) {
                item_lowers = query.bvh.item_lowers;
                item_uppers = query.bvh.item_uppers;
            } else {
                const BVH WP_GLOBAL_AS* bvh_ptr = bvh_get_ptr(query.bvh_id);
                item_lowers = bvh_ptr->item_lowers;
                item_uppers = bvh_ptr->item_uppers;
            }

            if constexpr (QUERY_KIND == BvhQueryKind::AABB || QUERY_KIND == BvhQueryKind::RAY) {
                const vec3 item_lower = bvh_load_vec3(item_lowers, primitive_index);
                const vec3 item_upper = bvh_load_vec3(item_uppers, primitive_index);
                if (!bvh_query_test<QUERY_KIND>(query, item_lower, item_upper, max_dist)) {
                    continue;
                }
            } else if (!bvh_query_test<QUERY_KIND>(
                           query, item_lowers[primitive_index], item_uppers[primitive_index], max_dist
                       )) {
                continue;
            }
            index = primitive_index;
            query.bounds_nr = primitive_index;
            return true;
        }

        int left_index;
        int right_index;
        bool is_leaf;
        if constexpr (QUERY_KIND == BvhQueryKind::RAY && QueryT::use_ray_packed_stack) {
            // Pop next non-occluded packed node from 1-slot register cache or local stack.
            // Cached t prunes nodes >= max_dist without reloading 32B node bounds or re-testing.
            uint64_t packed_node = 0;
            bool found_node = false;
            if (query.ray_top_cnt > 0) {
                query.ray_top_cnt = 0;
                if (query.ray_top0_t < max_dist) {
                    packed_node = query.ray_top0_node;
                    found_node = true;
                }
            }
            if (!found_node) {
                while (query.count > 0) {
                    const int idx = --query.count;
                    if (query.ray_stack_t[idx] < max_dist) {
                        packed_node = query.ray_stack_nodes[idx];
                        found_node = true;
                        break;
                    }
                }
                if (!found_node)
                    return false;
            }
            left_index = bvh_query_node_lower_payload(packed_node);
            right_index = bvh_query_node_upper_payload(packed_node);
            is_leaf = bvh_query_node_is_leaf(packed_node);
        } else {
            if (!query.count)
                return false;

            int node_index = bvh_query_pop(query);
            if constexpr (QUERY_KIND == BvhQueryKind::AABB) {
                // Every node on the AABB stack already passed intersect_aabb_aabb
                // (root in bvh_query_aabb, children before push), so only load the
                // 32-bit child/leaf metadata words (8B vs 32B) and skip re-testing.
                const uint32_t ml = bvh_load_node_meta(node_lowers, node_index);
                const uint32_t mu = bvh_load_node_meta(node_uppers, node_index);
                left_index = static_cast<int>(ml & 0x7fffffffu);
                is_leaf = (ml >> 31) != 0u;
                right_index = static_cast<int>(mu & 0x7fffffffu);
            } else {
                BVHPackedNodeHalf node_lower = bvh_load_node(node_lowers, node_index);
                BVHPackedNodeHalf node_upper = bvh_load_node(node_uppers, node_index);
                if (!bvh_query_test<QUERY_KIND>(
                        query, reinterpret_cast<vec3&>(node_lower), reinterpret_cast<vec3&>(node_upper), max_dist
                    )) {
                    continue;
                }
                left_index = node_lower.i;
                is_leaf = node_lower.b != 0;
                right_index = node_upper.i;
            }
        }

        for (;;) {
            if (is_leaf) {
                const int start = left_index;
                const int end = right_index;

                // Fast path when the actual leaf range contains exactly one primitive:
                // its AABB is the leaf node's AABB, which just passed the test above
                if (end - start == 1) {
                    int primitive_index = bvh_load_int(primitive_indices, start);
                    index = primitive_index;
                    query.bounds_nr = primitive_index;
                    return true;
                }

                // packed leaf: enumerate its primitives through the scalar cursors,
                // one per loop iteration, without re-pushing the leaf node
                query.prim_cur = start;
                query.prim_end = end;
                break;
            } else if constexpr (QUERY_KIND == BvhQueryKind::RAY) {
                // Test both children in parallel, push farther child, traverse closer child in registers.
                BVHPackedNodeHalf ll = bvh_load_node(node_lowers, left_index);
                BVHPackedNodeHalf lu = bvh_load_node(node_uppers, left_index);
                BVHPackedNodeHalf rl = bvh_load_node(node_lowers, right_index);
                BVHPackedNodeHalf ru = bvh_load_node(node_uppers, right_index);

                float t0 = FLT_MAX;
                float t1 = FLT_MAX;
                const bool h0 = intersect_ray_aabb_fma_max_t(
                    query.input_upper, query.input_lower, reinterpret_cast<vec3&>(ll),
                    reinterpret_cast<vec3&>(lu), max_dist, t0
                );
                const bool h1 = intersect_ray_aabb_fma_max_t(
                    query.input_upper, query.input_lower, reinterpret_cast<vec3&>(rl),
                    reinterpret_cast<vec3&>(ru), max_dist, t1
                );

                if (h0 && h1) {
                    const bool near_left = (t0 < t1);
                    if constexpr (QueryT::use_ray_packed_stack) {
                        const uint64_t far_node = near_left ? bvh_query_node_pack(rl, ru) : bvh_query_node_pack(ll, lu);
                        const float far_t = near_left ? t1 : t0;
                        if (query.ray_top_cnt > 0) {
                            if (query.count < BVH_QUERY_STACK_SIZE) {
                                query.ray_stack_nodes[query.count] = query.ray_top0_node;
                                query.ray_stack_t[query.count] = query.ray_top0_t;
                                ++query.count;
                            }
                        } else {
                            query.ray_top_cnt = 1;
                        }
                        query.ray_top0_node = far_node;
                        query.ray_top0_t = far_t;
                    } else {
                        bvh_query_push(query, near_left ? right_index : left_index);
                    }
                    left_index = near_left ? ll.i : rl.i;
                    right_index = near_left ? lu.i : ru.i;
                    is_leaf = near_left ? (ll.b != 0) : (rl.b != 0);
                } else if (h0) {
                    left_index = ll.i;
                    right_index = lu.i;
                    is_leaf = ll.b != 0;
                } else if (h1) {
                    left_index = rl.i;
                    right_index = ru.i;
                    is_leaf = rl.b != 0;
                } else {
                    break;
                }
            } else if constexpr (QUERY_KIND == BvhQueryKind::AABB) {
                // Test both children in parallel to overlap global_load_b128 latency and avoid
                // pushing non-overlapping siblings onto the LDS traversal stack.
                BVHPackedNodeHalf ll = bvh_load_node(node_lowers, left_index);
                BVHPackedNodeHalf lu = bvh_load_node(node_uppers, left_index);
                BVHPackedNodeHalf rl = bvh_load_node(node_lowers, right_index);
                BVHPackedNodeHalf ru = bvh_load_node(node_uppers, right_index);

                const bool h0 = intersect_aabb_aabb(
                    query.input_lower, query.input_upper, reinterpret_cast<vec3&>(ll), reinterpret_cast<vec3&>(lu)
                );
                const bool h1 = intersect_aabb_aabb(
                    query.input_lower, query.input_upper, reinterpret_cast<vec3&>(rl), reinterpret_cast<vec3&>(ru)
                );

                if (!(h0 | h1))
                    break;
                // Prefer the left child only when it is the sole hit or the only leaf.
                const bool left = h0 & ((!h1) | ((ll.b != 0) & (rl.b == 0)));
                if (h0 & h1)
                    bvh_query_push(query, left ? right_index : left_index);
                left_index = left ? ll.i : rl.i;
                right_index = left ? lu.i : ru.i;
                is_leaf = left ? ll.b != 0 : rl.b != 0;
            } else {
                bvh_query_push(query, left_index);
                const int node_index = right_index;
                BVHPackedNodeHalf node_lower = bvh_load_node(node_lowers, node_index);
                BVHPackedNodeHalf node_upper = bvh_load_node(node_uppers, node_index);
                if (!bvh_query_test<QUERY_KIND>(
                        query, reinterpret_cast<vec3&>(node_lower), reinterpret_cast<vec3&>(node_upper), max_dist
                    )) {
                    break;
                }
                left_index = node_lower.i;
                right_index = node_upper.i;
                is_leaf = node_lower.b != 0;
            }
        }
    }
}

// Per-kind public iterators. Each is a thin wrapper around the shared template skeleton;
// the caller's Python type determines which one gets emitted, so NVCC sees only one
// traversal loop per kernel — no runtime dispatch, no code bloat.

// AABB query iterator (backward-compatible; _BvhQueryAabb type, existing callers unchanged)
template <typename QueryT>
CUDA_CALLABLE inline bool bvh_query_next(QueryT& query, int& index, const float& max_dist)
{
    return bvh_query_next_impl<BvhQueryKind::AABB>(query, index, max_dist);
}

// Plain ray iterator (_BvhQueryRay type)
template <typename QueryT>
CUDA_CALLABLE inline bool bvh_query_ray_next(QueryT& query, int& index, const float& max_dist)
{
    return bvh_query_next_impl<BvhQueryKind::RAY>(query, index, max_dist);
}

CUDA_CALLABLE inline bool bvh_query_ray_next(bvh_query_short_ray_t& query, int& index, const float& max_dist)
{
    return query.bvh_id && bvh_query_next_impl<BvhQueryKind::RAY>(query, index, max_dist);
}

// A local initializer may be inside a conditional, leaving an empty cursor.
CUDA_CALLABLE inline bool bvh_query_ray_next(bvh_query_ray_cursor_t& query, int& index, const float& max_dist)
{
    return query.bvh_id && bvh_query_next_impl<BvhQueryKind::RAY>(query, index, max_dist);
}

// Capsule iterator (_BvhQueryCapsule type)
template <typename QueryT>
CUDA_CALLABLE inline bool bvh_query_capsule_next(QueryT& query, int& index, const float& max_dist)
{
    return bvh_query_next_impl<BvhQueryKind::CAPSULE>(query, index, max_dist);
}

// Sphere iterator (_BvhQuerySphere type)
template <typename QueryT>
CUDA_CALLABLE inline bool bvh_query_sphere_next(QueryT& query, int& index, const float& max_dist)
{
    return bvh_query_next_impl<BvhQueryKind::SPHERE>(query, index, max_dist);
}

// Kind-erased iterator (BvhQuery type): used only when the concrete kind is unknown
// at compile time (a kernel branch merging two kinds, or a function parameter
// annotated with the parent type), so it dispatches on the kind stored at
// construction. The statically-typed iterators above never route through here.
template <typename QueryT>
CUDA_CALLABLE inline bool bvh_query_next_dynamic(QueryT& query, int& index, const float& max_dist)
{
    switch (query.kind) {
    case BvhQueryKind::RAY:
        return bvh_query_ray_next(query, index, max_dist);
    case BvhQueryKind::CAPSULE:
        return bvh_query_capsule_next(query, index, max_dist);
    case BvhQueryKind::SPHERE:
        return bvh_query_sphere_next(query, index, max_dist);
    default:
        return bvh_query_next(query, index, max_dist);
    }
}

CUDA_CALLABLE inline int iter_next(bvh_query_t& query) { return query.bounds_nr; }
CUDA_CALLABLE inline int iter_next(bvh_query_local_t& query) { return query.bounds_nr; }

CUDA_CALLABLE inline bool iter_cmp(bvh_query_t& query)
{
    float max_dist = FLT_MAX;
    return bvh_query_next_dynamic(query, query.bounds_nr, max_dist);
}

CUDA_CALLABLE inline bool iter_cmp(bvh_query_local_t& query)
{
    float max_dist = FLT_MAX;
    return bvh_query_next_dynamic(query, query.bounds_nr, max_dist);
}

CUDA_CALLABLE inline bvh_query_t iter_reverse(const bvh_query_t& query) { return query; }
CUDA_CALLABLE inline bvh_query_local_t iter_reverse(const bvh_query_local_t& query) { return query; }

CUDA_CALLABLE bool bvh_get_descriptor(uint64_t id, BVH& bvh);
CUDA_CALLABLE void bvh_add_descriptor(uint64_t id, const BVH& bvh);
CUDA_CALLABLE void bvh_rem_descriptor(uint64_t id);


void bvh_create_host(
    vec3* lowers, vec3* uppers, int num_items, int constructor_type, int* groups, int leaf_size, BVH& bvh
);
void bvh_destroy_host(wp::BVH& bvh);
void bvh_refit_host(wp::BVH& bvh);
void cubql_bvh_create_host(vec3* lowers, vec3* uppers, int num_items, int leaf_size, BVH& bvh);
void cubql_bvh_destroy_host(BVH& bvh);
void cubql_bvh_refit_host(BVH& bvh);
void cubql_bvh_rebuild_host(BVH& bvh);
// reorder a top-down-constructed bvh so its structure accords with a bottom-up tree:
// all of its leaves nodes are stored as the first bvh.num_leaf_nodes nodes
void reorder_top_down_bvh(BVH& bvh_host);

#if WP_ENABLE_CUDA

void bvh_create_device(
    void* context,
    vec3* lowers,
    vec3* uppers,
    int num_items,
    int constructor_type,
    int* groups,
    int leaf_size,
    BVH& bvh_device_on_host
);
void bvh_destroy_device(BVH& bvh);
void bvh_refit_device(BVH& bvh);
#if defined(__HIP_PLATFORM_AMD__)
bool bvh_use_depth_refit(const BVH& bvh);
int bvh_refit_max_depth(const BVH& bvh);
#endif
// Copy a host-built BVH to the device. Reorders leaves to the front unless the
// BVH is grouped or constructed by cuBQL (those layouts must be preserved).
void copy_host_tree_to_device(void* context, BVH& bvh_host, BVH& bvh_device_on_host);
void cubql_bvh_create_device(
    void* context, vec3* lowers, vec3* uppers, int num_items, int leaf_size, BVH& bvh_device_on_host
);
void cubql_bvh_destroy_device(BVH& bvh);
// Returns true on success and false when refit fails; callers should propagate failures.
bool cubql_bvh_refit_device(BVH& bvh);
void cubql_bvh_rebuild_device(BVH& bvh);

#endif  // WP_ENABLE_CUDA

}  // namespace wp


#include "tile_bvh.h"
