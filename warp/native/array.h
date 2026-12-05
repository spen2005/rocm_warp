// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "builtin.h"

// Fallback for standalone inclusion paths; normally defined in builtin.h.
#ifndef WP_RESTRICT
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define WP_RESTRICT __restrict__
#else
#define WP_RESTRICT
#endif
#endif

namespace wp {

#if FP_CHECK

// Keep every diagnostic format in one device function. HIP 7.14 rejects
// kernels whose buffered printf metadata contains duplicate format hashes.
#if defined(__HIP_DEVICE_COMPILE__)
#define WP_FP_REPORT WP_NOINLINE inline CUDA_CALLABLE
#else
#define WP_FP_REPORT inline CUDA_CALLABLE
#endif

WP_FP_REPORT void fp_report_address(const char* file, int line, const char* op)
{
    printf("%s:%d - %s(addr", file, line, op);
}

WP_FP_REPORT void fp_report_array(const char* file, int line, const char* op)
{
    printf("%s:%d - %s(arr, ...) ", file, line, op);
}

WP_FP_REPORT void fp_report_array(const char* file, int line, const char* op, int i)
{
    printf("%s:%d - %s(arr, %d) ", file, line, op, i);
}

WP_FP_REPORT void fp_report_array(const char* file, int line, const char* op, int i, int j)
{
    printf("%s:%d - %s(arr, %d, %d) ", file, line, op, i, j);
}

WP_FP_REPORT void fp_report_array(const char* file, int line, const char* op, int i, int j, int k)
{
    printf("%s:%d - %s(arr, %d, %d, %d) ", file, line, op, i, j, k);
}

WP_FP_REPORT void fp_report_array(const char* file, int line, const char* op, int i, int j, int k, int l)
{
    printf("%s:%d - %s(arr, %d, %d, %d, %d) ", file, line, op, i, j, k, l);
}

#undef WP_FP_REPORT

#define FP_ASSERT_FWD(value) \
    print(value); \
    print_line(")"); \
    assert(0);

#define FP_ASSERT_ADJ(value, adj_value) \
    print(value); \
    print_text(", "); \
    print(adj_value); \
    print_line(")"); \
    assert(0);

#define FP_VERIFY_FWD(value) \
    if (!isfinite(value)) { \
        fp_report_address(__FILE__, __LINE__, __FUNCTION__); \
        FP_ASSERT_FWD(value) \
    }

#define FP_VERIFY_FWD_1(value) \
    if (!isfinite(value)) { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i); \
        FP_ASSERT_FWD(value) \
    }

#define FP_VERIFY_FWD_2(value) \
    if (!isfinite(value)) { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i, j); \
        FP_ASSERT_FWD(value) \
    }

#define FP_VERIFY_FWD_3(value) \
    if (!isfinite(value)) { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i, j, k); \
        FP_ASSERT_FWD(value) \
    }

#define FP_VERIFY_FWD_4(value) \
    if (!isfinite(value)) { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i, j, k, l); \
        FP_ASSERT_FWD(value) \
    }

#define FP_VERIFY_ADJ(value, adj_value) \
    if (!isfinite(value) || !isfinite(adj_value)) \
    { \
        fp_report_address(__FILE__, __LINE__, __FUNCTION__); \
        FP_ASSERT_ADJ(value, adj_value); \
    }

#define FP_VERIFY_ADJ_1(value, adj_value) \
    if (!isfinite(value) || !isfinite(adj_value)) \
    { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i); \
        FP_ASSERT_ADJ(value, adj_value); \
    }

#define FP_VERIFY_ADJ_2(value, adj_value) \
    if (!isfinite(value) || !isfinite(adj_value)) \
    { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i, j); \
        FP_ASSERT_ADJ(value, adj_value); \
    }

#define FP_VERIFY_ADJ_3(value, adj_value) \
    if (!isfinite(value) || !isfinite(adj_value)) \
    { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i, j, k); \
        FP_ASSERT_ADJ(value, adj_value); \
    }

#define FP_VERIFY_ADJ_4(value, adj_value) \
    if (!isfinite(value) || !isfinite(adj_value)) \
    { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__, i, j, k, l); \
        FP_ASSERT_ADJ(value, adj_value); \
    }

// Slot-only variant: forward ``value`` is not captured by the slot-level
// adjoint path, so only ``adj_value`` is checked.
#define FP_VERIFY_ADJ_SLOT(adj_value) \
    if (!isfinite(adj_value)) \
    { \
        fp_report_array(__FILE__, __LINE__, __FUNCTION__); \
        print(adj_value); \
        print_line(")"); \
        assert(0); \
    }


#else

#define FP_VERIFY_FWD(value) {}
#define FP_VERIFY_FWD_1(value) {}
#define FP_VERIFY_FWD_2(value) {}
#define FP_VERIFY_FWD_3(value) {}
#define FP_VERIFY_FWD_4(value) {}

#define FP_VERIFY_ADJ(value, adj_value) {}
#define FP_VERIFY_ADJ_1(value, adj_value) {}
#define FP_VERIFY_ADJ_2(value, adj_value) {}
#define FP_VERIFY_ADJ_3(value, adj_value) {}
#define FP_VERIFY_ADJ_4(value, adj_value) {}
#define FP_VERIFY_ADJ_SLOT(adj_value) {}

#endif  // WP_FP_CHECK


template <size_t... Is> struct index_sequence { };

template <size_t N, size_t... Is> struct make_index_sequence_impl : make_index_sequence_impl<N - 1, N - 1, Is...> { };

template <size_t... Is> struct make_index_sequence_impl<0, Is...> {
    using type = index_sequence<Is...>;
};

template <size_t N> using make_index_sequence = typename make_index_sequence_impl<N>::type;


const int ARRAY_MAX_DIMS = 4;  // must match constant in types.py

// must match constants in types.py
const int ARRAY_TYPE_REGULAR = 0;
const int ARRAY_TYPE_INDEXED = 1;
const int ARRAY_TYPE_FABRIC = 2;
const int ARRAY_TYPE_FABRIC_INDEXED = 3;

constexpr uint16_t ARRAY_FLAG_RETAIN_GRAD = 1 << 0;
constexpr uint16_t ARRAY_FLAG_HIP_LOCAL_FP32 = 1 << 1;
constexpr uint16_t ARRAY_FLAG_HIP_LOCAL_ALLOCATION = 1 << 2;

struct shape_t {
    int dims[ARRAY_MAX_DIMS];

    CUDA_CALLABLE inline shape_t()
        : dims()
    {
    }

    CUDA_CALLABLE inline int operator[](int i) const
    {
        assert(i < ARRAY_MAX_DIMS);
        return dims[i];
    }

    CUDA_CALLABLE inline int& operator[](int i)
    {
        assert(i < ARRAY_MAX_DIMS);
        return dims[i];
    }
};

CUDA_CALLABLE inline int extract(const shape_t& s, int i) { return s.dims[i]; }

inline CUDA_CALLABLE void print(shape_t s)
{
    // todo: only print valid dims, currently shape has a fixed size
    // but we don't know how many dims are valid (e.g.: 1d, 2d, etc)
    // should probably store ndim with shape
    printf("(%d, %d, %d, %d)\n", s.dims[0], s.dims[1], s.dims[2], s.dims[3]);
}
inline CUDA_CALLABLE void adj_print(shape_t s, shape_t& adj_s) { /* nop: shape_t has no gradient */ }


template <typename T> struct array_t {
    CUDA_CALLABLE inline array_t()
        : data(nullptr)
        , grad(nullptr)
        , shape()
        , strides()
        , ndim(0)
        , flags(0)
    {
    }

    CUDA_CALLABLE array_t(T* data, int size, T* grad = nullptr)
        : data(data)
        , grad(grad)
    {
        // constructor for 1d array
        shape.dims[0] = size;
        shape.dims[1] = 0;
        shape.dims[2] = 0;
        shape.dims[3] = 0;
        ndim = 1;
        flags = 0;
        strides[0] = sizeof(T);
        strides[1] = 0;
        strides[2] = 0;
        strides[3] = 0;
    }
    CUDA_CALLABLE array_t(T* data, int dim0, int dim1, T* grad = nullptr)
        : data(data)
        , grad(grad)
    {
        // constructor for 2d array
        shape.dims[0] = dim0;
        shape.dims[1] = dim1;
        shape.dims[2] = 0;
        shape.dims[3] = 0;
        ndim = 2;
        flags = 0;
        strides[0] = dim1 * sizeof(T);
        strides[1] = sizeof(T);
        strides[2] = 0;
        strides[3] = 0;
    }
    CUDA_CALLABLE array_t(T* data, int dim0, int dim1, int dim2, T* grad = nullptr)
        : data(data)
        , grad(grad)
    {
        // constructor for 3d array
        shape.dims[0] = dim0;
        shape.dims[1] = dim1;
        shape.dims[2] = dim2;
        shape.dims[3] = 0;
        ndim = 3;
        flags = 0;
        strides[0] = dim1 * dim2 * sizeof(T);
        strides[1] = dim2 * sizeof(T);
        strides[2] = sizeof(T);
        strides[3] = 0;
    }
    CUDA_CALLABLE array_t(T* data, int dim0, int dim1, int dim2, int dim3, T* grad = nullptr)
        : data(data)
        , grad(grad)
    {
        // constructor for 4d array
        shape.dims[0] = dim0;
        shape.dims[1] = dim1;
        shape.dims[2] = dim2;
        shape.dims[3] = dim3;
        ndim = 4;
        flags = 0;
        strides[0] = dim1 * dim2 * dim3 * sizeof(T);
        strides[1] = dim2 * dim3 * sizeof(T);
        strides[2] = dim3 * sizeof(T);
        strides[3] = sizeof(T);
    }

    CUDA_CALLABLE array_t(uint64 data, int size, uint64 grad = 0)
        : array_t((T*)(data), size, (T*)(grad))
    {
    }

    CUDA_CALLABLE array_t(uint64 data, int dim0, int dim1, uint64 grad = 0)
        : array_t((T*)(data), dim0, dim1, (T*)(grad))
    {
    }

    CUDA_CALLABLE array_t(uint64 data, int dim0, int dim1, int dim2, uint64 grad = 0)
        : array_t((T*)(data), dim0, dim1, dim2, (T*)(grad))
    {
    }

    CUDA_CALLABLE array_t(uint64 data, int dim0, int dim1, int dim2, int dim3, uint64 grad = 0)
        : array_t((T*)(data), dim0, dim1, dim2, dim3, (T*)(grad))
    {
    }

    CUDA_CALLABLE inline bool empty() const { return !data; }

    T* WP_RESTRICT data;
    T* WP_RESTRICT grad;
    shape_t shape;
    int strides[ARRAY_MAX_DIMS];
    uint16_t ndim;
    uint16_t flags;

    CUDA_CALLABLE inline operator T*() const { return data; }
};


// Required when compiling adjoints.
template <typename T> inline CUDA_CALLABLE array_t<T> add(const array_t<T>& a, const array_t<T>& b)
{
    return array_t<T>();
}


// Shape returned by the in-kernel `wp.zeros()` and `wp.empty()` builtins. Assigning it
// to a declared fixedarray_t sets that array's shape in place, and zero-fills its own
// storage when `Zero` is true, instead of building a temporary and copying it.
template <int Size, typename T, bool Zero> struct fixedarray_init_t {
    // Not default-constructible, so `adj = {}` on a fixedarray stays unambiguous.
    CUDA_CALLABLE explicit fixedarray_init_t(int dim0, int dim1, int dim2, int dim3)
        : dims { dim0, dim1, dim2, dim3 }
    {
    }

    int dims[ARRAY_MAX_DIMS];
};

template <int Size, typename T>
CUDA_CALLABLE inline fixedarray_init_t<Size, T, true>
fixedarray_zeros(int dim0, int dim1 = 0, int dim2 = 0, int dim3 = 0)
{
    return fixedarray_init_t<Size, T, true>(dim0, dim1, dim2, dim3);
}

template <int Size, typename T>
CUDA_CALLABLE inline fixedarray_init_t<Size, T, false>
fixedarray_empty(int dim0, int dim1 = 0, int dim2 = 0, int dim3 = 0)
{
    return fixedarray_init_t<Size, T, false>(dim0, dim1, dim2, dim3);
}

// Constructor tag that leaves storage uninitialized.
struct no_init_t { };

// Stack‑allocated counterpart to `array_t<T>`.
// Useful for small buffers that have their shape known at compile-time,
// and that gain from having array semantics instead of vectors.
template <int Size, typename T> struct fixedarray_t : array_t<T> {
    using Base = array_t<T>;

    static_assert(Size > 0, "Expected Size > 0");

    CUDA_CALLABLE inline fixedarray_t()
        : Base(storage, Size)
        , storage()
    {
    }

    // For primal declarations in generated code, which always assign before use,
    // so zero-filling here would double the cost of the zero-fill in `wp.zeros()`.
    CUDA_CALLABLE explicit fixedarray_t(no_init_t)
        : Base(storage, Size)
    {
    }

    template <bool Zero> CUDA_CALLABLE fixedarray_t<Size, T>& operator=(const fixedarray_init_t<Size, T, Zero>& init)
    {
        const int* d = init.dims;
        if (d[1] == 0)
            Base::operator=(Base(storage, d[0]));
        else if (d[2] == 0)
            Base::operator=(Base(storage, d[0], d[1]));
        else if (d[3] == 0)
            Base::operator=(Base(storage, d[0], d[1], d[2]));
        else
            Base::operator=(Base(storage, d[0], d[1], d[2], d[3]));

        if constexpr (Zero) {
            for (int i = 0; i < Size; ++i) {
                storage[i] = T();
            }
        }
        return *this;
    }

    CUDA_CALLABLE fixedarray_t<Size, T>& operator=(const fixedarray_t<Size, T>& other)
    {
        for (unsigned int i = 0; i < Size; ++i) {
            this->storage[i] = other.storage[i];
        }

        this->data = this->storage;
        this->grad = nullptr;
        this->shape = other.shape;

        for (unsigned int i = 0; i < ARRAY_MAX_DIMS; ++i) {
            this->strides[i] = other.strides[i];
        }

        this->ndim = other.ndim;
        this->flags = other.flags;

        return *this;
    }

    // A union leaves the elements unconstructed, so declarations made with `no_init_t`
    // don't zero element types that have a default constructor, such as vectors.
    union {
        T storage[Size];
    };
};


// Required when compiling adjoints.
template <int Size, typename T>
inline CUDA_CALLABLE fixedarray_t<Size, T> add(const fixedarray_t<Size, T>& a, const fixedarray_t<Size, T>& b)
{
    return fixedarray_t<Size, T>();
}


// TODO:
// - templated index type?
// - templated dimensionality? (also for array_t to save space when passing arrays to kernels)
template <typename T> struct indexedarray_t {
    CUDA_CALLABLE inline indexedarray_t()
        : arr()
        , indices()
        , shape()
    {
    }

    CUDA_CALLABLE inline bool empty() const { return !arr.data; }

    array_t<T> arr;
    int* indices[ARRAY_MAX_DIMS];  // index array per dimension (can be NULL)
    shape_t shape;  // element count per dimension (num. indices if indexed, array dim if not)
};


// return stride (in bytes) of the given index
template <typename T> CUDA_CALLABLE inline size_t stride(const array_t<T>& a, int dim)
{
    return size_t(a.strides[dim]);
}

template <typename T> CUDA_CALLABLE inline T* data_at_byte_offset(const array_t<T>& a, size_t byte_offset)
{
    return reinterpret_cast<T*>(reinterpret_cast<char*>(a.data) + byte_offset);
}

template <typename T> CUDA_CALLABLE inline T* grad_at_byte_offset(const array_t<T>& a, size_t byte_offset)
{
    return reinterpret_cast<T*>(reinterpret_cast<char*>(a.grad) + byte_offset);
}

template <typename T> CUDA_CALLABLE inline size_t byte_offset(const array_t<T>& arr, int i)
{
    assert(i >= 0 && i < arr.shape[0]);

    return i * stride(arr, 0);
}

template <typename T> CUDA_CALLABLE inline size_t byte_offset(const array_t<T>& arr, int i, int j)
{
    // if (i < 0 || i >= arr.shape[0])
    //     printf("i: %d > arr.shape[0]: %d\n", i, arr.shape[0]);

    // if (j < 0 || j >= arr.shape[1])
    //     printf("j: %d > arr.shape[1]: %d\n", j, arr.shape[1]);


    assert(i >= 0 && i < arr.shape[0]);
    assert(j >= 0 && j < arr.shape[1]);

    return i * stride(arr, 0) + j * stride(arr, 1);
}

template <typename T> CUDA_CALLABLE inline size_t byte_offset(const array_t<T>& arr, int i, int j, int k)
{
    assert(i >= 0 && i < arr.shape[0]);
    assert(j >= 0 && j < arr.shape[1]);
    assert(k >= 0 && k < arr.shape[2]);

    return i * stride(arr, 0) + j * stride(arr, 1) + k * stride(arr, 2);
}

template <typename T> CUDA_CALLABLE inline size_t byte_offset(const array_t<T>& arr, int i, int j, int k, int l)
{
    assert(i >= 0 && i < arr.shape[0]);
    assert(j >= 0 && j < arr.shape[1]);
    assert(k >= 0 && k < arr.shape[2]);
    assert(l >= 0 && l < arr.shape[3]);

    return i * stride(arr, 0) + j * stride(arr, 1) + k * stride(arr, 2) + l * stride(arr, 3);
}

template <typename T> CUDA_CALLABLE inline T& index(const array_t<T>& arr, int i)
{
    assert(arr.ndim == 1);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);

    if (i < 0) {
        i += arr.shape[0];
    }

    T& result = *data_at_byte_offset(arr, byte_offset(arr, i));
    FP_VERIFY_FWD_1(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index(const array_t<T>& arr, int i, int j)
{
    assert(arr.ndim == 2);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);
    assert(j >= -arr.shape[1] && j < arr.shape[1]);

    if (i < 0) {
        i += arr.shape[0];
    }
    if (j < 0) {
        j += arr.shape[1];
    }

    T& result = *data_at_byte_offset(arr, byte_offset(arr, i, j));
    FP_VERIFY_FWD_2(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index(const array_t<T>& arr, int i, int j, int k)
{
    assert(arr.ndim == 3);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);
    assert(j >= -arr.shape[1] && j < arr.shape[1]);
    assert(k >= -arr.shape[2] && k < arr.shape[2]);

    if (i < 0) {
        i += arr.shape[0];
    }
    if (j < 0) {
        j += arr.shape[1];
    }
    if (k < 0) {
        k += arr.shape[2];
    }

    T& result = *data_at_byte_offset(arr, byte_offset(arr, i, j, k));
    FP_VERIFY_FWD_3(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index(const array_t<T>& arr, int i, int j, int k, int l)
{
    assert(arr.ndim == 4);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);
    assert(j >= -arr.shape[1] && j < arr.shape[1]);
    assert(k >= -arr.shape[2] && k < arr.shape[2]);
    assert(l >= -arr.shape[3] && l < arr.shape[3]);

    if (i < 0) {
        i += arr.shape[0];
    }
    if (j < 0) {
        j += arr.shape[1];
    }
    if (k < 0) {
        k += arr.shape[2];
    }
    if (l < 0) {
        l += arr.shape[3];
    }

    T& result = *data_at_byte_offset(arr, byte_offset(arr, i, j, k, l));
    FP_VERIFY_FWD_4(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index_grad(const array_t<T>& arr, int i)
{
    assert(arr.ndim == 1);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);

    if (i < 0) {
        i += arr.shape[0];
    }

    T& result = *grad_at_byte_offset(arr, byte_offset(arr, i));
    FP_VERIFY_FWD_1(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index_grad(const array_t<T>& arr, int i, int j)
{
    assert(arr.ndim == 2);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);
    assert(j >= -arr.shape[1] && j < arr.shape[1]);

    if (i < 0) {
        i += arr.shape[0];
    }
    if (j < 0) {
        j += arr.shape[1];
    }

    T& result = *grad_at_byte_offset(arr, byte_offset(arr, i, j));
    FP_VERIFY_FWD_2(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index_grad(const array_t<T>& arr, int i, int j, int k)
{
    assert(arr.ndim == 3);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);
    assert(j >= -arr.shape[1] && j < arr.shape[1]);
    assert(k >= -arr.shape[2] && k < arr.shape[2]);

    if (i < 0) {
        i += arr.shape[0];
    }
    if (j < 0) {
        j += arr.shape[1];
    }
    if (k < 0) {
        k += arr.shape[2];
    }

    T& result = *grad_at_byte_offset(arr, byte_offset(arr, i, j, k));
    FP_VERIFY_FWD_3(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index_grad(const array_t<T>& arr, int i, int j, int k, int l)
{
    assert(arr.ndim == 4);
    assert(i >= -arr.shape[0] && i < arr.shape[0]);
    assert(j >= -arr.shape[1] && j < arr.shape[1]);
    assert(k >= -arr.shape[2] && k < arr.shape[2]);
    assert(l >= -arr.shape[3] && l < arr.shape[3]);

    if (i < 0) {
        i += arr.shape[0];
    }
    if (j < 0) {
        j += arr.shape[1];
    }
    if (k < 0) {
        k += arr.shape[2];
    }
    if (l < 0) {
        l += arr.shape[3];
    }

    T& result = *grad_at_byte_offset(arr, byte_offset(arr, i, j, k, l));
    FP_VERIFY_FWD_4(result)

    return result;
}


template <typename T> CUDA_CALLABLE inline T& index(const indexedarray_t<T>& iarr, int i)
{
    assert(iarr.arr.ndim == 1);
    assert(i >= -iarr.shape[0] && i < iarr.shape[0]);

    if (i < 0) {
        i += iarr.shape[0];
    }

    if (iarr.indices[0]) {
        i = iarr.indices[0][i];
        assert(i >= 0 && i < iarr.arr.shape[0]);
    }

    T& result = *data_at_byte_offset(iarr.arr, byte_offset(iarr.arr, i));
    FP_VERIFY_FWD_1(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index(const indexedarray_t<T>& iarr, int i, int j)
{
    assert(iarr.arr.ndim == 2);
    assert(i >= -iarr.shape[0] && i < iarr.shape[0]);
    assert(j >= -iarr.shape[1] && j < iarr.shape[1]);

    if (i < 0) {
        i += iarr.shape[0];
    }
    if (j < 0) {
        j += iarr.shape[1];
    }

    if (iarr.indices[0]) {
        i = iarr.indices[0][i];
        assert(i >= 0 && i < iarr.arr.shape[0]);
    }
    if (iarr.indices[1]) {
        j = iarr.indices[1][j];
        assert(j >= 0 && j < iarr.arr.shape[1]);
    }

    T& result = *data_at_byte_offset(iarr.arr, byte_offset(iarr.arr, i, j));
    FP_VERIFY_FWD_1(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index(const indexedarray_t<T>& iarr, int i, int j, int k)
{
    assert(iarr.arr.ndim == 3);
    assert(i >= -iarr.shape[0] && i < iarr.shape[0]);
    assert(j >= -iarr.shape[1] && j < iarr.shape[1]);
    assert(k >= -iarr.shape[2] && k < iarr.shape[2]);

    if (i < 0) {
        i += iarr.shape[0];
    }
    if (j < 0) {
        j += iarr.shape[1];
    }
    if (k < 0) {
        k += iarr.shape[2];
    }

    if (iarr.indices[0]) {
        i = iarr.indices[0][i];
        assert(i >= 0 && i < iarr.arr.shape[0]);
    }
    if (iarr.indices[1]) {
        j = iarr.indices[1][j];
        assert(j >= 0 && j < iarr.arr.shape[1]);
    }
    if (iarr.indices[2]) {
        k = iarr.indices[2][k];
        assert(k >= 0 && k < iarr.arr.shape[2]);
    }

    T& result = *data_at_byte_offset(iarr.arr, byte_offset(iarr.arr, i, j, k));
    FP_VERIFY_FWD_1(result)

    return result;
}

template <typename T> CUDA_CALLABLE inline T& index(const indexedarray_t<T>& iarr, int i, int j, int k, int l)
{
    assert(iarr.arr.ndim == 4);
    assert(i >= -iarr.shape[0] && i < iarr.shape[0]);
    assert(j >= -iarr.shape[1] && j < iarr.shape[1]);
    assert(k >= -iarr.shape[2] && k < iarr.shape[2]);
    assert(l >= -iarr.shape[3] && l < iarr.shape[3]);

    if (i < 0) {
        i += iarr.shape[0];
    }
    if (j < 0) {
        j += iarr.shape[1];
    }
    if (k < 0) {
        k += iarr.shape[2];
    }
    if (l < 0) {
        l += iarr.shape[3];
    }

    if (iarr.indices[0]) {
        i = iarr.indices[0][i];
        assert(i >= 0 && i < iarr.arr.shape[0]);
    }
    if (iarr.indices[1]) {
        j = iarr.indices[1][j];
        assert(j >= 0 && j < iarr.arr.shape[1]);
    }
    if (iarr.indices[2]) {
        k = iarr.indices[2][k];
        assert(k >= 0 && k < iarr.arr.shape[2]);
    }
    if (iarr.indices[3]) {
        l = iarr.indices[3][l];
        assert(l >= 0 && l < iarr.arr.shape[3]);
    }

    T& result = *data_at_byte_offset(iarr.arr, byte_offset(iarr.arr, i, j, k, l));
    FP_VERIFY_FWD_1(result)

    return result;
}


CUDA_CALLABLE inline slice_t view_arg_as_slice(int index) { return { index, index, 1 }; }

CUDA_CALLABLE inline slice_t view_arg_as_slice(const slice_t& slice) { return slice; }

CUDA_CALLABLE inline bool view_arg_is_slice(int) { return false; }

CUDA_CALLABLE inline bool view_arg_is_slice(const slice_t&) { return true; }


template <typename T, size_t... Idxs>
inline CUDA_CALLABLE size_t
byte_offset_helper(array_t<T>& src, const slice_t (&slices)[sizeof...(Idxs)], index_sequence<Idxs...>)
{
    return byte_offset(src, slices[Idxs].start...);
}


template <typename T, typename... Slices>
CUDA_CALLABLE inline array_t<T> view(array_t<T>& src, const Slices&... slice_args)
{
    constexpr int N = sizeof...(Slices);
    static_assert(N >= 1 && N <= 4, "view supports 1 to 4 slices");
    assert(src.ndim >= N);

    slice_t slices[N] = { view_arg_as_slice(slice_args)... };
    bool is_slice_arg[N] = { view_arg_is_slice(slice_args)... };
    int slice_idxs[N];
    int slice_count = 0;

    for (int i = 0; i < N; ++i) {
        if (!is_slice_arg[i]) {
            // We have an integer index.
            if (slices[i].start < 0) {
                slices[i].start += src.shape[i];
            }
        } else {
            slices[i] = slice_adjust_indices(slices[i], src.shape[i]);
            slice_idxs[slice_count] = i;
            ++slice_count;
        }
    }

    size_t offset = byte_offset_helper(src, slices, make_index_sequence<N> {});

    // Copy-construct rather than default-construct to work around an NVCC
    // miscompile observed on older architectures (sm_89).
    array_t<T> out(src);
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Slicing a verified local allocation preserves its memory domain.
    out.flags = src.flags & ARRAY_FLAG_HIP_LOCAL_FP32;
#else
    out.flags = 0;
#endif

    out.data = data_at_byte_offset(src, offset);
    if (src.grad) {
        out.grad = grad_at_byte_offset(src, offset);
    }

    int dim = 0;
    for (; dim < slice_count; ++dim) {
        int idx = slice_idxs[dim];
        out.shape[dim] = slice_get_length_unchecked(slices[idx]);
        out.strides[dim] = src.strides[idx] * slices[idx].step;
    }
    for (; dim < slice_count + 4 - N; ++dim) {
        out.shape[dim] = src.shape[dim - slice_count + N];
        out.strides[dim] = src.strides[dim - slice_count + N];
    }
    for (; dim < 4; ++dim) {
        out.shape[dim] = 0;
        out.strides[dim] = 0;
    }

    out.ndim = src.ndim + slice_count - N;
    return out;
}

template <typename T> CUDA_CALLABLE inline indexedarray_t<T> view(indexedarray_t<T>& src, int i)
{
    assert(src.arr.ndim > 1);

    if (src.indices[0]) {
        assert(i >= -src.shape[0] && i < src.shape[0]);
        if (i < 0) {
            i += src.shape[0];
        }
        i = src.indices[0][i];
    }

    indexedarray_t<T> a;
    a.arr = view(src.arr, i);
    a.indices[0] = src.indices[1];
    a.indices[1] = src.indices[2];
    a.indices[2] = src.indices[3];
    a.shape[0] = src.shape[1];
    a.shape[1] = src.shape[2];
    a.shape[2] = src.shape[3];

    return a;
}

template <typename T> CUDA_CALLABLE inline indexedarray_t<T> view(indexedarray_t<T>& src, int i, int j)
{
    assert(src.arr.ndim > 2);

    if (src.indices[0]) {
        assert(i >= -src.shape[0] && i < src.shape[0]);
        if (i < 0) {
            i += src.shape[0];
        }
        i = src.indices[0][i];
    }
    if (src.indices[1]) {
        assert(j >= -src.shape[1] && j < src.shape[1]);
        if (j < 0) {
            j += src.shape[1];
        }
        j = src.indices[1][j];
    }

    indexedarray_t<T> a;
    a.arr = view(src.arr, i, j);
    a.indices[0] = src.indices[2];
    a.indices[1] = src.indices[3];
    a.shape[0] = src.shape[2];
    a.shape[1] = src.shape[3];

    return a;
}

template <typename T> CUDA_CALLABLE inline indexedarray_t<T> view(indexedarray_t<T>& src, int i, int j, int k)
{
    assert(src.arr.ndim > 3);

    if (src.indices[0]) {
        assert(i >= -src.shape[0] && i < src.shape[0]);
        if (i < 0) {
            i += src.shape[0];
        }
        i = src.indices[0][i];
    }
    if (src.indices[1]) {
        assert(j >= -src.shape[1] && j < src.shape[1]);
        if (j < 0) {
            j += src.shape[1];
        }
        j = src.indices[1][j];
    }
    if (src.indices[2]) {
        assert(k >= -src.shape[2] && k < src.shape[2]);
        if (k < 0) {
            k += src.shape[2];
        }
        k = src.indices[2][k];
    }

    indexedarray_t<T> a;
    a.arr = view(src.arr, i, j, k);
    a.indices[0] = src.indices[3];
    a.shape[0] = src.shape[3];

    return a;
}

template <template <typename> class A1, template <typename> class A2, template <typename> class A3, typename T>
inline CUDA_CALLABLE void adj_view(A1<T>& src, int i, A2<T>& adj_src, int adj_i, A3<T>& adj_ret)
{
    // nop: view aliases the underlying array's storage; gradients flow through
    // subsequent operations on the view via the underlying array's .grad
}
template <template <typename> class A1, template <typename> class A2, template <typename> class A3, typename T>
inline CUDA_CALLABLE void adj_view(A1<T>& src, int i, int j, A2<T>& adj_src, int adj_i, int adj_j, A3<T>& adj_ret)
{
    // nop: view aliases the underlying array's storage; gradients flow through
    // subsequent operations on the view via the underlying array's .grad
}
template <template <typename> class A1, template <typename> class A2, template <typename> class A3, typename T>
inline CUDA_CALLABLE void
adj_view(A1<T>& src, int i, int j, int k, A2<T>& adj_src, int adj_i, int adj_j, int adj_k, A3<T>& adj_ret)
{
    // nop: view aliases the underlying array's storage; gradients flow through
    // subsequent operations on the view via the underlying array's .grad
}

// Fallback overload for unsupported view signatures; intentionally empty.
template <typename... Args> CUDA_CALLABLE inline void adj_view(Args&&...) { }

// TODO: lower_bound() for indexed arrays?

template <typename T> CUDA_CALLABLE inline int lower_bound(const array_t<T>& arr, int arr_begin, int arr_end, T value)
{
    assert(arr.ndim == 1);

    int lower = arr_begin;
    int upper = arr_end - 1;

    while (lower < upper) {
        int mid = lower + (upper - lower) / 2;

        if (arr[mid] < value) {
            lower = mid + 1;
        } else {
            upper = mid;
        }
    }

    return lower;
}

template <typename T> CUDA_CALLABLE inline int lower_bound(const array_t<T>& arr, T value)
{
    return lower_bound(arr, 0, arr.shape[0], value);
}

#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
inline __device__ bool hip_atomic_add_exceptional(float value, float sum)
{
    const unsigned int bits = __float_as_uint(value);
    const unsigned int input_exponent = bits & 0x7f800000u;
    const unsigned int out_exponent = __float_as_uint(sum) & 0x7f800000u;
    // Adding +0 to a normal accumulator or +0 preserves its bits.
    return bits != 0 && (input_exponent == 0u || input_exponent == 0x7f800000u ||
                         out_exponent == 0u || out_exponent == 0x7f800000u);
}

// Each named, active lane must address the same device-local float.
template <bool ClassifyPerLane = false, bool Predict = false>
inline __device__ float hip_atomic_add_peers(float* buf, float value, unsigned long long peers,
                                             unsigned* prediction = nullptr) {
    const int leader = __builtin_ctzll(peers);
    const int lane = __lane_id();
    auto* bits = reinterpret_cast<unsigned int*>(buf);
    unsigned int expected = 0;
    if (lane == leader) {
        if constexpr (Predict) {
            // Only a CAS against the global word can validate a prediction.
            expected = __atomic_load_n(prediction, __ATOMIC_RELAXED);
            if (expected == 0x7fc00000u)
                expected = __hip_atomic_load(bits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            expected = __hip_atomic_load(bits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    // Each successful CAS publishes one valid serial sequence including every predecessor.
    for (;;) {
        expected = __shfl(expected, leader);
        float accum = __uint_as_float(expected);
        float old = 0.0f;
        float after = 0.0f;
        unsigned int initial_exponent = expected & 0x7f800000u;
        bool exceptional = initial_exponent == 0x7f800000u || (initial_exponent == 0u && expected != 0u);
        auto pending = peers;
        do {
            const int source = __builtin_ctzll(pending);
            const float operand = __shfl(value, source);
            if (lane == source)
                old = accum;
            accum += operand;
            if constexpr (ClassifyPerLane) {
                if (lane == source)
                    after = accum;
            } else {
                exceptional |= hip_atomic_add_exceptional(operand, accum);
            }
            pending &= pending - 1;
        } while (pending);
        if constexpr (ClassifyPerLane) {
            // Each peer owns one operand and its sum in the same serial order.
            // Classify them in parallel before committing this CAS attempt.
            exceptional |= (__ballot(hip_atomic_add_exceptional(value, after)) & peers) != 0;
        }
        // Native atomics and VALU addition can select different NaN payloads on gfx12.
        if (exceptional) {
            pending = peers;
            do {
                if (lane == __builtin_ctzll(pending))
                    old = atomic_add(buf, value);
                pending &= pending - 1;
            } while (pending);
            return old;
        }
        unsigned int seen = lane == leader ? atomicCAS(bits, expected, __float_as_uint(accum)) : 0u;
        seen = __shfl(seen, leader);
        if (seen == expected) {
            if constexpr (Predict) {
                if (lane == leader)
                    __atomic_store_n(prediction, __float_as_uint(accum), __ATOMIC_RELAXED);
            }
            return old;
        }
        expected = seen;
    }
}
#if defined(__gfx1201__)
// On gfx1201 a sparse FP32 memory update can be faster with one integer CAS.
// Exceptional arithmetic and a conflicting writer use the native operation.
template <bool AllowZeroOperand = false> inline __device__ float hip_atomic_add_sparse(float* buf, float value)
{
    auto* bits = reinterpret_cast<unsigned int*>(buf);
    unsigned int expected = __hip_atomic_load(bits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int value_bits = __float_as_uint(value);
    // The atomic operand must round before the addition, even when its producer is a multiply.
    asm("" : "+v"(value_bits));
    unsigned int value_exp = value_bits & 0x7f800000u;
    unsigned int old_exp = expected & 0x7f800000u;
    // A signed-zero operand leaves a normal predecessor unchanged. Still validate it via CAS.
    if ((value_exp != 0 || (AllowZeroOperand && (value_bits << 1) == 0)) && value_exp != 0x7f800000u
        && old_exp != 0x7f800000u && (old_exp != 0 || expected == 0)) {
        float old = __uint_as_float(expected);
        unsigned int sum = __float_as_uint(old + __uint_as_float(value_bits));
        unsigned int sum_exp = sum & 0x7f800000u;
        if (sum_exp != 0 && sum_exp != 0x7f800000u && atomicCAS(bits, expected, sum) == expected)
            return old;
    }
    return atomic_add(buf, value);
}

inline __device__ void hip_atomic_add_lane_exclusive(float* buf, float value)
{
    *buf = *buf + value;
}
#endif

template <bool SparseRow = false, bool ClassifyPerLane = false> inline __device__ float hip_local_atomic_add(float* buf, float value) {
    // Skip full peer matching when neighboring active lanes have distinct addresses.
    const auto active = __activemask();
    const int physical_lane = __lane_id();
    const unsigned int low_address = static_cast<unsigned int>(reinterpret_cast<unsigned long long>(buf));
    const unsigned int previous = __shfl_up(low_address, 1, 32);
    const bool previous_active = ((active << 1) & (1ull << physical_lane)) != 0;
    if (!__any(previous_active && low_address == previous)) {
#if defined(__gfx1201__)
        if constexpr (SparseRow)
            return hip_atomic_add_sparse(buf, value);
#endif
        return atomic_add(buf, value);
    }
    const auto peers = __match_any(reinterpret_cast<unsigned long long>(buf));
    if (__builtin_popcountll(peers) <= 1)
        return atomic_add(buf, value);
    return hip_atomic_add_peers<ClassifyPerLane>(buf, value, peers);
}
inline __device__ float atomic_add(const array_t<float>& buf, int i, float value) {
    float* address = &index(buf, i);
    if (__builtin_amdgcn_wavefrontsize() == 32 && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32) != 0)
        return hip_local_atomic_add(address, value);
    return atomic_add(address, value);
}
inline __device__ float atomic_add(const array_t<float>& buf, int i, int j, float value) {
    float* address = &index(buf, i, j);
    if (__builtin_amdgcn_wavefrontsize() == 32 && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32) != 0) {
        // Two-dimensional scatter often groups neighboring lanes by row (8-lane or 4-lane quads).
        // Only combine a dense group whose active lanes agree on the complete address. Other lanes
        // use ordinary atomics, including partially active groups below the threshold.
        const int lane = __lane_id();
        const auto key = reinterpret_cast<unsigned long long>(address);
        const int group = lane & ~7;
        const auto peers = __activemask() & (0xffull << group);
        const auto leader_key = __shfl(key, __builtin_ctzll(peers));
        const auto same = __ballot(key == leader_key);
        if (__builtin_popcountll(peers) >= 6 && (same & peers) == peers)
            return hip_atomic_add_peers(address, value, peers);
        const int quad = lane & ~3;
        const auto qpeers = __activemask() & (0xfull << quad);
        const auto qleader_key = __shfl(key, __builtin_ctzll(qpeers));
        const auto qsame = __ballot(key == qleader_key);
        if (__builtin_popcountll(qpeers) >= 3 && (qsame & qpeers) == qpeers)
            return hip_atomic_add_peers(address, value, qpeers);
    }
    return atomic_add(address, value);
}
#if defined(__gfx1201__)
inline __device__ int hip_atomic_add_i32_coalesced(int* address, int value) {
    if (__builtin_amdgcn_wavefrontsize() != 32)
        return atomic_add(address, value);
    const unsigned int active = static_cast<unsigned int>(__activemask());
    if (__builtin_popcount(active) <= 1)
        return atomic_add(address, value);
    const unsigned int lane = __lane_id();
    const unsigned long long key = reinterpret_cast<unsigned long long>(address);
    const unsigned long long prev_key = __shfl_up(key, 1, 32);
    const bool prev_active = (lane > 0u) && (((active >> (lane - 1u)) & 1u) != 0u);
    const bool same_as_prev = prev_active && (prev_key == key);
    if (!__any(same_as_prev))
        return atomic_add(address, value);
    // Exact O(1) contiguous-run coalescing with 2's complement wrapping prefix sum.
    const unsigned int starts = static_cast<unsigned int>(__ballot(!same_as_prev));
    const unsigned int lower_mask = 0xffffffffu >> (31u - lane);
    const unsigned int lower_starts = starts & lower_mask;
    const unsigned int leader = 31u - static_cast<unsigned int>(__builtin_clz(lower_starts));
    const unsigned int breaks = starts | ~active;
    const unsigned int higher_breaks = breaks & ~lower_mask;
    const unsigned int run_end = higher_breaks ? static_cast<unsigned int>(__builtin_ctz(higher_breaks)) : 32u;
    unsigned int scan = static_cast<unsigned int>(value);
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned int up = __shfl_up(scan, off, 32);
        if (lane >= leader + static_cast<unsigned int>(off))
            scan += up;
    }
    const unsigned int excl_prefix = scan - static_cast<unsigned int>(value);
    const int run_total = static_cast<int>(__shfl(scan, static_cast<int>(run_end - 1u), 32));
    int base = 0;
    if (lane == leader)
        base = atomic_add(address, run_total);
    base = __shfl(base, static_cast<int>(leader), 32);
    return static_cast<int>(static_cast<unsigned int>(base) + excl_prefix);
}

inline __device__ int hip_atomic_add_i32_coalesced(const array_t<int>& buf, int i, int value) {
    int* address = &index(buf, i);
    if (__builtin_amdgcn_wavefrontsize() == 32 && buf.data != nullptr)
        return hip_atomic_add_i32_coalesced(address, value);
    return atomic_add(address, value);
}
#else
inline CUDA_CALLABLE int hip_atomic_add_i32_coalesced(const array_t<int>& buf, int i, int value) {
    return atomic_add(&index(buf, i), value);
}
#endif
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
inline __device__ vec_t<6, float> hip_atomic_add_vec6_coalesced(vec_t<6, float>* addr, vec_t<6, float> value)
{
    if (__builtin_amdgcn_wavefrontsize() != 32) {
        return atomic_add(addr, value);
    }
    const unsigned int active = static_cast<unsigned int>(__activemask());
    if (__builtin_popcount(active) <= 1) {
        return atomic_add(addr, value);
    }
    const unsigned long long key = reinterpret_cast<unsigned long long>(addr);
    const unsigned int peers = static_cast<unsigned int>(__match_any(key));
    if (__builtin_popcount(peers) <= 1) {
        return atomic_add(addr, value);
    }
    const int lane = __lane_id();
    const int leader = __builtin_ctz(peers);
    vec_t<6, float> sum(0.0f);
    vec_t<6, float> prefix(0.0f);
    unsigned int pending = peers;
    do {
        const int src = __builtin_ctz(pending);
        #pragma unroll
        for (unsigned k = 0; k < 6; ++k) {
            const float v = __shfl(value.c[k], src, 32);
            if (lane == src) {
                prefix.c[k] = sum.c[k];
            }
            sum.c[k] += v;
        }
        pending &= pending - 1u;
    } while (pending);
    vec_t<6, float> base;
    if (lane == leader) {
        #pragma unroll
        for (unsigned k = 0; k < 6; ++k) {
            base.c[k] = atomic_add(&(addr->c[k]), sum.c[k]);
        }
    }
    vec_t<6, float> ret;
    #pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
        ret.c[k] = __shfl(base.c[k], leader, 32) + prefix.c[k];
    }
    return ret;
}

inline __device__ vec_t<6, float> atomic_add(const array_t<vec_t<6, float>>& buf, int i, vec_t<6, float> value)
{
    return hip_atomic_add_vec6_coalesced(&index(buf, i), value);
}

inline __device__ vec_t<6, float> atomic_add(const array_t<vec_t<6, float>>& buf, int i, int j, vec_t<6, float> value)
{
    return hip_atomic_add_vec6_coalesced(&index(buf, i, j), value);
}

inline __device__ vec_t<6, float> atomic_sub(const array_t<vec_t<6, float>>& buf, int i, vec_t<6, float> value)
{
    return hip_atomic_add_vec6_coalesced(&index(buf, i), -value);
}

inline __device__ vec_t<6, float> atomic_sub(const array_t<vec_t<6, float>>& buf, int i, int j, vec_t<6, float> value)
{
    return hip_atomic_add_vec6_coalesced(&index(buf, i, j), -value);
}
#endif

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_add(const A<T>& buf, int i, T value)
{
    return atomic_add(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_add(const A<T>& buf, int i, int j, T value)
{
    return atomic_add(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_add(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_add(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_add(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_add(&index(buf, i, j, k, l), value);
}

// A sparse, increasing sequence of actual word addresses costs more to update with
// native FP32 atomics on gfx1201. Concurrent updates still serialize through CAS.
template <int N>
inline CUDA_CALLABLE float hip_atomic_add_indirect_column(
    const array_t<float>& buf, int row, int column, float value, const launch_bounds_t<N>& bounds)
{
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    if constexpr (N == 2) {
        if (__builtin_amdgcn_wavefrontsize() == 32 && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32)
            && bounds.coord_mult == 1 && buf.shape[0] == bounds.shape[0] && buf.shape[1] >= 2ll * bounds.shape[1]
            && buf.strides[1] == sizeof(float) && buf.strides[0] == int64_t(sizeof(float)) * buf.shape[1]
            && (reinterpret_cast<size_t>(buf.data) & 3) == 0 && __activemask() == 0xffffffffull) {
            float* address = &index(buf, row, column);
            const unsigned lane = __lane_id();
            const unsigned word = static_cast<unsigned>(reinterpret_cast<size_t>(address) >> 2);
            const unsigned previous = __shfl_up(word, 1, 32);
            const unsigned first = __shfl(word, 0, 32);
            const unsigned last = __shfl(word, 31, 32);
            if (__all(lane == 0 || word > previous) && last - first >= 64)
                return hip_atomic_add_sparse<true>(address, value);
        }
    }
#endif
    return atomic_add(buf, row, column, value);
}

// APIC can recompile a captured source module for a different architecture.
inline CUDA_CALLABLE float hip_atomic_add_row(const array_t<float>& buf, int i, float value)
{
    return atomic_add(buf, i, value);
}

template <int N>
inline CUDA_CALLABLE float hip_atomic_add_row(
    const array_t<float>& buf, int i, float value, const array_t<float>& source,
    size_t linear, const launch_bounds_t<N>& bounds
)
{
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    if constexpr (N >= 2) {
        // Use CAS only when a physical wave addresses its own disjoint plane.
        // Other waves may update the same lane addresses in a shared plane, where
        // the native atomic avoids the extra traffic of speculative CAS failures.
        if (__builtin_amdgcn_wavefrontsize() == 32 && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32) != 0
            && (blockDim.x % 32) == 0 && bounds.coord_mult == 1 && bounds.size == size_t(bounds.shape[0]) * 32
            && source.shape[0] == bounds.shape[0] && source.strides[0] > 0) {
            float* address = &index(buf, i);
            size_t stride = size_t(source.strides[0]);
            size_t offset = reinterpret_cast<size_t>(address) - reinterpret_cast<size_t>(source.data);
            if (offset - (linear / 32) * stride < stride)
                return hip_local_atomic_add<true>(address, value);
        }
    }
#endif
    return atomic_add(buf, i, value);
}

// Host-proven wave-owned LDS accumulator for 2D FP32 row outputs (dim = (worlds, 32)).
// Each wave32 owns a disjoint 128-float LDS slice initialized to -0.0f (additive identity
// in IEEE-754 RNE for all values including -0.0f, +0.0f, inf, and NaN). Every atomic_add
// to A[worldid, col] executes ds_add_f32 in LDS; the RAII destructor flushes touched
// columns with coalesced non-atomic global load-add-stores on every exit path.
// When StoreOnly == true (fused with a preceding zero kernel), waves that reach commit()
// overwrite dst_row[0..ncols-1] directly without reading dst_row or issuing atomics.
template <int Block, bool StoreOnly = false>
struct HipWaveLdsRowAccum {
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    float* wave_lds;
    float* dst_row;
    int ncols;
    bool touched;
    bool committed;

    inline __device__ HipWaveLdsRowAccum(float* lds_base, const array_t<float>& dst, size_t linear)
        : wave_lds(lds_base + (threadIdx.x / 32) * 128),
          dst_row(reinterpret_cast<float*>(reinterpret_cast<char*>(dst.data) + (linear / 32) * size_t(dst.strides[0]))),
          ncols(dst.shape[1]),
          touched(false),
          committed(false)
    {
        const unsigned lane = threadIdx.x & 31u;
        const float neg_zero = __uint_as_float(0x80000000u);
        for (int c = int(lane); c < ncols; c += 32)
            wave_lds[c] = neg_zero;
        __builtin_amdgcn_wave_barrier();
    }

    inline __device__ void add(int col, float val)
    {
        if (col < 0)
            col += ncols;
        if (unsigned(col) < unsigned(ncols)) {
            touched = true;
            ::atomicAdd(wave_lds + col, val);
        }
    }

    inline __device__ void commit() { committed = true; }

    inline __device__ ~HipWaveLdsRowAccum()
    {
        if constexpr (StoreOnly) {
            if (!__any(committed || touched))
                return;
            __builtin_amdgcn_wave_barrier();
            const unsigned lane = __lane_id();
            const unsigned active_mask = static_cast<unsigned>(__activemask());
            if (active_mask == 0xffffffffu) {
                for (int c = int(lane); c < ncols; c += 32) {
                    const float v = wave_lds[c];
                    dst_row[c] = (__float_as_uint(v) == 0x80000000u) ? 0.0f : v;
                }
            } else {
                const int nactive = __popc(active_mask);
                const int rank = __popc(active_mask & ((1u << lane) - 1u));
                const float neg_zero = __uint_as_float(0x80000000u);
                for (int c = rank; c < ncols; c += nactive) {
                    const float v = wave_lds[c];
                    dst_row[c] = (__float_as_uint(v) == 0x80000000u) ? 0.0f : v;
                    wave_lds[c] = neg_zero;
                }
                __builtin_amdgcn_wave_barrier();
            }
        } else {
            if (!__any(touched))
                return;
            __builtin_amdgcn_wave_barrier();
            const unsigned lane = __lane_id();
            const unsigned active_mask = static_cast<unsigned>(__activemask());
            if (active_mask == 0xffffffffu) {
                for (int c = int(lane); c < ncols; c += 32) {
                    const float v = wave_lds[c];
                    if (__float_as_uint(v) != 0x80000000u)
                        dst_row[c] = dst_row[c] + v;
                }
            } else {
                const int nactive = __popc(active_mask);
                const int rank = __popc(active_mask & ((1u << lane) - 1u));
                const float neg_zero = __uint_as_float(0x80000000u);
                for (int c = rank; c < ncols; c += nactive) {
                    const float v = wave_lds[c];
                    if (__float_as_uint(v) != 0x80000000u) {
                        dst_row[c] = dst_row[c] + v;
                        wave_lds[c] = neg_zero;
                    }
                }
                __builtin_amdgcn_wave_barrier();
            }
        }
    }
#else
    const array_t<float>& dst;
    int row;

    inline CUDA_CALLABLE HipWaveLdsRowAccum(float*, const array_t<float>& d, size_t linear)
        : dst(d), row(int(linear / 32))
    {
    }

    inline CUDA_CALLABLE void add(int col, float val)
    {
        if (col < 0)
            col += dst.shape[1];
        if (unsigned(col) < unsigned(dst.shape[1]))
            atomic_add(dst, row, col, val);
    }

    inline CUDA_CALLABLE void commit() {}
#endif
};

// Full waves traversing neighboring elements of a dense row frequently issue
// independent updates. Test the physical addresses so indirect indexing and
// reordered adjacent elements are handled without claiming an atomic is exclusive.
template <int N>
inline CUDA_CALLABLE float hip_atomic_add_distinct_row(
    const array_t<float>& buf, int i, float value, const array_t<float>& source,
    int row, size_t linear, const launch_bounds_t<N>& bounds
)
{
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    if constexpr (N == 2) {
        const unsigned width = bounds.shape[1];
        if (width == 32 && __builtin_amdgcn_wavefrontsize() == 32 && (blockDim.x % 32) == 0
            && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32) && bounds.coord_mult == 1
            && source.shape[0] == bounds.shape[0] && source.strides[1] == sizeof(float)
            && source.strides[0] == int64_t(sizeof(float)) * source.shape[1]
            && linear / 32 == unsigned(row))
            return hip_local_atomic_add<false, true>(&index(buf, i), value);

        if (__builtin_amdgcn_wavefrontsize() == 32 && (blockDim.x % 32) == 0
            && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32) && bounds.coord_mult == 1
            && width > 32 && source.shape[0] == bounds.shape[0]
            && source.shape[1] >= int(width) && source.strides[1] == sizeof(float)
            && source.strides[0] == int64_t(sizeof(float)) * source.shape[1]
            && unsigned(i) < unsigned(source.shape[1]) && unsigned(row) < bounds.shape[0]
            && linear - size_t(row) * width < width) {
            float* address = &index(buf, i);
            const size_t addr = reinterpret_cast<size_t>(address);
            if (__ballot((addr & (alignof(float) - 1)) == 0) == 0xffffffffull) {
                const unsigned lane = __lane_id();
                const unsigned word = static_cast<unsigned>(addr) >> 2;
                const unsigned prev1 = __shfl_up(word, 1, 32);
                const unsigned prev2 = __shfl_up(word, 2, 32);
                const unsigned prev3 = __shfl_up(word, 3, 32);
                // Distances two and three generate all distances of at least two.
                // Adjacent inequality then proves that every word in this wave differs.
                if (__all((lane < 1 || word != prev1) && (lane < 2 || word > prev2)
                          && (lane < 3 || word > prev3)))
                    return hip_atomic_add_sparse(address, value);
            }
        }
    }
#endif
    return atomic_add(buf, i, value);
}

// Each wave can keep a bounded table of optimistic old words across repeated
// atomic operations. Aliases or competing waves can only cause a failed CAS.
template <int Block, int N> inline CUDA_CALLABLE unsigned* hip_atomic_prediction_table(const array_t<float>& src, const launch_bounds_t<N>& dim)
{
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    __shared__ unsigned table[Block / 32][128];
    if (blockDim.x == Block && blockDim.y == 1 && blockDim.z == 1 && __builtin_amdgcn_wavefrontsize() == 32
        && N == 2 && dim.shape[1] == 32 && dim.coord_mult == 1 && (src.flags & ARRAY_FLAG_HIP_LOCAL_FP32)
        && src.shape[0] == dim.shape[0] && unsigned(src.shape[1]) <= 128 && src.strides[1] == sizeof(float)
        && src.strides[0] == int64_t(sizeof(float)) * src.shape[1]) {
        auto* wave = table[threadIdx.x / 32];
        for (unsigned i = threadIdx.x % 32; i < 128; i += 32)
            __atomic_store_n(wave + i, 0x7fc00000u, __ATOMIC_RELAXED);
        __builtin_amdgcn_wave_barrier();
        return wave;
    }
#endif
    return nullptr;
}

template <int N>
inline CUDA_CALLABLE float hip_atomic_add_predicted_row(
    const array_t<float>& buf, int i, float value, const array_t<float>& source,
    int row, size_t linear, const launch_bounds_t<N>& bounds, unsigned* predictions)
{
#if defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    if constexpr (N == 2) {
        if (predictions && (buf.flags & ARRAY_FLAG_HIP_LOCAL_FP32) && unsigned(i) < 128) {
            // A loop may rebind a row or view. Only the actual address identifies peers.
            // Distinct addresses may share a prediction slot; CAS validates every guess.
            float* address = &index(buf, i);
            const auto peers = __match_any(reinterpret_cast<unsigned long long>(address));
            unsigned operand = __float_as_uint(value);
            asm("" : "+v"(operand));
            return hip_atomic_add_peers<true, true>(address, __uint_as_float(operand), peers, predictions + i);
        }
    }
#endif
    return hip_atomic_add_distinct_row(buf, i, value, source, row, linear, bounds);
}

template <int Rank, typename T>
inline CUDA_CALLABLE size_t hip_dense_local_span(const array_t<T>& array)
{
    if (array.ndim != Rank || !array.data || !(array.flags & ARRAY_FLAG_HIP_LOCAL_ALLOCATION))
        return 0;
    size_t size = sizeof(T);
    for (int axis = Rank - 1; axis >= 0; --axis) {
        if (array.shape[axis] <= 0 || array.strides[axis] <= 0 || size_t(array.strides[axis]) != size)
            return 0;
        size *= size_t(array.shape[axis]);
    }
    return size;
}

inline CUDA_CALLABLE bool hip_separate_local_spans(size_t a, size_t a_size, size_t b, size_t b_size)
{
    return a_size && b_size && (a <= b ? b - a >= a_size : a - b >= b_size);
}

// Distinct virtual address ranges prove independence only for authenticated
// ordinary allocations. Foreign and remapped storage does not have the flag.
inline CUDA_CALLABLE bool hip_csr_disjoint(const array_t<float>& dst, const array_t<float>& values, const array_t<int32>& columns)
{
    const size_t first = reinterpret_cast<size_t>(dst.data);
    const size_t bytes = hip_dense_local_span<2>(dst);
    return hip_separate_local_spans(first, bytes, reinterpret_cast<size_t>(values.data), hip_dense_local_span<3>(values))
        && hip_separate_local_spans(first, bytes, reinterpret_cast<size_t>(columns.data), hip_dense_local_span<3>(columns));
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_sub(const A<T>& buf, int i, T value)
{
    return atomic_add(&index(buf, i), -value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_sub(const A<T>& buf, int i, int j, T value)
{
    return atomic_add(&index(buf, i, j), -value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_sub(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_add(&index(buf, i, j, k), -value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_sub(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_add(&index(buf, i, j, k, l), -value);
}

// SlotType is the value type of the referenced component returned by access(),
// such as a scalar vector component or a matrix row.
template <typename T, typename SlotType, typename Accessor, typename... Ints>
inline CUDA_CALLABLE SlotType
array_atomic_add_slot(const array_t<T>& buf, SlotType value, Accessor access, Ints... indices)
{
    SlotType old = atomic_add(&access(index(buf, indices...)), value);
    FP_VERIFY_FWD(old + value)
    return old;
}

template <typename T, typename SlotType, typename Accessor, typename... Ints>
inline CUDA_CALLABLE SlotType
array_atomic_sub_slot(const array_t<T>& buf, SlotType value, Accessor access, Ints... indices)
{
    SlotType old = atomic_add(&access(index(buf, indices...)), -value);
    FP_VERIFY_FWD(old - value)
    return old;
}

template <typename T, typename SlotType, typename Accessor, typename... Ints>
inline CUDA_CALLABLE SlotType
array_atomic_and_slot(const array_t<T>& buf, SlotType value, Accessor access, Ints... indices)
{
    return atomic_and(&access(index(buf, indices...)), value);
}

template <typename T, typename SlotType, typename Accessor, typename... Ints>
inline CUDA_CALLABLE SlotType
array_atomic_or_slot(const array_t<T>& buf, SlotType value, Accessor access, Ints... indices)
{
    return atomic_or(&access(index(buf, indices...)), value);
}

template <typename T, typename SlotType, typename Accessor, typename... Ints>
inline CUDA_CALLABLE SlotType
array_atomic_xor_slot(const array_t<T>& buf, SlotType value, Accessor access, Ints... indices)
{
    return atomic_xor(&access(index(buf, indices...)), value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_min(const A<T>& buf, int i, T value)
{
    return atomic_min(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_min(const A<T>& buf, int i, int j, T value)
{
    return atomic_min(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_min(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_min(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_min(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_min(&index(buf, i, j, k, l), value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_max(const A<T>& buf, int i, T value)
{
    return atomic_max(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_max(const A<T>& buf, int i, int j, T value)
{
    return atomic_max(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_max(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_max(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_max(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_max(&index(buf, i, j, k, l), value);
}

template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_cas(const A<T>& buf, int i, T old_value, T new_value)
{
    return atomic_cas(&index(buf, i), old_value, new_value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_cas(const A<T>& buf, int i, int j, T old_value, T new_value)
{
    return atomic_cas(&index(buf, i, j), old_value, new_value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_cas(const A<T>& buf, int i, int j, int k, T old_value, T new_value)
{
    return atomic_cas(&index(buf, i, j, k), old_value, new_value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_cas(const A<T>& buf, int i, int j, int k, int l, T old_value, T new_value)
{
    return atomic_cas(&index(buf, i, j, k, l), old_value, new_value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_exch(const A<T>& buf, int i, T value)
{
    return atomic_exch(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_exch(const A<T>& buf, int i, int j, T value)
{
    return atomic_exch(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_exch(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_exch(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_exch(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_exch(&index(buf, i, j, k, l), value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_and(const A<T>& buf, int i, T value)
{
    return atomic_and(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_and(const A<T>& buf, int i, int j, T value)
{
    return atomic_and(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_and(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_and(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_and(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_and(&index(buf, i, j, k, l), value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_or(const A<T>& buf, int i, T value)
{
    return atomic_or(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_or(const A<T>& buf, int i, int j, T value)
{
    return atomic_or(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_or(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_or(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_or(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_or(&index(buf, i, j, k, l), value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T atomic_xor(const A<T>& buf, int i, T value)
{
    return atomic_xor(&index(buf, i), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_xor(const A<T>& buf, int i, int j, T value)
{
    return atomic_xor(&index(buf, i, j), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_xor(const A<T>& buf, int i, int j, int k, T value)
{
    return atomic_xor(&index(buf, i, j, k), value);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T atomic_xor(const A<T>& buf, int i, int j, int k, int l, T value)
{
    return atomic_xor(&index(buf, i, j, k, l), value);
}

template <template <typename> class A, typename T> inline CUDA_CALLABLE T* address(const A<T>& buf, int i)
{
    return &index(buf, i);  // cppcheck-suppress returnDanglingLifetime
}
template <template <typename> class A, typename T> inline CUDA_CALLABLE T* address(const A<T>& buf, int i, int j)
{
    return &index(buf, i, j);  // cppcheck-suppress returnDanglingLifetime
}
// Compute the half-open byte span [lo, hi) of a non-empty array with non-negative strides.
template <typename T>
inline CUDA_CALLABLE bool hip_array_byte_span(const array_t<T>& a, unsigned long long& lo, unsigned long long& hi)
{
    if (!a.data || a.ndim <= 0 || a.ndim > 4)
        return false;
    unsigned long long span = sizeof(T);
    for (int d = 0; d < a.ndim; ++d) {
        if (a.shape[d] <= 0 || a.strides[d] < 0)
            return false;
        span += static_cast<unsigned long long>(a.shape[d] - 1) * static_cast<unsigned long long>(a.strides[d]);
    }
    lo = reinterpret_cast<unsigned long long>(a.data);
    hi = lo + span;
    return hi >= lo;
}

template <typename T1, typename T2>
inline CUDA_CALLABLE bool hip_arrays_disjoint(const array_t<T1>& a, const array_t<T2>& b)
{
    unsigned long long a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
    if (!hip_array_byte_span(a, a_lo, a_hi) || !hip_array_byte_span(b, b_lo, b_hi))
        return false;
    return a_hi <= b_lo || b_hi <= a_lo;
}

// A final kernel store can alias a predicate read in a later grid-stride
// iteration. Prove disjoint storage, including offset views from one allocation.
inline CUDA_CALLABLE bool hip_disjoint_broadcast_output(const array_t<float>& src, const array_t<float>& out)
{
    // External pointers can be distinct virtual mappings of a single allocation.
    if (!(src.flags & out.flags & ARRAY_FLAG_HIP_LOCAL_FP32))
        return false;
    if (src.shape[0] != 1 || src.shape[1] <= 0 || src.strides[1] != sizeof(float) || out.shape[0] <= 0
        || out.shape[1] <= 0 || out.strides[0] <= 0 || out.strides[1] != sizeof(float))
        return false;
    const auto a = reinterpret_cast<unsigned long long>(src.data);
    const auto b = reinterpret_cast<unsigned long long>(out.data);
    const auto a_bytes = static_cast<unsigned long long>(src.shape[1]) * sizeof(float);
    const auto b_bytes = static_cast<unsigned long long>(out.shape[0] - 1) * out.strides[0]
                       + static_cast<unsigned long long>(out.shape[1]) * sizeof(float);
    return a <= b ? a_bytes <= b - a : b_bytes <= a - b;
}

// Build the ordered nonzero index set of a short read-only broadcast row.
// The caller must prove the predicate storage is immutable throughout this loop.
inline CUDA_CALLABLE bool hip_broadcast_nonzero_mask(
    const array_t<float>& a, int start, int end, unsigned long long& result)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1036__) || defined(__gfx1201__))
    if (warpSize != 32 || __ballot(1) != 0xffffffffull)
        return false;

    const auto ptr = reinterpret_cast<unsigned long long>(a.data);
    const auto leader_ptr = __shfl(ptr, 0);
    const int leader_width = __shfl(a.shape[1], 0);
    const int leader_stride = __shfl(a.strides[1], 0);
    if (!__all(a.ndim == 2 && a.shape[0] == 1 && a.shape[1] == leader_width && a.strides[1] == leader_stride && ptr == leader_ptr
               && start >= 0 && end >= start && end <= 64 && end <= a.shape[1]))
        return false;

    const unsigned long long before_end = end == 64 ? ~0ull : (1ull << end) - 1;
    const unsigned long long owned = start < 64 ? before_end & (~0ull << start) : 0;
    unsigned long long visited = owned;
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2)
        visited |= __shfl_xor(visited, offset);

    const int lane = __lane_id();
    // Only read cells referenced by an original iteration in a participating lane.
    const bool first = ((visited >> lane) & 1) && *address(a, 0, lane) != 0.0f;
    const bool second = ((visited >> (32 + lane)) & 1) && *address(a, 0, 32 + lane) != 0.0f;
    const unsigned long long low = __ballot(first);
    const unsigned long long high = __ballot(second);
    result = owned & (low | high << 32);
    return true;
#else
    return false;
#endif
}
template <template <typename> class A, typename T> inline CUDA_CALLABLE T* address(const A<T>& buf, int i, int j, int k)
{
    return &index(buf, i, j, k);  // cppcheck-suppress returnDanglingLifetime
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE T* address(const A<T>& buf, int i, int j, int k, int l)
{
    return &index(buf, i, j, k, l);  // cppcheck-suppress returnDanglingLifetime
}

#if defined(__CUDA_ARCH__) && !defined(WP_NO_WIDE_ARRAY_ACCESS)
template <size_t W> struct wide_word;
template <> struct alignas(16) wide_word<16> {
    uint32_t x, y, z, w;
};
template <> struct alignas(8) wide_word<8> {
    uint32_t x, y;
};

// Largest power of two that divides sizeof(T), up to 16 bytes.
template <typename T> CUDA_CALLABLE constexpr size_t element_access_width()
{
    return (sizeof(T) & (~sizeof(T) + 1)) < 16 ? (sizeof(T) & (~sizeof(T) + 1)) : 16;
}
#endif

// Warp's vector, matrix and quaternion types are only aligned to their scalar type, so array elements
// are loaded and stored as 16- or 8-byte words when the whole array is aligned to that width. Arrays can
// legitimately be misaligned (PyTorch views, ptr= arrays, odd strides), so this is checked at runtime.
// The check covers the strides as well as the element, so that all elements of an array take the same
// path, and misaligned arrays keep the scalar accesses of the original code.
//
// The wide path accesses integer words rather than the element type. NVVM can otherwise merge it with
// the scalar path into an unconditional wide access that faults on misaligned elements, as can a
// per-element check with NVRTC 12.8 and 12.9 (NVBug 6967821). Checking __isGlobal() avoids the latter,
// but makes NVRTC 12.9 and 13.2 reject some kernels, so it isn't used.
//
// The alignment check is only made for elements that are widened. NVVM doesn't always remove an unused
// check, and for sm_100 and later, what remains can make it reload a local array's data pointer and
// strides from memory for every access (fixedarray_t).
//
// WP_NO_WIDE_ARRAY_ACCESS (set by wp.config.enable_wide_array_access = False) disables the wide path.

// Whether the element at address, and every other element reached through the first ndim strides, is
// aligned to its access width.
template <template <typename> class A, typename T>
CUDA_CALLABLE inline bool element_is_wide_aligned(const T*, const A<T>&, int)
{
    return false;
}
template <typename T> CUDA_CALLABLE inline bool element_is_wide_aligned(const T* address, const array_t<T>& a, int ndim)
{
#if defined(__CUDA_ARCH__) && !defined(WP_NO_WIDE_ARRAY_ACCESS)
    // Only the low bits matter, and 32-bit arithmetic keeps the strides out of the 64-bit index math.
    uint32_t bits = static_cast<uint32_t>(reinterpret_cast<size_t>(address));
    for (int d = 0; d < ndim; ++d)
        bits |= static_cast<uint32_t>(a.strides[d]);
    return bits % element_access_width<T>() == 0;
#else
    return false;
#endif
}
template <typename T>
CUDA_CALLABLE inline bool element_is_wide_aligned(const T* address, const indexedarray_t<T>& a, int ndim)
{
    return element_is_wide_aligned(address, a.arr, ndim);
}

// Whether every element reached through the first ndim strides is aligned to its access width. This
// doesn't depend on the element, so it's the same for all threads.
template <template <typename> class A, typename T> CUDA_CALLABLE inline bool array_is_wide_aligned(const A<T>&, int)
{
    return false;
}
template <typename T> CUDA_CALLABLE inline bool array_is_wide_aligned(const array_t<T>& a, int ndim)
{
    return element_is_wide_aligned(a.data, a, ndim);
}
template <typename T> CUDA_CALLABLE inline bool array_is_wide_aligned(const indexedarray_t<T>& a, int ndim)
{
    return element_is_wide_aligned(a.arr.data, a.arr, ndim);
}

// Smaller elements aren't widened: for misaligned arrays, the unused wide path would cost them more than
// it saves aligned ones.
template <typename T, typename A>
inline CUDA_CALLABLE void element_store(T* address, const T& value, const A& buf, int ndim)
{
#if defined(__CUDA_ARCH__) && !defined(WP_NO_WIDE_ARRAY_ACCESS)
    constexpr size_t width = element_access_width<T>();
    if constexpr (sizeof(T) >= 16 && width >= 8 && width > alignof(T)) {
        if (array_is_wide_aligned(buf, ndim)) {
            using word = wide_word<width>;
            word* dst = reinterpret_cast<word*>(address);
            const unsigned char* src = reinterpret_cast<const unsigned char*>(&value);
            for (size_t k = 0; k < sizeof(T) / width; ++k) {
                word w;
                memcpy(&w, src + k * width, width);
                dst[k] = w;
            }
            return;
        }
    }
#endif
    *address = value;
}

// Loads are often served from cache, where a wide load mainly saves instructions. It only makes up for
// its alignment check when a single 16-byte word replaces at least four accesses. For larger elements,
// the unused wide path slows down the scalar loads of misaligned arrays.
template <typename T, typename A> inline CUDA_CALLABLE T element_load(const T* address, const A& source, int ndim)
{
#if defined(__CUDA_ARCH__) && !defined(WP_NO_WIDE_ARRAY_ACCESS)
    constexpr size_t width = element_access_width<T>();
    if constexpr (sizeof(T) == 16 && width == 16 && alignof(T) <= 4) {
        if (element_is_wide_aligned(address, source, ndim)) {
            using word = wide_word<width>;
            const word* src = reinterpret_cast<const word*>(address);
            T value;
            unsigned char* dst = reinterpret_cast<unsigned char*>(&value);
            for (size_t k = 0; k < sizeof(T) / width; ++k) {
                word w = src[k];
                memcpy(dst + k * width, &w, width);
            }
            return value;
        }
    }
#endif
    return *address;
}

template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store(const A<T>& buf, int i, T value)
{
    FP_VERIFY_FWD_1(value)

    element_store(&index(buf, i), value, buf, 1);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store(const A<T>& buf, int i, int j, T value)
{
    FP_VERIFY_FWD_2(value)

    element_store(&index(buf, i, j), value, buf, 2);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store(const A<T>& buf, int i, int j, int k, T value)
{
    FP_VERIFY_FWD_3(value)

    element_store(&index(buf, i, j, k), value, buf, 3);
}
template <template <typename> class A, typename T>
inline CUDA_CALLABLE void array_store(const A<T>& buf, int i, int j, int k, int l, T value)
{
    FP_VERIFY_FWD_4(value)

    element_store(&index(buf, i, j, k, l), value, buf, 4);
}

template <typename T> inline CUDA_CALLABLE void store(T* address, T value)
{
    FP_VERIFY_FWD(value)

    *address = value;
}

template <typename T> inline CUDA_CALLABLE T load(T* address)
{
    T value = *address;
    FP_VERIFY_FWD(value)

    return value;
}

// Loads the element of the array source at address, which was indexed with ndim indices.
template <typename T, typename A> inline CUDA_CALLABLE T load(T* address, const A& source, int ndim)
{
    T value = element_load(address, source, ndim);
    FP_VERIFY_FWD(value)

    return value;
}

// One workgroup can cooperatively read adjacent worlds before its indirect
// branch reductions. Bytes outside an original load are only copied as bytes.
struct hip_staged_spatial_rows {
    unsigned* words;
    unsigned first_world;
    unsigned world_count;
    unsigned width;
};

inline CUDA_CALLABLE hip_staged_spatial_rows hip_stage_spatial_rows(
    const array_t<vec_t<6, float>>& source, const array_t<vec_t<6, float>>& dst,
    bool second, const array_t<int32>& starts, const array_t<int32>& bodies, const array_t<int32>& counts,
    const array_t<int32>& offsets, const launch_bounds_t<2>& dim)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(NDEBUG) && defined(__OPTIMIZE__) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS) && !defined(WP_VERIFY_FP) && !defined(__FAST_MATH__)
    // Accommodate the rows of up to 18 neighboring worlds with up to 96 elements each.
    constexpr unsigned capacity = 18 * 96;
    __shared__ unsigned words[6 * capacity];
    const unsigned branches = dim.shape[1];
    const unsigned width = source.shape[1];
    const size_t begin = size_t(blockIdx.x) * blockDim.x;
    const size_t dst_bytes = hip_dense_local_span<2>(dst);
    auto independent = [&](const auto& array, size_t bytes) {
        return hip_separate_local_spans(reinterpret_cast<size_t>(dst.data), dst_bytes,
                                        reinterpret_cast<size_t>(array.data), bytes);
    };
    if (!second && dim.coord_mult == 1 && branches && branches <= 32 && width && width <= 96
        && blockDim.x == 256 && blockDim.y == 1 && blockDim.z == 1 && gridDim.y == 1 && gridDim.z == 1
        && __builtin_amdgcn_wavefrontsize() == 32 && begin < dim.size && dim.size <= size_t(blockDim.x) * gridDim.x
        && source.shape[0] == dim.shape[0] && starts.shape[0] > int(branches)
        && independent(source, hip_dense_local_span<2>(source)) && independent(starts, hip_dense_local_span<1>(starts))
        && independent(bodies, hip_dense_local_span<1>(bodies)) && independent(counts, hip_dense_local_span<1>(counts))
        && independent(offsets, hip_dense_local_span<1>(offsets))) {
        const unsigned first = unsigned((begin + branches - 1) / branches);
        const size_t after = (begin + blockDim.x) / branches;
        const size_t last = after < dim.shape[0] ? after : dim.shape[0];
        if (last > first && (last - first) * width <= capacity) {
            // Only complete worlds participate. Every model branch is executed by
            // this workgroup for each such world. Prove every staged column is read.
            __shared__ unsigned covered;
            if (threadIdx.x < 32) {
                unsigned bits[3] = {};
                const unsigned branch = threadIdx.x;
                if (branch < branches) {
                    const int low = starts.data[branch], high = starts.data[branch + 1];
                    if (low >= 0 && high <= bodies.shape[0]) {
                        for (int i = low; i < high; ++i) {
                            const unsigned body = unsigned(bodies.data[i]);
                            if (body >= unsigned(counts.shape[0]) || body >= unsigned(offsets.shape[0]))
                                continue;
                            const int count = counts.data[body], column = offsets.data[body];
                            if (count <= 0 || unsigned(column) >= width || unsigned(count) > width - unsigned(column))
                                continue;
                            for (int j = 0; j < count; ++j) {
                                const unsigned k = unsigned(column + j);
                                bits[k / 32] |= 1u << (k % 32);
                            }
                        }
                    }
                }
                unsigned full = 1;
                #pragma unroll
                for (unsigned word = 0; word < 3; ++word) {
                    unsigned combined = bits[word];
                    #pragma unroll
                    for (unsigned step = 16; step; step /= 2)
                        combined |= __shfl_xor(combined, step, 32);
                    const unsigned remaining = width > word * 32 ? width - word * 32 : 0;
                    const unsigned required = remaining >= 32 ? ~0u : (1u << remaining) - 1u;
                    full &= combined == required;
                }
                if (branch == 0) covered = full;
            }
            __syncthreads();
            if (covered) {
                static_assert(sizeof(vec_t<6, float>) == 6 * sizeof(unsigned), "unexpected spatial vector layout");
                const unsigned world_count = unsigned(last - first);
                const auto* bytes = reinterpret_cast<const unsigned char*>(source.data) + size_t(first) * width * 24;
                for (unsigned i = threadIdx.x; i < 6 * world_count * width; i += blockDim.x)
                    __builtin_memcpy(words + i, bytes + size_t(i) * sizeof(unsigned), sizeof(unsigned));
                __syncthreads();
                return {words, first, world_count, width};
            }
        }
    }
#endif
    return {nullptr, 0, 0, 0};
}

inline CUDA_CALLABLE vec_t<6, float> hip_load_spatial_row(
    const hip_staged_spatial_rows& table, int row, int col, vec_t<6, float>* ptr,
    const array_t<vec_t<6, float>>& source, int ndim)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    if (table.words && unsigned(row) - table.first_world < table.world_count && unsigned(col) < table.width) {
        vec_t<6, float> value;
        __builtin_memcpy(&value, table.words + 6 * ((unsigned(row) - table.first_world) * table.width + unsigned(col)), sizeof(value));
        return value;
    }
#endif
    return load(ptr, source, ndim);
}

// Large dense passes on RDNA4 can read ahead without retaining each vector in the local cache.
template <unsigned N, bool AlwaysStream = false, typename A, typename Bounds>
inline CUDA_CALLABLE vec_t<N, float>
hip_load_streaming_vector(vec_t<N, float>* address, const A& source, int ndim, const Bounds& bounds)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    static_assert(!AlwaysStream || N == 6 || N == 10, "unconditional streaming is a six- or ten-component opt-in");
    // Array indexing has already resolved the actual strided element address.
    // Its components are contiguous even in an offset or transposed array.
    if (AlwaysStream || (bounds.coord_mult == 1 && bounds.size >= 262144
        && bounds.shape[0] == static_cast<unsigned>(source.shape[0])
        && bounds.shape[1] == static_cast<unsigned>(source.shape[1]) && source.strides[1] == sizeof(*address)
        && size_t(source.strides[0]) == size_t(source.shape[1]) * sizeof(*address))) {
        static_assert(N == 6 || N == 10, "expected a six- or ten-component float vector");
        using quad = unsigned __attribute__((ext_vector_type(4), aligned(4), may_alias));
        using pair = unsigned __attribute__((ext_vector_type(2), aligned(4), may_alias));
        vec_t<N, float> value;
        auto* dst = reinterpret_cast<unsigned char*>(&value);
        auto* src = reinterpret_cast<const unsigned char*>(address);
        for (unsigned i = 0; i < N / 4; ++i) {
            const quad word = __builtin_nontemporal_load(reinterpret_cast<const quad*>(src + 16 * i));
            __builtin_memcpy(dst + 16 * i, &word, sizeof(word));
        }
        const pair tail = __builtin_nontemporal_load(reinterpret_cast<const pair*>(src + 16 * (N / 4)));
        __builtin_memcpy(dst + 16 * (N / 4), &tail, sizeof(tail));
        FP_VERIFY_FWD(value)
        return value;
    }
#endif
    return load(address, source, ndim);
}

// where() overload for array condition - returns a if array.data is non-null, otherwise returns b
template <typename T1, typename T2> CUDA_CALLABLE inline T2 where(const array_t<T1>& arr, const T2& a, const T2& b)
{
    return arr.data ? a : b;
}

template <typename T1, typename T2>
CUDA_CALLABLE inline void adj_where(
    const array_t<T1>& arr,
    const T2& a,
    const T2& b,
    const array_t<T1>& adj_cond,
    T2& adj_a,
    T2& adj_b,
    const T2& adj_ret
)
{
    if (arr.data)
        adj_a += adj_ret;
    else
        adj_b += adj_ret;
}

// stub for the case where we have an nested array inside a struct and
// atomic add the whole struct onto an array (e.g.: during backwards pass)
template <typename T> CUDA_CALLABLE inline void atomic_add(array_t<T>*, array_t<T>) { }

// stub for the case where we have an indexed array inside a struct and
// atomic add the whole struct onto an array (e.g.: during backwards pass)
template <typename T> CUDA_CALLABLE inline void atomic_add(indexedarray_t<T>*, indexedarray_t<T>) { }

// for float and vector types this is just an alias for an atomic add
template <typename T> CUDA_CALLABLE inline void adj_atomic_add(T* buf, T value) { atomic_add(buf, value); }


// for integral types we do not accumulate gradients
CUDA_CALLABLE inline void adj_atomic_add(int8* buf, int8 value) { }
CUDA_CALLABLE inline void adj_atomic_add(uint8* buf, uint8 value) { }
CUDA_CALLABLE inline void adj_atomic_add(int16* buf, int16 value) { }
CUDA_CALLABLE inline void adj_atomic_add(uint16* buf, uint16 value) { }
CUDA_CALLABLE inline void adj_atomic_add(int32* buf, int32 value) { }
CUDA_CALLABLE inline void adj_atomic_add(uint32* buf, uint32 value) { }
CUDA_CALLABLE inline void adj_atomic_add(int64* buf, int64 value) { }
CUDA_CALLABLE inline void adj_atomic_add(uint64* buf, uint64 value) { }

CUDA_CALLABLE inline void adj_atomic_add(bool* buf, bool value) { }

// only generate gradients for T types
template <typename T>
inline CUDA_CALLABLE void
adj_address(const array_t<T>& buf, int i, const array_t<T>& adj_buf, int adj_i, const T& adj_output)
{
    if (adj_buf.data)
        adj_atomic_add(&index(adj_buf, i), adj_output);
    else if (buf.grad)
        adj_atomic_add(&index_grad(buf, i), adj_output);
}
template <typename T>
inline CUDA_CALLABLE void
adj_address(const array_t<T>& buf, int i, int j, const array_t<T>& adj_buf, int adj_i, int adj_j, const T& adj_output)
{
    if (adj_buf.data)
        adj_atomic_add(&index(adj_buf, i, j), adj_output);
    else if (buf.grad)
        adj_atomic_add(&index_grad(buf, i, j), adj_output);
}
template <typename T>
inline CUDA_CALLABLE void adj_address(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    const T& adj_output
)
{
    if (adj_buf.data)
        adj_atomic_add(&index(adj_buf, i, j, k), adj_output);
    else if (buf.grad)
        adj_atomic_add(&index_grad(buf, i, j, k), adj_output);
}
template <typename T>
inline CUDA_CALLABLE void adj_address(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    int l,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    const T& adj_output
)
{
    if (adj_buf.data)
        adj_atomic_add(&index(adj_buf, i, j, k, l), adj_output);
    else if (buf.grad)
        adj_atomic_add(&index_grad(buf, i, j, k, l), adj_output);
}

template <typename T>
inline CUDA_CALLABLE void
adj_array_store(const array_t<T>& buf, int i, T value, const array_t<T>& adj_buf, int adj_i, T& adj_value)
{
    if (adj_buf.data) {
        T& g = index(adj_buf, i);
        adj_value += g;

        // Only zero if adj_buf aliases buf.grad (standard Warp Tape case)
        // and retain_grad is not set on the forward array.
        // Skip zeroing for external gradient buffers passed via adj_inputs,
        // since the caller owns them and may need to preserve accumulated gradients.
        if (buf.grad && adj_buf.data == buf.grad && !(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    } else if (buf.grad) {
        // No explicit adjoint passed (adj_buf is null), fall back to buf.grad.
        T& g = index_grad(buf, i);
        adj_value += g;
        if (!(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    }

    FP_VERIFY_ADJ_1(value, adj_value)
}

// Slot-level array-store adjoint for composite-component writes.
// ``access`` maps an array element to the overwritten slot.
template <typename T, typename Accessor, typename AdjSlot, typename... Ints>
inline CUDA_CALLABLE void adj_array_store_slot(
    const array_t<T>& buf, const array_t<T>& adj_buf, AdjSlot& adj_value, Accessor access, Ints... indices
)
{
    if (adj_buf.data) {
        AdjSlot& slot = access(index(adj_buf, indices...));
        adj_value += slot;
        if (buf.grad && adj_buf.data == buf.grad && !(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            slot = AdjSlot {};
    } else if (buf.grad) {
        AdjSlot& slot = access(index_grad(buf, indices...));
        adj_value += slot;
        if (!(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            slot = AdjSlot {};
    }

    FP_VERIFY_ADJ_SLOT(adj_value)
}

template <typename T, typename Accessor, typename AdjSlot, typename... Ints>
inline CUDA_CALLABLE void adj_array_atomic_add_slot(
    const array_t<T>& buf, const array_t<T>& adj_buf, AdjSlot& adj_value, Accessor access, Ints... indices
)
{
    if (adj_buf.data) {
        adj_value += access(index(adj_buf, indices...));
    } else if (buf.grad) {
        adj_value += access(index_grad(buf, indices...));
    }

    FP_VERIFY_ADJ_SLOT(adj_value)
}

template <typename T, typename Accessor, typename AdjSlot, typename... Ints>
inline CUDA_CALLABLE void adj_array_atomic_sub_slot(
    const array_t<T>& buf, const array_t<T>& adj_buf, AdjSlot& adj_value, Accessor access, Ints... indices
)
{
    if (adj_buf.data) {
        adj_value -= access(index(adj_buf, indices...));
    } else if (buf.grad) {
        adj_value -= access(index_grad(buf, indices...));
    }

    FP_VERIFY_ADJ_SLOT(adj_value)
}

template <typename T, typename Accessor, typename AdjSlot, typename... Ints>
inline CUDA_CALLABLE void adj_array_atomic_and_slot(
    const array_t<T>& buf, const array_t<T>& adj_buf, AdjSlot& adj_value, Accessor access, Ints... indices
)
{
    // Bitwise integer atomics are intentionally non-differentiable.
}

template <typename T, typename Accessor, typename AdjSlot, typename... Ints>
inline CUDA_CALLABLE void adj_array_atomic_or_slot(
    const array_t<T>& buf, const array_t<T>& adj_buf, AdjSlot& adj_value, Accessor access, Ints... indices
)
{
    // Bitwise integer atomics are intentionally non-differentiable.
}

template <typename T, typename Accessor, typename AdjSlot, typename... Ints>
inline CUDA_CALLABLE void adj_array_atomic_xor_slot(
    const array_t<T>& buf, const array_t<T>& adj_buf, AdjSlot& adj_value, Accessor access, Ints... indices
)
{
    // Bitwise integer atomics are intentionally non-differentiable.
}

template <typename T>
inline CUDA_CALLABLE void adj_array_store(
    const array_t<T>& buf, int i, int j, T value, const array_t<T>& adj_buf, int adj_i, int adj_j, T& adj_value
)
{
    if (adj_buf.data) {
        T& g = index(adj_buf, i, j);
        adj_value += g;
        if (buf.grad && adj_buf.data == buf.grad && !(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    } else if (buf.grad) {
        T& g = index_grad(buf, i, j);
        adj_value += g;
        if (!(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    }

    FP_VERIFY_ADJ_2(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_array_store(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value
)
{
    if (adj_buf.data) {
        T& g = index(adj_buf, i, j, k);
        adj_value += g;
        if (buf.grad && adj_buf.data == buf.grad && !(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    } else if (buf.grad) {
        T& g = index_grad(buf, i, j, k);
        adj_value += g;
        if (!(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    }

    FP_VERIFY_ADJ_3(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_array_store(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value
)
{
    if (adj_buf.data) {
        T& g = index(adj_buf, i, j, k, l);
        adj_value += g;
        if (buf.grad && adj_buf.data == buf.grad && !(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    } else if (buf.grad) {
        T& g = index_grad(buf, i, j, k, l);
        adj_value += g;
        if (!(buf.flags & ARRAY_FLAG_RETAIN_GRAD))
            g = T {};
    }

    FP_VERIFY_ADJ_4(value, adj_value)
}

template <typename T> inline CUDA_CALLABLE void adj_store(const T* address, T value, const T& adj_address, T& adj_value)
{
    // nop; generic store() operations are not differentiable, only array_store() is
    FP_VERIFY_ADJ(value, adj_value)
}

template <typename T> inline CUDA_CALLABLE void adj_load(const T* address, const T& adj_address, T& adj_value)
{
    // nop; generic load() operations are not differentiable
}

template <typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const array_t<T>& buf, int i, T value, const array_t<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value += index(adj_buf, i);
    else if (buf.grad)
        adj_value += index_grad(buf, i);

    FP_VERIFY_ADJ_1(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const array_t<T>& buf,
    int i,
    int j,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value += index(adj_buf, i, j);
    else if (buf.grad)
        adj_value += index_grad(buf, i, j);

    FP_VERIFY_ADJ_2(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value += index(adj_buf, i, j, k);
    else if (buf.grad)
        adj_value += index_grad(buf, i, j, k);

    FP_VERIFY_ADJ_3(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value += index(adj_buf, i, j, k, l);
    else if (buf.grad)
        adj_value += index_grad(buf, i, j, k, l);

    FP_VERIFY_ADJ_4(value, adj_value)
}

template <typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const array_t<T>& buf, int i, T value, const array_t<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value -= index(adj_buf, i);
    else if (buf.grad)
        adj_value -= index_grad(buf, i);

    FP_VERIFY_ADJ_1(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const array_t<T>& buf,
    int i,
    int j,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value -= index(adj_buf, i, j);
    else if (buf.grad)
        adj_value -= index_grad(buf, i, j);

    FP_VERIFY_ADJ_2(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value -= index(adj_buf, i, j, k);
    else if (buf.grad)
        adj_value -= index_grad(buf, i, j, k);

    FP_VERIFY_ADJ_3(value, adj_value)
}
template <typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const array_t<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const array_t<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_value -= index(adj_buf, i, j, k, l);
    else if (buf.grad)
        adj_value -= index_grad(buf, i, j, k, l);

    FP_VERIFY_ADJ_4(value, adj_value)
}

// generic array types that do not support gradient computation (indexedarray, etc.)
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_address(const A1<T>& buf, int i, const A2<T>& adj_buf, int adj_i, const T& adj_output)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_address(const A1<T>& buf, int i, int j, const A2<T>& adj_buf, int adj_i, int adj_j, const T& adj_output)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_address(
    const A1<T>& buf, int i, int j, int k, const A2<T>& adj_buf, int adj_i, int adj_j, int adj_k, const T& adj_output
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_address(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    const T& adj_output
)
{
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_array_store(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_array_store(const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_array_store(
    const A1<T>& buf, int i, int j, int k, T value, const A2<T>& adj_buf, int adj_i, int adj_j, int adj_k, T& adj_value
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_array_store(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value
)
{
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_add(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_add(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_sub(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_sub(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
}

// generic handler for scalar values
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_min(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i), &index(adj_buf, i), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i), &index_grad(buf, i), value, adj_value);

    FP_VERIFY_ADJ_1(value, adj_value)
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_min(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i, j), &index(adj_buf, i, j), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i, j), &index_grad(buf, i, j), value, adj_value);

    FP_VERIFY_ADJ_2(value, adj_value)
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_min(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i, j, k), &index(adj_buf, i, j, k), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i, j, k), &index_grad(buf, i, j, k), value, adj_value);

    FP_VERIFY_ADJ_3(value, adj_value)
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_min(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i, j, k, l), &index(adj_buf, i, j, k, l), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i, j, k, l), &index_grad(buf, i, j, k, l), value, adj_value);

    FP_VERIFY_ADJ_4(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_max(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i), &index(adj_buf, i), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i), &index_grad(buf, i), value, adj_value);

    FP_VERIFY_ADJ_1(value, adj_value)
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_max(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i, j), &index(adj_buf, i, j), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i, j), &index_grad(buf, i, j), value, adj_value);

    FP_VERIFY_ADJ_2(value, adj_value)
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_max(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i, j, k), &index(adj_buf, i, j, k), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i, j, k), &index_grad(buf, i, j, k), value, adj_value);

    FP_VERIFY_ADJ_3(value, adj_value)
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_max(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_minmax(&index(buf, i, j, k, l), &index(adj_buf, i, j, k, l), value, adj_value);
    else if (buf.grad)
        adj_atomic_minmax(&index(buf, i, j, k, l), &index_grad(buf, i, j, k, l), value, adj_value);

    FP_VERIFY_ADJ_4(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_cas(
    const A1<T>& buf,
    int i,
    T compare,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    T& adj_compare,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_cas(&index(buf, i), compare, value, &index(adj_buf, i), adj_compare, adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_cas(&index(buf, i), compare, value, &index_grad(buf, i), adj_compare, adj_value, adj_ret);

    FP_VERIFY_ADJ_1(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_cas(
    const A1<T>& buf,
    int i,
    int j,
    T compare,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    T& adj_compare,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_cas(&index(buf, i, j), compare, value, &index(adj_buf, i, j), adj_compare, adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_cas(&index(buf, i, j), compare, value, &index_grad(buf, i, j), adj_compare, adj_value, adj_ret);

    FP_VERIFY_ADJ_2(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_cas(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T compare,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_compare,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_cas(&index(buf, i, j, k), compare, value, &index(adj_buf, i, j, k), adj_compare, adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_cas(
            &index(buf, i, j, k), compare, value, &index_grad(buf, i, j, k), adj_compare, adj_value, adj_ret
        );

    FP_VERIFY_ADJ_3(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_cas(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T compare,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_compare,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_cas(
            &index(buf, i, j, k, l), compare, value, &index(adj_buf, i, j, k, l), adj_compare, adj_value, adj_ret
        );
    else if (buf.grad)
        adj_atomic_cas(
            &index(buf, i, j, k, l), compare, value, &index_grad(buf, i, j, k, l), adj_compare, adj_value, adj_ret
        );

    FP_VERIFY_ADJ_4(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_exch(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
    if (adj_buf.data)
        adj_atomic_exch(&index(buf, i), value, &index(adj_buf, i), adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_exch(&index(buf, i), value, &index_grad(buf, i), adj_value, adj_ret);

    FP_VERIFY_ADJ_1(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_exch(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_exch(&index(buf, i, j), value, &index(adj_buf, i, j), adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_exch(&index(buf, i, j), value, &index_grad(buf, i, j), adj_value, adj_ret);

    FP_VERIFY_ADJ_2(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_exch(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_exch(&index(buf, i, j, k), value, &index(adj_buf, i, j, k), adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_exch(&index(buf, i, j, k), value, &index_grad(buf, i, j, k), adj_value, adj_ret);

    FP_VERIFY_ADJ_3(value, adj_value)
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_exch(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
    if (adj_buf.data)
        adj_atomic_exch(&index(buf, i, j, k, l), value, &index(adj_buf, i, j, k, l), adj_value, adj_ret);
    else if (buf.grad)
        adj_atomic_exch(&index(buf, i, j, k, l), value, &index_grad(buf, i, j, k, l), adj_value, adj_ret);

    FP_VERIFY_ADJ_4(value, adj_value)
}

// for bitwise operations we do not accumulate gradients
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_and(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_and(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_and(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_and(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_or(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_or(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_or(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_or(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
}

template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void
adj_atomic_xor(const A1<T>& buf, int i, T value, const A2<T>& adj_buf, int adj_i, T& adj_value, const T& adj_ret)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_xor(
    const A1<T>& buf, int i, int j, T value, const A2<T>& adj_buf, int adj_i, int adj_j, T& adj_value, const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_xor(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    T& adj_value,
    const T& adj_ret
)
{
}
template <template <typename> class A1, template <typename> class A2, typename T>
inline CUDA_CALLABLE void adj_atomic_xor(
    const A1<T>& buf,
    int i,
    int j,
    int k,
    int l,
    T value,
    const A2<T>& adj_buf,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    T& adj_value,
    const T& adj_ret
)
{
}


template <template <typename> class A, typename T> CUDA_CALLABLE inline int len(const A<T>& a) { return a.shape[0]; }

}  // namespace wp

#include "fabric.h"
