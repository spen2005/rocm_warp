# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

import warp
import warp._src.context

if TYPE_CHECKING:
    import paddle
    from paddle.base.libpaddle import CPUPlace, CUDAPinnedPlace, CUDAPlace, Place


def _check_paddle_gpu_backend(device):
    if device.is_cuda:
        import paddle  # noqa: PLC0415

        is_hip = paddle.device.is_compiled_with_rocm()
        if device.is_hip != is_hip or not (is_hip or paddle.device.is_compiled_with_cuda()):
            raise RuntimeError(f"Paddle and Warp use different GPU backends for {device}")
    return device


# return the warp device corresponding to a paddle device
def device_from_paddle(paddle_device: Place | CPUPlace | CUDAPinnedPlace | CUDAPlace | str) -> warp._src.context.Device:
    """Return the Warp device corresponding to a Paddle device.

    Args:
        paddle_device (`Place`, `CPUPlace`, `CUDAPinnedPlace`, `CUDAPlace`, or `str`): Paddle device identifier

    Raises:
        RuntimeError: Paddle device does not have a corresponding Warp device
    """
    if warp._src.context.runtime is None:
        warp.init()
    if type(paddle_device) is str:
        if paddle_device.startswith("gpu:"):
            paddle_device = paddle_device.replace("gpu:", "cuda:")
        warp_device = warp._src.context.runtime.device_map.get(paddle_device)
        if warp_device is not None:
            return _check_paddle_gpu_backend(warp_device)
        elif paddle_device == "gpu":
            return _check_paddle_gpu_backend(warp._src.context.runtime.get_current_cuda_device())
        else:
            raise RuntimeError(f"Unsupported Paddle device {paddle_device}")
    else:
        try:
            from paddle.base.libpaddle import CPUPlace, CUDAPinnedPlace, CUDAPlace, Place  # noqa: PLC0415

            if isinstance(paddle_device, Place):
                if paddle_device.is_gpu_place():
                    return _check_paddle_gpu_backend(warp.get_cuda_device(paddle_device.gpu_device_id()))
                elif paddle_device.is_cpu_place() or paddle_device.is_cuda_pinned_place():
                    return warp._src.context.runtime.cpu_device
                else:
                    raise RuntimeError(f"Unsupported Paddle device type {paddle_device}")
            elif isinstance(paddle_device, (CPUPlace, CUDAPinnedPlace)):
                return warp._src.context.runtime.cpu_device
            elif isinstance(paddle_device, CUDAPlace):
                return _check_paddle_gpu_backend(warp.get_cuda_device(paddle_device.get_device_id()))
            else:
                raise RuntimeError(f"Unsupported Paddle device type {paddle_device}")
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("Please install paddlepaddle first.") from e
        except Exception as e:
            if not isinstance(paddle_device, (Place, CPUPlace, CUDAPinnedPlace, CUDAPlace)):
                raise TypeError(
                    "device_from_paddle() received an invalid argument - "
                    f"got {paddle_device}({type(paddle_device)}), but expected one of:\n"
                    "* paddle.base.libpaddle.Place\n"
                    "* paddle.CPUPlace\n"
                    "* paddle.CUDAPinnedPlace\n"
                    "* paddle.CUDAPlace or 'gpu' or 'gpu:x'(x means device id)"
                ) from e
            raise


def device_to_paddle(warp_device: warp.DeviceLike) -> str:
    """Return the Paddle device string corresponding to a Warp device.

    Args:
        warp_device: An identifier that can be resolved to a :class:`warp._src.context.Device`.

    Raises:
        RuntimeError: The Warp device is not compatible with PyPaddle.
    """
    device = _check_paddle_gpu_backend(warp.get_device(warp_device))
    if device.is_cpu or device.is_primary:
        return str(device).replace("cuda", "gpu")
    elif device.is_cuda and device.is_uva:
        # it's not a primary context, but paddle can access the data ptr directly thanks to UVA
        return f"gpu:{device.ordinal}"
    raise RuntimeError(f"Warp device {device} is not compatible with paddle")


def dtype_to_paddle(warp_dtype):
    """Return the Paddle dtype corresponding to a Warp dtype.

    Args:
        warp_dtype: A Warp data type that has a corresponding ``paddle.dtype``.
            ``warp.uint16``, ``warp.uint32``, and ``warp.uint64`` are mapped
            to the signed integer ``paddle.dtype`` of the same width.
    Raises:
        TypeError: Unable to find a corresponding PyPaddle data type.
    """
    # initialize lookup table on first call to defer paddle import
    if dtype_to_paddle.type_map is None:
        import paddle  # noqa: PLC0415

        dtype_to_paddle.type_map = {
            warp.float16: paddle.float16,
            warp.float32: paddle.float32,
            warp.float64: paddle.float64,
            warp.int8: paddle.int8,
            warp.int16: paddle.int16,
            warp.int32: paddle.int32,
            warp.int64: paddle.int64,
            warp.uint8: paddle.uint8,
            warp.bool: paddle.bool,
            # paddle doesn't support unsigned ints bigger than 8 bits
            warp.uint16: paddle.int16,
            warp.uint32: paddle.int32,
            warp.uint64: paddle.int64,
        }

    paddle_dtype = dtype_to_paddle.type_map.get(warp_dtype)
    if paddle_dtype is not None:
        return paddle_dtype
    else:
        raise TypeError(f"Cannot convert {warp_dtype} to a Paddle type")


def dtype_from_paddle(paddle_dtype):
    """Return the Warp dtype corresponding to a Paddle dtype.

    Args:
        paddle_dtype: A ``paddle.dtype`` that has a corresponding Warp data type.
            Currently ``paddle.bfloat16``, ``paddle.complex64``, and
            ``paddle.complex128`` are not supported.

    Raises:
        TypeError: Unable to find a corresponding Warp data type.
    """
    # initialize lookup table on first call to defer paddle import
    if dtype_from_paddle.type_map is None:
        import paddle  # noqa: PLC0415

        dtype_from_paddle.type_map = {
            paddle.float16: warp.float16,
            paddle.float32: warp.float32,
            paddle.float64: warp.float64,
            paddle.int8: warp.int8,
            paddle.int16: warp.int16,
            paddle.int32: warp.int32,
            paddle.int64: warp.int64,
            paddle.uint8: warp.uint8,
            paddle.bool: warp.bool,
            # currently unsupported by Warp
            # paddle.bfloat16:
            # paddle.complex64:
            # paddle.complex128:
        }

    warp_dtype = dtype_from_paddle.type_map.get(paddle_dtype)

    if warp_dtype is not None:
        return warp_dtype
    else:
        raise TypeError(f"Cannot convert {paddle_dtype} to a Warp type")


def dtype_is_compatible(paddle_dtype: paddle.dtype, warp_dtype) -> bool:
    """Evaluate whether the given paddle dtype is compatible with the given Warp dtype."""
    # initialize lookup table on first call to defer paddle import
    if dtype_is_compatible.compatible_sets is None:
        import paddle  # noqa: PLC0415

        dtype_is_compatible.compatible_sets = {
            paddle.float64: {warp.float64},
            paddle.float32: {warp.float32},
            paddle.float16: {warp.float16},
            # allow aliasing integer tensors as signed or unsigned integer arrays
            paddle.int64: {warp.int64, warp.uint64},
            paddle.int32: {warp.int32, warp.uint32},
            paddle.int16: {warp.int16, warp.uint16},
            paddle.int8: {warp.int8, warp.uint8},
            paddle.uint8: {warp.uint8, warp.int8},
            paddle.bool: {warp.bool, warp.uint8, warp.int8},
            # currently unsupported by Warp
            # paddle.bfloat16:
            # paddle.complex64:
            # paddle.complex128:
        }

    compatible_set = dtype_is_compatible.compatible_sets.get(paddle_dtype)

    if compatible_set is not None:
        if warp_dtype in compatible_set:
            return True
        # check if it's a vector or matrix type
        if hasattr(warp_dtype, "_wp_scalar_type_"):
            return warp_dtype._wp_scalar_type_ in compatible_set

    return False


# lookup tables initialized when needed
dtype_from_paddle.type_map = None
dtype_to_paddle.type_map = None
dtype_is_compatible.compatible_sets = None


# wrap a paddle tensor to a wp array, data is not copied
def from_paddle(
    t: paddle.Tensor,
    dtype: type | None = None,
    requires_grad: bool | None = None,
    grad: paddle.Tensor | None = None,
    return_ctype: bool = False,
    retain_grad: bool = False,
) -> warp.array:
    """Convert a Paddle tensor to a Warp array without copying the data.

    Args:
        t (paddle.Tensor): The paddle tensor to wrap.
        dtype: The target data type of the resulting Warp array. Defaults to the tensor value type mapped to a Warp array value type.
        requires_grad (bool): Whether the resulting array should wrap the tensor's gradient, if it exists (the grad tensor will be allocated otherwise). Defaults to the tensor's `requires_grad` value.
        grad (paddle.Tensor): The grad attached to given tensor. Defaults to None.
        return_ctype (bool): Whether to return a low-level array descriptor instead of a ``warp.array`` object (faster).  The descriptor can be passed to Warp kernels.
        retain_grad (bool): Whether to preserve gradients during backward instead of zeroing after read.

    Returns:
        warp.array: The wrapped array or array descriptor.
    """
    device = device_from_paddle(t.place)
    if dtype is None:
        dtype = dtype_from_paddle(t.dtype)
    elif not dtype_is_compatible(t.dtype, dtype):
        raise RuntimeError(f"Cannot convert Paddle type {t.dtype} to Warp type {dtype}")

    # get size of underlying data type to compute strides
    ctype_size = ctypes.sizeof(dtype._type_)

    shape = tuple(t.shape)
    strides = tuple(s * ctype_size for s in t.strides)

    # if target is a vector or matrix type
    # then check if trailing dimensions match
    # the target type and update the shape
    if hasattr(dtype, "_shape_"):
        dtype_shape = dtype._shape_
        dtype_dims = len(dtype._shape_)
        # ensure inner shape matches
        if dtype_dims > len(shape) or dtype_shape != shape[-dtype_dims:]:
            raise RuntimeError(
                f"Could not convert Paddle tensor with shape {shape} to Warp array with dtype={dtype}, ensure that source inner shape is {dtype_shape}"
            )
        # ensure inner strides are contiguous
        if strides[-1] != ctype_size or (dtype_dims > 1 and strides[-2] != ctype_size * dtype_shape[-1]):
            raise RuntimeError(
                f"Could not convert Paddle tensor with shape {shape} to Warp array with dtype={dtype}, because the source inner strides are not contiguous"
            )
        # trim shape and strides
        shape = tuple(shape[:-dtype_dims]) or (1,)
        strides = tuple(strides[:-dtype_dims]) or (ctype_size,)

    # gradient
    # - if return_ctype is False, we set `grad` to a wp.array or None
    # - if return_ctype is True, we set `grad_ptr` and set `grad` as the owner (wp.array or paddle.Tensor)
    requires_grad = (not t.stop_gradient) if requires_grad is None else requires_grad
    grad_ptr = 0
    if grad is not None:
        grad_device = grad.device if isinstance(grad, warp.array) else device_from_paddle(grad.place)
        if grad_device != device:
            raise RuntimeError(f"Gradient device must match array device, expected {device} but got {grad_device}")
        if isinstance(grad, warp.array):
            if return_ctype:
                if grad.strides != strides:
                    raise RuntimeError(
                        f"Gradient strides must match array strides, expected {strides} but got {grad.strides}"
                    )
                grad_ptr = grad.ptr
        else:
            # assume grad is a paddle.Tensor
            if return_ctype:
                if t.strides != grad.strides:
                    raise RuntimeError(
                        f"Gradient strides must match array strides, expected {t.strides} but got {grad.strides}"
                    )
                grad_ptr = grad.data_ptr()
            else:
                grad = from_paddle(grad, dtype=dtype, requires_grad=False)
    elif requires_grad:
        # wrap the tensor gradient, allocate if necessary
        if t.grad is not None:
            if return_ctype:
                grad = t.grad
                if device_from_paddle(grad.place) != device:
                    raise RuntimeError(f"Gradient device must match array device {device}")
                if t.strides != grad.strides:
                    raise RuntimeError(
                        f"Gradient strides must match array strides, expected {t.strides} but got {grad.strides}"
                    )
                grad_ptr = grad.data_ptr()
            else:
                grad = from_paddle(t.grad, dtype=dtype, requires_grad=False)
        else:
            # allocate a zero-filled gradient if it doesn't exist
            # Note: we use Warp to allocate the shared gradient with compatible strides
            grad = warp.zeros(dtype=dtype, shape=shape, strides=strides, device=device)
            # use .grad_ for zero-copy
            t.grad_ = to_paddle(grad, requires_grad=False)
            grad_ptr = grad.ptr

    if return_ctype:
        ptr = t.data_ptr()

        # create array descriptor
        array_ctype = warp._src.types.array_t(ptr, grad_ptr, len(shape), shape, strides)

        # keep data and gradient alive
        array_ctype._ref = t
        array_ctype._gradref = grad

        return array_ctype

    else:
        pinned = False
        if device.is_cpu and t.place.is_cuda_pinned_place():
            import paddle  # noqa: PLC0415

            pinned = paddle.device.is_compiled_with_rocm() == warp._src.context.runtime.is_hip
        a = warp.array(
            ptr=t.data_ptr(),
            pinned=pinned,
            dtype=dtype,
            shape=shape,
            strides=strides,
            device=device,
            copy=False,
            grad=grad,
            requires_grad=requires_grad,
            retain_grad=retain_grad,
        )

        # save a reference to the source tensor, otherwise it may get deallocated
        a._tensor = t

        return a


def _to_paddle_dlpack(a, paddle):
    from warp._src.dlpack import DLDeviceType, DLManagedTensor, PyCapsule_GetPointer, _c_str_dltensor  # noqa: PLC0415

    if a.device.is_hip:
        # Paddle's HIP build calls its GPU place CUDAPlace, even in its DLPack
        # importer. Adapt the private capsule only after verifying both backends.
        stream = paddle.device.current_stream(f"gpu:{a.device.ordinal}")
        capsule = a.__dlpack__(stream=stream.stream_base.cuda_stream or 0)
        get_device = getattr(paddle.base.core, "place_to_dl_device", None)
        device_type = get_device(paddle.CUDAPlace(a.device.ordinal))[0] if get_device else DLDeviceType.kDLCUDA
    elif a.pinned:
        capsule = warp.to_dlpack(a)
        # Pinned storage is still CPU-accessible to a CPU-only or foreign GPU build.
        same_backend = (
            paddle.device.is_compiled_with_rocm()
            if warp._src.context.runtime.is_hip
            else paddle.device.is_compiled_with_cuda()
        )
        device_type = DLDeviceType.kDLCUDAHost if same_backend else DLDeviceType.kDLCPU
    else:
        return paddle.utils.dlpack.from_dlpack(warp.to_dlpack(a))

    tensor = DLManagedTensor.from_address(PyCapsule_GetPointer(capsule, _c_str_dltensor))
    tensor.dl_tensor.device.device_type = int(device_type)
    return paddle.utils.dlpack.from_dlpack(capsule)


def to_paddle(a: warp.array, requires_grad: bool | None = None) -> paddle.Tensor:
    """Convert a Warp array to a Paddle tensor without copying the data.

    Args:
        a: The Warp array to convert.
        requires_grad: Whether the resulting tensor should convert the array's
          gradient, if it exists, to a grad tensor. Defaults to the array's
          ``requires_grad`` value.

    Returns:
        The converted tensor.
    """
    import paddle  # noqa: PLC0415
    import paddle.utils.dlpack  # noqa: PLC0415

    if requires_grad is None:
        requires_grad = a.requires_grad

    # Paddle does not support structured arrays
    if isinstance(a.dtype, warp._src.codegen.Struct):
        raise RuntimeError("Cannot convert structured Warp arrays to Paddle.")

    device_to_paddle(a.device)
    t = _to_paddle_dlpack(a, paddle)
    t.stop_gradient = not requires_grad
    if requires_grad and a.requires_grad:
        # Keep the Warp and Paddle gradient buffers shared.
        t.grad_ = _to_paddle_dlpack(a.grad, paddle)
    return t


def stream_from_paddle(stream_or_device=None):
    """Convert from a Paddle CUDA stream to a Warp CUDA stream."""
    import paddle  # noqa: PLC0415

    if isinstance(stream_or_device, paddle.device.Stream):
        stream = stream_or_device
    else:
        # Resolve the backend before asking Paddle for a native stream.
        device_from_paddle(paddle.device.get_device() if stream_or_device is None else stream_or_device)
        stream = paddle.device.current_stream(stream_or_device)

    device = device_from_paddle(stream.device)

    warp_stream = warp.Stream(device, cuda_stream=stream.stream_base.cuda_stream)

    # save a reference to the source stream, otherwise it may be destroyed
    warp_stream._paddle_stream = stream

    return warp_stream
