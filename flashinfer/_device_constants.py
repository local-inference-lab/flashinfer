"""Shared allocator and cache for constants retained by FlashInfer kernels."""

from _flashinfer_device_constants import (
    ConstantAllocator as ConstantAllocator,
    DeviceConstantScope as DeviceConstantScope,
    active_scope as active_scope,
    allocate_constant as allocate_constant,
    clear_device_constants as clear_device_constants,
    copy_to_device_constant as copy_to_device_constant,
    device_constant_snapshot as device_constant_snapshot,
    get_device_constant as get_device_constant,
    lookup_device_constant as lookup_device_constant,
    normalize_device as normalize_device,
    persistent_constant_allocator as persistent_constant_allocator,
    __all__ as __all__,
)
