"""Compatibility exports for FlashInfer's shared device-constant allocator."""

from flashinfer._device_constants import (
    ConstantAllocator,
    DeviceConstantScope,
    active_scope,
    allocate_constant,
    clear_device_constants,
    copy_to_device_constant,
    device_constant_snapshot,
    get_device_constant,
    lookup_device_constant,
    normalize_device,
    persistent_constant_allocator,
)

__all__ = [
    "ConstantAllocator",
    "DeviceConstantScope",
    "active_scope",
    "allocate_constant",
    "clear_device_constants",
    "copy_to_device_constant",
    "device_constant_snapshot",
    "get_device_constant",
    "lookup_device_constant",
    "normalize_device",
    "persistent_constant_allocator",
]
