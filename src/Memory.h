// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>

// What backends that keep a copy of host memory for the device (WebGPU:
// see Mirror in WebGPU.cpp) are told: memory the device may use, and what
// the host changed of it. No-ops with other backends. (Also declared in
// fake/cuda.h, whose memory functions call them.)
extern "C"
{
    // hostWritable: the host may write it without saying (it is compared
    // with what was uploaded)
    void fakeOwlMemoryAllocated(const void* p, size_t n, int hostWritable);
    void fakeOwlMemoryReleased(const void* p);
    void fakeOwlMemoryChanged(const void* p, size_t n);
    // The host is about to read it
    void fakeOwlMemoryRead(const void* p, size_t n);

    // Device memory: host memory, aligned as CUDA's; from the Metal
    // backend's arena (see there), from the C library with other backends.
    // nullptr: out of memory
    void* fakeOwlDeviceAlloc(size_t n);
    void fakeOwlDeviceFree(void* p);
}
