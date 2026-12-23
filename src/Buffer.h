// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include <owl/owl_host.h>

#include "Resource.h"

namespace fake
{
    struct Buffer : ContextResource
    {
        enum Type { BtHostBuffer, BtDeviceBuffer, };

        Buffer() = default;
        Buffer(OWLDataType dataType, std::size_t numElems);
        virtual ~Buffer();

        virtual void resize(std::size_t newNumElems) = 0;
        virtual void upload(const void* hostPtr, std::size_t offset, std::size_t numBytes) = 0;
        virtual size_t getSizeInBytes() = 0;
        virtual const void* getPointer() = 0;

        void* dataPtr = nullptr;
        OWLDataType dataType = OWL_INVALID_TYPE;
        std::size_t numElems = 0;
    };


    // HostBuffer
    class HostBuffer : public Buffer
    {
    public:
        // hostWritable: whether the host may write through the buffer's
        // pointer (not that of device buffers: it uploads to them, or
        // uses CUDA's functions)
        HostBuffer(OWLDataType dataType, std::size_t numElems, const void* init, bool hostWritable = true);
       ~HostBuffer();

        void resize(std::size_t newNumElems);
        void upload(const void* hostPtr, std::size_t offset, std::size_t numBytes);
        size_t getSizeInBytes();
        const void* getPointer();

    private:
        bool hostWritable;
    };

} // fake
