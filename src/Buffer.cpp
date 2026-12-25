// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "Buffer.h"
#include "DataType.h"
#include "Memory.h"
#include "Texture.h"

namespace fake
{
    static void* allocate(std::size_t numBytes)
    {
        void* p = fakeOwlDeviceAlloc(std::max<std::size_t>(numBytes, 1));
        if (p == nullptr)
            throw std::bad_alloc();
        return p;
    }

    Buffer::Buffer(OWLDataType dataType, std::size_t numElems)
        : dataType(dataType)
        , numElems(numElems)
    {
    }

    Buffer::~Buffer()
    {
    }



    HostBuffer::HostBuffer(OWLDataType dataType, std::size_t numElems, const void* init,
                           bool hostWritable)
        : Buffer(dataType, numElems)
        , hostWritable(hostWritable)
    {
        dataPtr = allocate(numElems * GetDataTypeInfo(dataType).sizeInBytes);
        fakeOwlMemoryAllocated(dataPtr, numElems * GetDataTypeInfo(dataType).sizeInBytes, hostWritable);

        if (init != nullptr)
        {
            upload(init, 0, numElems * GetDataTypeInfo(dataType).sizeInBytes);
        }
    }

    HostBuffer::~HostBuffer()
    {
        fakeOwlMemoryReleased(dataPtr);
        fakeOwlDeviceFree(dataPtr);
    }

    void HostBuffer::resize(std::size_t newNumElems)
    {
        std::size_t oldSizeInBytes = numElems * GetDataTypeInfo(dataType).sizeInBytes;
        std::size_t newSizeInBytes = newNumElems * GetDataTypeInfo(dataType).sizeInBytes;

        fakeOwlMemoryRead(dataPtr, std::min(oldSizeInBytes, newSizeInBytes));
        uint8_t* temp = new uint8_t[oldSizeInBytes];
        std::memcpy(temp, dataPtr, oldSizeInBytes);

        fakeOwlMemoryReleased(dataPtr);
        fakeOwlDeviceFree(dataPtr);
        dataPtr = allocate(newSizeInBytes);
        std::memcpy(dataPtr, temp, std::min(oldSizeInBytes, newSizeInBytes));
        fakeOwlMemoryAllocated(dataPtr, newSizeInBytes, hostWritable);

        delete[] temp;

        numElems = newNumElems;
    }

    void HostBuffer::upload(const void* hostPtr, std::size_t offset, std::size_t numBytes)
    {
        if (dataType == OWL_TEXTURE)
        {
            // First convert to handles
            std::vector<TextureHandle> handles(numElems);

            const Texture** textures = (const Texture**)((const uint8_t*)hostPtr + offset);

            for (std::size_t i = 0; i < numElems; ++i)
            {
                if (textures[i] != nullptr)
                    handles[i] = textures[i]->textureHandle;
                else
                    handles[i] = 0;
            }

            std::size_t sizeInBytes = numBytes == size_t(-1)
                    ? numElems * GetDataTypeInfo(dataType).sizeInBytes : numBytes;

            std::memcpy(dataPtr, handles.data(), sizeInBytes);
            fakeOwlMemoryChanged(dataPtr, sizeInBytes);
        }
        else
        {
            std::size_t sizeInBytes = numBytes == size_t(-1)
                    ? numElems * GetDataTypeInfo(dataType).sizeInBytes : numBytes;
            std::memcpy(dataPtr, (const uint8_t*)hostPtr + offset, sizeInBytes);
            fakeOwlMemoryChanged(dataPtr, sizeInBytes);
        }
    }

    size_t HostBuffer::getSizeInBytes()
    {
        return numElems * GetDataTypeInfo(dataType).sizeInBytes;
    }

    const void* HostBuffer::getPointer()
    {
        return dataPtr;
    }

} // fake
