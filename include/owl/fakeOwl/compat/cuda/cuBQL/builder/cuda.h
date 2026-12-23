// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Stands in for cuBQL's CUDA builders (cuBQL/builder/cuda.h), whose kernels
// synchronize threads: the same functions, which build on the host with
// cuBQL's own CPU builder. Boxes and BVHs are in device memory, as with CUDA.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cuBQL/bvh.h"
#include "cuBQL/builder/cpu.h"

namespace cuBQL
{
    namespace fakeOwl
    {
        inline void check(cudaError_t rc)
        {
            if (rc != cudaSuccess)
                throw std::runtime_error(std::string("cuBQL (fakeOwl): ") + cudaGetErrorString(rc));
        }
    }

    struct GpuMemoryResource
    {
        virtual ~GpuMemoryResource() = default;
        virtual void malloc(void** ptr, size_t size, cudaStream_t s) = 0;
        virtual void free(void* ptr, cudaStream_t s) = 0;
    };

    struct DeviceMemoryResource : GpuMemoryResource
    {
        void malloc(void** ptr, size_t size, cudaStream_t) override
        {
            fakeOwl::check(cudaMalloc(ptr, size));
        }

        void free(void* ptr, cudaStream_t) override
        {
            fakeOwl::check(cudaFree(ptr));
        }
    };

    struct ManagedMemMemoryResource : GpuMemoryResource
    {
        void malloc(void** ptr, size_t size, cudaStream_t) override
        {
            fakeOwl::check(cudaMallocManaged(ptr, size));
        }

        void free(void* ptr, cudaStream_t) override
        {
            fakeOwl::check(cudaFree(ptr));
        }
    };

    typedef DeviceMemoryResource AsyncGpuMemoryResource;

    inline GpuMemoryResource& defaultGpuMemResource()
    {
        static DeviceMemoryResource memResource;
        return memResource;
    }

    namespace fakeOwl
    {
        template <typename T>
        T* upload(const T* data, size_t n, cudaStream_t s, GpuMemoryResource& memResource)
        {
            T* result = nullptr;
            memResource.malloc((void**)&result, n * sizeof(T), s);
            check(cudaMemcpy(result, data, n * sizeof(T), cudaMemcpyHostToDevice));
            return result;
        }

        template <typename T, int D>
        void buildOnHost(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numBoxes,
                         BuildConfig buildConfig)
        {
            cpu::spatialMedian(bvh, boxes, numBoxes, buildConfig);
        }

        // Collapses a binary BVH: children are replaced with theirs, largest
        // first, while the node has room
        template <typename T, int D, int N>
        void buildOnHost(WideBVH<T, D, N>& bvh, const box_t<T, D>* boxes, uint32_t numBoxes,
                         BuildConfig buildConfig)
        {
            using Node = typename WideBVH<T, D, N>::Node;

            BinaryBVH<T, D> binary = {};
            cpu::spatialMedian(binary, boxes, numBoxes, buildConfig);

            std::vector<Node> nodes(1);
            std::vector<uint32_t> roots(1, 0u); // the binary node of each wide one
            for (size_t i = 0; i < roots.size(); ++i)
            {
                uint32_t children[N] = { roots[i] };
                int numChildren = 1;
                while (true)
                {
                    int largest = -1;
                    double largestSize = -1.;
                    for (int c = 0; c < numChildren; ++c)
                    {
                        const auto& node = binary.nodes[children[c]];
                        if (node.admin.count != 0)
                            continue;
                        double size = 0.;
                        for (int d = 0; d < D; ++d)
                        {
                            double extent = double(node.bounds.upper[d]) - double(node.bounds.lower[d]);
                            size += extent * extent;
                        }
                        // (the root itself in any case)
                        if (size > largestSize || largest < 0)
                        {
                            largest = c;
                            largestSize = size;
                        }
                    }
                    if (largest < 0 || numChildren == N)
                        break;
                    uint32_t first = uint32_t(binary.nodes[children[largest]].admin.offset);
                    children[largest] = first;
                    children[numChildren++] = first + 1;
                }

                for (int c = 0; c < N; ++c)
                {
                    typename Node::Child child;
                    child.bounds.set_empty();
                    child.valid = 0;
                    child.offset = 0;
                    child.count = 0;
                    if (c < numChildren)
                    {
                        const auto& node = binary.nodes[children[c]];
                        child.bounds = node.bounds;
                        child.valid = 1;
                        child.count = node.admin.count;
                        child.offset = node.admin.offset;
                        if (node.admin.count == 0)
                        {
                            child.offset = roots.size();
                            roots.push_back(children[c]);
                        }
                    }
                    nodes[i].children[c] = child;
                }
                nodes.resize(roots.size());
            }

            bvh.numNodes = uint32_t(nodes.size());
            bvh.nodes = new Node[nodes.size()];
            std::copy(nodes.begin(), nodes.end(), bvh.nodes);
            bvh.numPrims = binary.numPrims;
            bvh.primIDs = binary.primIDs;
            delete[] binary.nodes;
        }

        template <typename BVH, typename T, int D>
        void build(BVH& bvh, const box_t<T, D>* boxes, uint32_t numBoxes, BuildConfig buildConfig,
                   cudaStream_t s, GpuMemoryResource& memResource)
        {
            std::vector<box_t<T, D>> hostBoxes(numBoxes);
            check(cudaMemcpy(hostBoxes.data(), boxes, numBoxes * sizeof(boxes[0]), cudaMemcpyDeviceToHost));
            BVH hostBVH = {};
            buildOnHost(hostBVH, hostBoxes.data(), numBoxes, buildConfig);
            bvh = hostBVH;
            bvh.nodes = upload(hostBVH.nodes, hostBVH.numNodes, s, memResource);
            bvh.primIDs = upload(hostBVH.primIDs, hostBVH.numPrims, s, memResource);
            delete[] hostBVH.nodes;
            delete[] hostBVH.primIDs;
        }
    }

    namespace radixBuilder_impl
    {
        template <typename T, int D>
        void build(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numPrims,
                   BuildConfig buildConfig, cudaStream_t s, GpuMemoryResource& memResource)
        {
            fakeOwl::build(bvh, boxes, numPrims, buildConfig, s, memResource);
        }
    }

    template <typename T, int D>
    void gpuBuilder(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numBoxes,
                    BuildConfig buildConfig = BuildConfig(), cudaStream_t s = 0,
                    GpuMemoryResource& memResource = defaultGpuMemResource())
    {
        fakeOwl::build(bvh, boxes, numBoxes, buildConfig, s, memResource);
    }

    template <typename T, int D, int N>
    void gpuBuilder(WideBVH<T, D, N>& bvh, const box_t<T, D>* boxes, uint32_t numBoxes,
                    BuildConfig buildConfig = BuildConfig(), cudaStream_t s = 0,
                    GpuMemoryResource& memResource = defaultGpuMemResource())
    {
        fakeOwl::build(bvh, boxes, numBoxes, buildConfig, s, memResource);
    }

    namespace cuda
    {
        template <typename T, int D>
        void sahBuilder(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numPrims,
                        BuildConfig buildConfig, cudaStream_t s = 0,
                        GpuMemoryResource& memResource = defaultGpuMemResource())
        {
            fakeOwl::build(bvh, boxes, numPrims, buildConfig, s, memResource);
        }

        template <typename T, int D>
        void radixBuilder(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numPrims,
                          BuildConfig buildConfig, cudaStream_t s = 0,
                          GpuMemoryResource& memResource = defaultGpuMemResource())
        {
            fakeOwl::build(bvh, boxes, numPrims, buildConfig, s, memResource);
        }

        // (MortonKey: of cuBQL's radix builder)
        template <typename MortonKey, typename T, int D>
        std::enable_if_t<std::is_same_v<MortonKey, uint32_t> || std::is_same_v<MortonKey, uint64_t>>
        radixBuilder(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numPrims,
                     BuildConfig buildConfig, cudaStream_t s = 0,
                     GpuMemoryResource& memResource = defaultGpuMemResource())
        {
            fakeOwl::build(bvh, boxes, numPrims, buildConfig, s, memResource);
        }

        template <typename T, int D>
        void rebinRadixBuilder(BinaryBVH<T, D>& bvh, const box_t<T, D>* boxes, uint32_t numPrims,
                               BuildConfig buildConfig, cudaStream_t s = 0,
                               GpuMemoryResource& memResource = defaultGpuMemResource())
        {
            fakeOwl::build(bvh, boxes, numPrims, buildConfig, s, memResource);
        }

        template <typename T, int D>
        void free(BinaryBVH<T, D>& bvh, cudaStream_t s = 0,
                  GpuMemoryResource& memResource = defaultGpuMemResource())
        {
            memResource.free(bvh.primIDs, s);
            memResource.free(bvh.nodes, s);
            bvh.primIDs = nullptr;
            bvh.nodes = nullptr;
        }

        template <typename T, int D, int N>
        void free(WideBVH<T, D, N>& bvh, cudaStream_t s = 0,
                  GpuMemoryResource& memResource = defaultGpuMemResource())
        {
            memResource.free(bvh.primIDs, s);
            memResource.free(bvh.nodes, s);
            bvh.primIDs = nullptr;
            bvh.nodes = nullptr;
        }
    }
}
