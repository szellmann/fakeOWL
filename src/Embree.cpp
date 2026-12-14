// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "Embree.h" // keep on top!

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "Geom.h"
#include "Logging.h"
#include "Trace.h"

namespace fake
{
    namespace embree
    {
        static void errorCallback(void* /*userPtr*/, RTCError code, const char* str)
        {
            FAKE_LOG(fake::logging::Level::Error) << "Embree error " << (int)code << ": " << (str ? str : "");
        }

        RTCDevice getDevice()
        {
            static RTCDevice device = []()
            {
                RTCDevice dev = rtcNewDevice(nullptr);
                if (dev == nullptr)
                {
                    FAKE_LOG(fake::logging::Level::Error) << "Cannot create Embree device: "
                            << (int)rtcGetDeviceError(nullptr);
                    std::abort();
                }
                rtcSetDeviceErrorFunction(dev, errorCallback, nullptr);
                return dev;
            }();

            return device;
        }

        GroupAccel::GroupAccel()
        {
            Traversable traversable;
            traversable.accessor = (const void*)&accessor;
            traversableHandle = registerTraversable(traversable);
        }

        GroupAccel::~GroupAccel()
        {
            release();
        }

        void GroupAccel::release()
        {
            if (scene != nullptr)
            {
                rtcReleaseScene(scene);
                scene = nullptr;
            }

            geoms.clear();
            instances.clear();

            accessor = {};
        }

        void GroupAccel::reset(UserGeom** /*userGeoms*/, std::size_t /*numUserGeoms*/)
        {
            kind = Kind::User;
        }

        void GroupAccel::reset(TrianglesGeom** triGeoms, std::size_t numTriGeoms)
        {
            kind = Kind::Triangles;
            trianglesGeoms = triGeoms;
            numTrianglesGeoms = numTriGeoms;
        }

        void GroupAccel::reset(Accel::SP* children, unsigned* instIDs,
                               float* transforms, std::size_t numChildren)
        {
            kind = Kind::Instances;

            this->children = children;

            this->instIDs.resize(numChildren);
            for (std::size_t i = 0; i < numChildren; ++i)
            {
                this->instIDs[i] = instIDs ? instIDs[i] : unsigned(i);
            }

            static const float I[12] = { 1.f, 0.f, 0.f,  0.f, 1.f, 0.f,  0.f, 0.f, 1.f,  0.f, 0.f, 0.f };

            this->transforms.resize(numChildren * 12);
            for (std::size_t i = 0; i < numChildren; ++i)
            {
                const float* src = transforms ? transforms + i * 12 : I;
                std::copy(src, src + 12, this->transforms.data() + i * 12);
            }
        }

        void GroupAccel::build()
        {
            release();

            if (kind == Kind::User)
            {
                FAKE_LOG(fake::logging::Level::Error)
                        << "Embree backend: user geometry not supported yet, group stays empty";
                return;
            }

            RTCDevice device = getDevice();

            scene = rtcNewScene(device);
            // traceRay() passes a filter function for culling ray flags
            rtcSetSceneFlags(scene, RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);

            if (kind == Kind::Triangles)
                buildTriangles(device);
            else if (kind == Kind::Instances)
                buildInstances(device);

            rtcCommitScene(scene);

            accessor.scene = scene;
            accessor.geoms = geoms.empty() ? nullptr : geoms.data();
            accessor.instances = instances.empty() ? nullptr : instances.data();
        }

        void GroupAccel::buildTriangles(RTCDevice device)
        {
            for (std::size_t i = 0; i < numTrianglesGeoms; ++i)
            {
                TrianglesGeom* triGeom = trianglesGeoms[i];

                std::size_t numVertices = triGeom->getVertexCount();
                std::size_t numTriangles = triGeom->getIndexCount();

                RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);

                // Copied, as OWL buffers have arbitrary offsets and strides
                float* vertices = (float*)rtcSetNewGeometryBuffer(
                        geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
                        3 * sizeof(float), numVertices);

                unsigned* indices = (unsigned*)rtcSetNewGeometryBuffer(
                        geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                        3 * sizeof(unsigned), numTriangles);

                for (std::size_t j = 0; j < numVertices; ++j)
                {
                    owl::vec3f v = triGeom->getVertex(j);
                    vertices[j * 3]     = v.x;
                    vertices[j * 3 + 1] = v.y;
                    vertices[j * 3 + 2] = v.z;
                }

                for (std::size_t j = 0; j < numTriangles; ++j)
                {
                    owl::vec3i index = triGeom->getIndex(j);
                    indices[j * 3]     = (unsigned)index.x;
                    indices[j * 3 + 1] = (unsigned)index.y;
                    indices[j * 3 + 2] = (unsigned)index.z;
                }

                rtcSetGeometryEnableFilterFunctionFromArguments(geom, true);
                rtcCommitGeometry(geom);
                rtcAttachGeometryByID(scene, geom, (unsigned)i);
                rtcReleaseGeometry(geom);

                geoms.push_back(triGeom);
            }
        }

        // Inverse of an affine 3x4 column-major transform
        static void invertAffine(const float* m, float* inv)
        {
            // Columns: x = m[0..2], y = m[3..5], z = m[6..8], p = m[9..11]
            float a = m[0], b = m[3], c = m[6];
            float d = m[1], e = m[4], f = m[7];
            float g = m[2], h = m[5], k = m[8];

            float A =  (e * k - f * h), B = -(d * k - f * g), C =  (d * h - e * g);
            float det = a * A + b * B + c * C;
            float s = det != 0.f ? 1.f / det : 0.f;

            // Rows of the inverse 3x3, stored column-major
            float r00 = A * s,                r01 = -(b * k - c * h) * s, r02 =  (b * f - c * e) * s;
            float r10 = B * s,                r11 =  (a * k - c * g) * s, r12 = -(a * f - c * d) * s;
            float r20 = C * s,                r21 = -(a * h - b * g) * s, r22 =  (a * e - b * d) * s;

            inv[0] = r00; inv[1] = r10; inv[2] = r20;
            inv[3] = r01; inv[4] = r11; inv[5] = r21;
            inv[6] = r02; inv[7] = r12; inv[8] = r22;

            float px = m[9], py = m[10], pz = m[11];
            inv[9]  = -(r00 * px + r01 * py + r02 * pz);
            inv[10] = -(r10 * px + r11 * py + r12 * pz);
            inv[11] = -(r20 * px + r21 * py + r22 * pz);
        }

        void GroupAccel::buildInstances(RTCDevice device)
        {
            instances.resize(instIDs.size());

            for (std::size_t i = 0; i < instIDs.size(); ++i)
            {
                GroupAccel* child = static_cast<GroupAccel*>(children[i].get());

                if (!child->isGeometryGroup())
                {
                    FAKE_LOG(fake::logging::Level::Error)
                            << "Embree backend: nested instancing not supported (one level only), "
                            << "skipping instance " << i;
                    continue;
                }

                const Reference* childRef = child->reference();
                if (childRef->scene == nullptr)
                    continue; // child stayed empty, nothing to hit

                const float* xfm = transforms.data() + i * 12;

                Instance& inst = instances[i];
                inst.child = childRef;
                inst.instID = instIDs[i];
                invertAffine(xfm, inst.worldToObjectTransform);

                RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE);
                rtcSetGeometryInstancedScene(geom, childRef->scene);
                rtcSetGeometryTransform(geom, 0, RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR, xfm);
                rtcCommitGeometry(geom);
                rtcAttachGeometryByID(scene, geom, (unsigned)i);
                rtcReleaseGeometry(geom);
            }
        }

        void GroupAccel::refit()
        {
            // Like the Visionaray backend: nothing to do yet
        }
    } // embree

    Accel::SP createAccel()
    {
        return std::make_shared<embree::GroupAccel>();
    }

} // fake
