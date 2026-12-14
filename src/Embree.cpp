// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "Embree.h" // keep on top!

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

        void GroupAccel::reset(Accel::SP* /*children*/, unsigned* /*instIDs*/,
                               float* /*transforms*/, std::size_t /*numChildren*/)
        {
            kind = Kind::Instances;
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

            if (kind == Kind::Instances)
            {
                FAKE_LOG(fake::logging::Level::Error)
                        << "Embree backend: instance groups not supported yet, group stays empty";
                return;
            }

            RTCDevice device = getDevice();

            scene = rtcNewScene(device);
            // traceRay() passes a filter function for culling ray flags
            rtcSetSceneFlags(scene, RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);

            if (kind == Kind::Triangles)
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

            rtcCommitScene(scene);

            accessor.scene = scene;
            accessor.geoms = geoms.data();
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
