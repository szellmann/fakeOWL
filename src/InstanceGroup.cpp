// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "GeomGroup.h"
#include "InstanceGroup.h"
#include "Logging.h"
#include "Trace.h"

namespace fake
{
    InstanceGroup::InstanceGroup(std::size_t     numInstances,
                                 const OWLGroup *initGroups,
                                 const uint32_t *initInstanceIDs,
                                 const float    *initTransforms,
                                 OWLMatrixFormat matrixFormat)
        : bvh(createAccel())
        , instances(numInstances)
        , instIDs(numInstances)
        , transforms(numInstances * 12)
    {
        traversableHandle = bvh->traversableHandle;

        if (initGroups)
        {
            std::copy((Group**)initGroups, (Group**)initGroups + numInstances, instances.data());

            for (std::size_t i = 0; i < numInstances; ++i)
            {
                Group* grp = (Group*)instances[i];
                grp->parents.push_back(this);
            }
        }

        if (initInstanceIDs)
        {
            std::copy(initInstanceIDs, initInstanceIDs + numInstances, instIDs.data());
            userInstanceIDs = true;
        }
        else
        {
            for (std::size_t i = 0; i < numInstances; ++i)
            {
                instIDs[i] = uint32_t(i);
            }
        }

        if (initTransforms)
            std::copy(initTransforms, initTransforms + numInstances * 12, (float*)transforms.data());
        else
        {
            // Init with identities
            static float I[12] = {
                1.f, 0.f, 0.f,
                0.f, 1.f, 0.f,
                0.f, 0.f, 1.f,
                0.f, 0.f, 0.f,
            };

            float* data = transforms.data();

            for (std::size_t i = 0; i < numInstances; ++i)
            {
                std::copy(I, I + 12, data);

                data += 12;
            }
        }
    }

    InstanceGroup::~InstanceGroup()
    {
    }

    void InstanceGroup::setChild(std::size_t index, Group* child)
    {
        if (index >= instances.size())
        {
            FAKE_LOG(fake::logging::Level::Error) << "Child index out of range";
            return;
        }

        instances[index] = child;

        child->parents.push_back(this);
    }

    void InstanceGroup::setTransform(std::size_t     index,
                                     const float*    trans,
                                     OWLMatrixFormat matrixFormat)
    {
        float* data = transforms.data() + index * 12;

        std::copy(trans, trans + 12, data);

        if (ownAccessor != nullptr)
        {
            // This node was optimized and we potentially have to undo this!
            static float I[12] = {
                1.f, 0.f, 0.f,
                0.f, 1.f, 0.f,
                0.f, 0.f, 1.f,
                0.f, 0.f, 0.f,
            };

            for (int i = 0; i < 12; ++i)
            {
                if (trans[i] != I[i])
                {
                    undoOptimization();
                    break;
                }
            }
        }
    }

    void InstanceGroup::setTransforms(const float* trans, OWLMatrixFormat matrixFormat)
    {
        for (std::size_t i = 0; i < instances.size(); ++i)
            setTransform(i, trans + i * 12, matrixFormat);
    }

    void InstanceGroup::buildAccel()
    {
        instanceBVHs.resize(instances.size());

        for (std::size_t i = 0; i < instances.size(); ++i)
        {
            instanceBVHs[i] = instances[i]->getAccel();
        }

        bvh->reset(instanceBVHs.data(), instIDs.data(), transforms.data(), instanceBVHs.size());
        bvh->build();
    }

    void InstanceGroup::refitAccel()
    {
        FAKE_LOG(fake::logging::Level::Warning) << "Refit not implemented yet, rebuilding instead!";
        buildAccel();
    }

    Accel::SP InstanceGroup::getAccel()
    {
        return bvh;
    }

    void InstanceGroup::optimizeBottomUp()
    {
        // Patching the child's accessor in skips the instance level, and
        // with it the instance ID
        if (instances.size() == 1 && !userInstanceIDs)
        {
            static float I[12] = {
                1.f, 0.f, 0.f,
                0.f, 1.f, 0.f,
                0.f, 0.f, 1.f,
                0.f, 0.f, 0.f,
            };

            bool matEqual = true;
            for (int i = 0; i < 12; ++i)
            {
                if (transforms[i] != I[i])
                {
                    matEqual = false;
                    break;
                }
            }

            if (matEqual)
            {
                fake::Traversable& traversable = fake::getTraversable(traversableHandle);
                fake::Traversable& childTraversable = fake::getTraversable(
                            instances[0]->getAccel()->traversableHandle);

                if (childTraversable.accessor != nullptr)
                {
                    ownAccessor = traversable.accessor;
                    traversable.accessor = childTraversable.accessor;
                    FAKE_LOG_DBG << "Patching child accessor into parent";

                    // Now try to optimize bottom-up
                    for (size_t p = 0; p < parents.size(); ++p)
                    {
                        if (InstanceGroup* ig = dynamic_cast<InstanceGroup*>(parents[p]))
                            ig->optimizeBottomUp();
                    }
                    return;
                }
                else
                    FAKE_LOG_DBG << "Cannot optimize, child's accessor is NULL";
            }
            else
                FAKE_LOG_DBG << "Cannot optimize, transform is not identity";
        }
    }

    void InstanceGroup::undoOptimization()
    {
        if (ownAccessor != nullptr)
        {
            FAKE_LOG_DBG << "Undo optimization";

            fake::Traversable& traversable = fake::getTraversable(traversableHandle);
            traversable.accessor = ownAccessor;

            for (std::size_t i = 0; i < instances.size(); ++i)
            {
                if (InstanceGroup* ig = dynamic_cast<InstanceGroup*>(instances[i]))
                    ig->undoOptimization();
            }
        }
    }

} // fake
