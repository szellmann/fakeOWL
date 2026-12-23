// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "AnyHit.h"
#include "Bounds.h"
#include "ClosestHit.h"
#include "DataType.h"
#include "Geom.h"
#include "Intersect.h"
#include "Logging.h"
#include "Memory.h"
#include "Program.h"

namespace fake
{

    // Private constructor
    Geom::Geom(std::size_t sizeOfVarStruct, OWLVarDecl* vars, int numVars,
               const std::vector<AnyHit*>& anyHit,
               const std::vector<ClosestHit*>& closestHit)
        : VarDecl(sizeOfVarStruct, vars, numVars)
        , anyHit(anyHit)
        , closestHit(closestHit)
    {
    }

    Geom::~Geom()
    {
    }

    void Geom::setPrimCount(std::size_t pc)
    {
        primCount = pc;
    }

    std::size_t Geom::getPrimCount() const
    {
        return primCount;
    }

    bool Geom::hasAnyHitProg() const
    {
        for (AnyHit* ah : anyHit)
        {
            if (ah != nullptr)
                return true;
        }
        return false;
    }

    AnyHit* Geom::getAnyHitProg(int rayType) const
    {
        if (rayType >= anyHit.size())
        {
            // That's _not_ an error:
            /*FAKE_LOG(fake::logging::Level::Error) << "rayType " << rayType
                                                  << " exceeds rayType count:"
                                                  << anyHit.size();*/
            return nullptr;
        }

        return anyHit[rayType];
    }

    ClosestHit* Geom::getClosestHitProg(int rayType) const
    {
        if (rayType >= closestHit.size())
        {
            // That's _not_ an error, either (all work may be done in any-hit programs)
            return nullptr;
        }

        return closestHit[rayType];
    }


    // Private constructor
    UserGeom::UserGeom(std::size_t sizeOfVarStruct, OWLVarDecl* vars, int numVars,
                       Bounds* bounds,
                       const std::vector<AnyHit*>& anyHit,
                       const std::vector<ClosestHit*>& closestHit,
                       const std::vector<Intersect*>& intersect)
        : Geom(sizeOfVarStruct, vars, numVars, anyHit, closestHit)
        , bounds(bounds)
        , intersect(intersect)
    {
    }

    UserGeom::~UserGeom()
    {
    }

    Bounds* UserGeom::getBoundsProg() const
    {
        return bounds;
    }

    Intersect* UserGeom::getIntersectProg(int rayType) const
    {
        if (rayType >= intersect.size())
        {
            FAKE_LOG(fake::logging::Level::Error) << "rayType " << rayType
                                                  << " exceeds rayType count:"
                                                  << intersect.size();
            return nullptr;
        }

        return intersect[rayType];
    }



    TrianglesGeom::TrianglesGeom(std::size_t sizeOfVarStruct, OWLVarDecl* vars, int numVars,
                                 const std::vector<AnyHit*>& anyHit,
                                 const std::vector<ClosestHit*>& closestHit)
        : Geom(sizeOfVarStruct, vars, numVars, anyHit, closestHit)
    {
    }

    TrianglesGeom::~TrianglesGeom()
    {
    }

    void TrianglesGeom::setVertices(const Buffer* buf,
                                    std::size_t count,
                                    std::size_t stride,
                                    std::size_t offset)
    {
        vertices = buf;
        vertexCount = count;
        vertexStride = stride;
        vertexOffset = offset;
    }

    void TrianglesGeom::setIndices(const Buffer* buf,
                                   std::size_t count,
                                   std::size_t stride,
                                   std::size_t offset)
    {
        primCount = count;

        indices = buf;
        indexCount = count;
        indexStride = stride;
        indexOffset = offset;
    }

    std::size_t TrianglesGeom::getIndexCount() const
    {
        return indexCount;
    }

    std::size_t TrianglesGeom::getVertexCount() const
    {
        return vertexCount;
    }

    void TrianglesGeom::readBuffers() const
    {
        for (const Buffer* b : { vertices, indices })
            if (b != nullptr)
                fakeOwlMemoryRead(b->dataPtr, b->numElems * GetDataTypeInfo(b->dataType).sizeInBytes);
    }

    owl::vec3i TrianglesGeom::getIndex(std::size_t index)
    {
        return *(const owl::vec3i*)((const uint8_t*)indices->dataPtr + indexOffset + index * indexStride); // offset * stride?
    }

    owl::vec3f TrianglesGeom::getVertex(std::size_t indirectIndex)
    {
        return *(const owl::vec3f*)((const uint8_t*)vertices->dataPtr + vertexOffset + indirectIndex * vertexStride); // offset * stride?
    }
} // fake
