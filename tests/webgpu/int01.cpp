// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// int01-simpleTriangles without a window: the sample's scene, camera and
// device code (samples/int01-simpleTriangles/deviceCode.cpp, unchanged),
// one frame. In the browser (WebGPU backend) the frame goes into the page's
// canvas and is logged as a PNG data URL; native builds write int01.ppm
// (reference images from the CPU backends).

#include <cmath>
#include <cstdio>
#include <vector>

#include "owl/owl.h"
#include "owl/owl_ext.h"
#include "deviceCode.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

EM_JS(void, showFrame, (const uint32_t* pixels, int w, int h), {
  const canvas = document.getElementById('frame');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  const src = new Uint8Array(HEAPU8.buffer, pixels, w * h * 4);
  // OWL frame buffers start at the bottom row
  for (let y = 0; y < h; ++y)
    img.data.set(src.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);
  ctx.putImageData(img, 0, 0);
  console.log('PNG:' + canvas.toDataURL('image/png'));
});
#endif

extern "C" char int01Code[];

namespace
{
    const int NUM_VERTICES = 8;
    vec3f vertices[NUM_VERTICES] = {
        { -1.f, -1.f, -1.f }, { +1.f, -1.f, -1.f }, { -1.f, +1.f, -1.f }, { +1.f, +1.f, -1.f },
        { -1.f, -1.f, +1.f }, { +1.f, -1.f, +1.f }, { -1.f, +1.f, +1.f }, { +1.f, +1.f, +1.f }
    };

    const int NUM_INDICES = 12;
    vec3i indices[NUM_INDICES] = {
        { 0, 1, 3 }, { 2, 3, 0 }, { 5, 7, 6 }, { 5, 6, 4 }, { 0, 4, 5 }, { 0, 5, 1 },
        { 2, 3, 7 }, { 2, 7, 6 }, { 1, 5, 7 }, { 1, 7, 3 }, { 4, 0, 2 }, { 4, 2, 6 }
    };

    const vec3f lookFrom(-4.f, +3.f, -2.f);
    const vec3f lookAt(0.f, 0.f, 0.f);
    const vec3f lookUp(0.f, 1.f, 0.f);
    const float cosFovy = 0.66f;
}

int main()
{
    const vec2i fbSize(800, 600);

    OWLContext context = owlContextCreate(nullptr, 1);
    OWLModule module = owlModuleCreate(context, int01Code);

    OWLVarDecl trianglesGeomVars[] = {
        { "index", OWL_BUFPTR, OWL_OFFSETOF(TrianglesGeomData, index) },
        { "vertex", OWL_BUFPTR, OWL_OFFSETOF(TrianglesGeomData, vertex) },
        { "color", OWL_FLOAT3, OWL_OFFSETOF(TrianglesGeomData, color) }
    };
    OWLGeomType trianglesGeomType = owlGeomTypeCreate(context, OWL_TRIANGLES, sizeof(TrianglesGeomData),
                                                      trianglesGeomVars, 3);
    owlGeomTypeSetClosestHit(trianglesGeomType, 0, module, "TriangleMesh");

    OWLBuffer vertexBuffer = owlBufferCreateEXT(context, OWL_FLOAT3, NUM_VERTICES, vertices);
    OWLBuffer indexBuffer = owlBufferCreateEXT(context, OWL_INT3, NUM_INDICES, indices);
    OWLBuffer frameBuffer = owlHostPinnedBufferCreate(context, OWL_INT, fbSize.x * fbSize.y);

    OWLGeom trianglesGeom = owlGeomCreate(context, trianglesGeomType);
    owlTrianglesSetVertices(trianglesGeom, vertexBuffer, NUM_VERTICES, sizeof(vec3f), 0);
    owlTrianglesSetIndices(trianglesGeom, indexBuffer, NUM_INDICES, sizeof(vec3i), 0);
    owlGeomSetBuffer(trianglesGeom, "vertex", vertexBuffer);
    owlGeomSetBuffer(trianglesGeom, "index", indexBuffer);
    owlGeomSet3f(trianglesGeom, "color", owl3f{ 0, 1, 0 });

    OWLGroup trianglesGroup = owlTrianglesGeomGroupCreate(context, 1, &trianglesGeom);
    owlGroupBuildAccel(trianglesGroup);
    OWLGroup world = owlInstanceGroupCreate(context, 1, &trianglesGroup);
    owlGroupBuildAccel(world);

    OWLVarDecl missProgVars[] = {
        { "color0", OWL_FLOAT3, OWL_OFFSETOF(MissProgData, color0) },
        { "color1", OWL_FLOAT3, OWL_OFFSETOF(MissProgData, color1) },
        { /* sentinel */ }
    };
    OWLMissProg missProg = owlMissProgCreate(context, module, "miss", sizeof(MissProgData), missProgVars, -1);
    owlMissProgSet3f(missProg, "color0", owl3f{ .8f, 0.f, 0.f });
    owlMissProgSet3f(missProg, "color1", owl3f{ .8f, .8f, .8f });

    OWLVarDecl rayGenVars[] = {
        { "fbPtr", OWL_RAW_POINTER, OWL_OFFSETOF(RayGenData, fbPtr) },
        { "fbSize", OWL_INT2, OWL_OFFSETOF(RayGenData, fbSize) },
        { "world", OWL_GROUP, OWL_OFFSETOF(RayGenData, world) },
        { "camera.pos", OWL_FLOAT3, OWL_OFFSETOF(RayGenData, camera.pos) },
        { "camera.dir_00", OWL_FLOAT3, OWL_OFFSETOF(RayGenData, camera.dir_00) },
        { "camera.dir_du", OWL_FLOAT3, OWL_OFFSETOF(RayGenData, camera.dir_du) },
        { "camera.dir_dv", OWL_FLOAT3, OWL_OFFSETOF(RayGenData, camera.dir_dv) },
        { /* sentinel */ }
    };
    OWLRayGen rayGen = owlRayGenCreate(context, module, "simpleRayGen", sizeof(RayGenData), rayGenVars, -1);
    owlRayGenSetGroup(rayGen, "world", world);

    // the sample's cameraChanged()
    vec3f camera_pos = lookFrom;
    vec3f camera_d00 = normalize(lookAt - lookFrom);
    float aspect = fbSize.x / float(fbSize.y);
    vec3f camera_ddu = cosFovy * aspect * normalize(cross(camera_d00, lookUp));
    vec3f camera_ddv = cosFovy * normalize(cross(camera_ddu, camera_d00));
    camera_d00 -= 0.5f * camera_ddu;
    camera_d00 -= 0.5f * camera_ddv;
    owlRayGenSetPointer(rayGen, "fbPtr", owlBufferGetPointer(frameBuffer, 0));
    owlRayGenSet2i(rayGen, "fbSize", (const owl2i&)fbSize);
    owlRayGenSet3f(rayGen, "camera.pos", (const owl3f&)camera_pos);
    owlRayGenSet3f(rayGen, "camera.dir_00", (const owl3f&)camera_d00);
    owlRayGenSet3f(rayGen, "camera.dir_du", (const owl3f&)camera_ddu);
    owlRayGenSet3f(rayGen, "camera.dir_dv", (const owl3f&)camera_ddv);

    owlBuildPrograms(context);
    owlBuildPipeline(context);
    owlBuildSBT(context);

    owlRayGenLaunch2D(rayGen, fbSize.x, fbSize.y);

    const uint32_t* fb = (const uint32_t*)owlBufferGetPointer(frameBuffer, 0);
    size_t green = 0, background = 0;
    for (int i = 0; i < fbSize.x * fbSize.y; ++i)
    {
        uint32_t c = fb[i];
        if ((c & 0xff) == 0 && ((c >> 8) & 0xff) > 0 && ((c >> 16) & 0xff) == 0)
            ++green;
        else
            ++background;
    }
    printf("int01: %zu cube pixels, %zu background pixels\n", green, background);

#ifdef __EMSCRIPTEN__
    showFrame(fb, fbSize.x, fbSize.y);
#else
    FILE* f = fopen("int01.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", fbSize.x, fbSize.y);
    for (int y = fbSize.y - 1; y >= 0; --y)
        for (int x = 0; x < fbSize.x; ++x)
        {
            uint32_t c = fb[y * fbSize.x + x];
            unsigned char rgb[3] = { (unsigned char)(c & 0xff), (unsigned char)((c >> 8) & 0xff), (unsigned char)((c >> 16) & 0xff) };
            fwrite(rgb, 1, 3, f);
        }
    fclose(f);
#endif

    owlContextDestroy(context);
    return 0;
}
