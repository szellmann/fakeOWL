// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The WebGPU backend's WGSL runtime: memory, 64-bit integers, libm, the
// launch index and the entry points. fake_owl_wgsl puts it in front of each
// module, whose functions are its device code linked with the device
// runtime (WebGPUDevice.cpp: tracing, the OptiX queries), and program
// dispatch (imp_fakeOwlCall<Kind>(id)).
//
// Device addresses (see tools/fake_owl_wgsl): [0, DataBase) is the host's
// memory (heap), [DataBase, StackBase) the module's data (ddata), and
// [StackBase, ...) the thread's private memory (stk). The data structures
// the host writes for a launch (WebGPUShared.h) are in the heap.

struct Uniforms
{
    launch: u32,  // address of the Launch (WebGPUShared.h)
    dimX: u32,
    dimY: u32,
    // Launches run in workgroups of 8x8 pixels (neighbors, whose rays take
    // similar paths), and in tiles of bands of 8 rows: band indices originY
    // to endY, of bands in a scattered order (band = index * bandStride %
    // bands, bandStride coprime to the number of bands), so tiles of any
    // size spread over the whole image and cost about the same per pixel
    // (which tile sizes are chosen with: see WebGPULibrary.js)
    originY: u32,
    endY: u32,
    bandStride: u32,
    pad1: u32,
    pad2: u32,
    // Kernels: the grid and block dimensions; dimX is the number of
    // threads, originY the first thread of this dispatch (which run up to
    // 65535 workgroups)
    grid: vec4u,
    block: vec4u,
}

@group(0) @binding(0) var<storage, read_write> heap: array<u32>;
@group(0) @binding(1) var<storage, read_write> ddata: array<u32>;
@group(0) @binding(2) var<uniform> U: Uniforms;
// Pages (4 KB) of the heap that stores changed: the host only copies those
// back (WebGPULibrary.js). It sets a page to 0 to be told that it changed
// (1), or to 2 to be told also which words changed (3, and their bits in
// "stored"): it copies back only those of pages where the GPU heap may be
// older than host memory.
@group(0) @binding(3) var<storage, read_write> dirty: array<u32>;
@group(0) @binding(4) var<storage, read_write> stored: array<atomic<u32>>;
const PageShift: u32 = 12u;

fn markSt(a: u32)
{
    let p = a >> PageShift;
    let d = dirty[p];
    if (d == 1u) { return; }
    if (d == 0u) { dirty[p] = 1u; return; }
    if (d == 2u) { dirty[p] = 3u; }
    let w = a >> 2u;
    atomicOr(&stored[w >> 5u], 1u << (w & 31u));
}

const DataBase: u32 = 0xE0000000u;
const StackBase: u32 = 0xF0000000u;
const StackWords: u32 = 2048u;
var<private> rt_stackPointer: u32;

// The thread stacks: private arrays (StackWords: WebGPULibrary.js sets it
// from the module's stack use)
var<private> stk: array<u32, StackWords>;
fn stkLd(i: u32) -> u32 { return stk[i]; }
fn stkSt(i: u32, v: u32) { stk[i] = v; }

// ---- memory ----

// Functions between the @permodule markers touch the module's data: a
// pipeline with programs of several modules gets a copy of them per module,
// with each module's data in a part of one buffer (WebGPULibrary.js)
//@permodule-begin

// Host memory first: it holds what the hot loops read (BVH nodes,
// primitives). Indices into the stack need no clamping: stkLd and stkSt keep
// them inside it.
fn ldw(a: u32) -> u32
{
    if (a < DataBase) { return heap[a >> 2u]; }
    if (a < StackBase) { return ddata[(a - DataBase) >> 2u]; }
    return stkLd((a - StackBase) >> 2u);
}

fn stw(a: u32, v: u32)
{
    if (a < DataBase) { heap[a >> 2u] = v; markSt(a); return; }
    if (a < StackBase) { ddata[(a - DataBase) >> 2u] = v; return; }
    stkSt((a - StackBase) >> 2u, v);
}

// Host memory or the module's data, not the stack (fake_owl_wgsl's analysis
// of address spaces tells)
fn ldwHD(a: u32) -> u32
{
    if (a < DataBase) { return heap[a >> 2u]; }
    return ddata[(a - DataBase) >> 2u];
}

fn stwHD(a: u32, v: u32)
{
    if (a < DataBase) { heap[a >> 2u] = v; markSt(a); return; }
    ddata[(a - DataBase) >> 2u] = v;
}

fn ld64wHD(a: u32) -> vec2u
{
    if (a < DataBase) { let i = a >> 2u; return vec2u(heap[i], heap[i + 1u]); }
    let i = (a - DataBase) >> 2u;
    return vec2u(ddata[i], ddata[i + 1u]);
}

fn st64wHD(a: u32, v: vec2u) { stwHD(a, v.x); stwHD(a + 4u, v.y); }

// Two consecutive words, the address space told apart once
fn ldw2(a: u32) -> vec2u
{
    if (a < DataBase) { let i = a >> 2u; return vec2u(heap[i], heap[i + 1u]); }
    if (a < StackBase) { let i = (a - DataBase) >> 2u; return vec2u(ddata[i], ddata[i + 1u]); }
    let i = (a - StackBase) >> 2u;
    return vec2u(stkLd(i), stkLd(i + 1u));
}

// fake_owl_wgsl --debug-stores checks stores with this: stores into the
// null page or out of bounds are skipped, and the first one is recorded at
// address 4 (in the null page, unused by C)
fn dbgSt(a: u32, site: u32) -> bool
{
    let bad = a < 1024u
        || (a < DataBase && (a >> 2u) >= arrayLength(&heap))
        || (a >= DataBase && a < StackBase && ((a - DataBase) >> 2u) >= arrayLength(&ddata));
    if (bad && heap[2] == 0u) { heap[1] = a; heap[2] = site; markSt(4u); markSt(8u); }
    return !bad;
}

fn ld32(a: u32) -> u32
{
    let s = (a & 3u) * 8u;
    let w = a & ~3u;
    if (s == 0u) { return ldw(w); }
    let v = ldw2(w);
    return (v.x >> s) | (v.y << (32u - s));
}

fn ld64(a: u32) -> vec2u
{
    let s = (a & 3u) * 8u;
    let w = a & ~3u;
    if (s == 0u) { return ldw2(w); }
    let v = ldw2(w);
    let z = ldw(w + 8u);
    return vec2u((v.x >> s) | (v.y << (32u - s)), (v.y >> s) | (z << (32u - s)));
}
fn ld8(a: u32) -> u32 { return (ldw(a & ~3u) >> ((a & 3u) * 8u)) & 0xffu; }
fn ld16(a: u32) -> u32 { return ld32(a) & 0xffffu; }

// Parts of words, and atomics. Pipelines whose threads change words of the
// heap together (//@atomic-heap, see fake_owl_wgsl) have a heap of atomics:
// WebGPULibrary.js then replaces the part between the plain markers with the
// one in comments, and the heap's loads and stores with atomic ones.
//@plain-begin
fn st8(a: u32, v: u32)
{
    let w = a & ~3u;
    let s = (a & 3u) * 8u;
    stw(w, (ldw(w) & ~(0xffu << s)) | ((v & 0xffu) << s));
}

fn st16(a: u32, v: u32)
{
    if ((a & 3u) == 3u) { st8(a, v); st8(a + 1u, v >> 8u); return; }
    let w = a & ~3u;
    let s = (a & 3u) * 8u;
    stw(w, (ldw(w) & ~(0xffffu << s)) | ((v & 0xffffu) << s));
}

fn imp_fakeOwlAtomicAdd(a: u32, v: u32) -> u32 { let o = ldw(a); stw(a, o + v); return o; }
fn imp_fakeOwlAtomicAddF32(a: u32, v: f32) -> f32 { let o = bitcast<f32>(ldw(a)); stw(a, bitcast<u32>(o + v)); return o; }
fn imp_fakeOwlAtomicCAS(a: u32, c: u32, v: u32) -> u32 { let o = ldw(a); if (o == c) { stw(a, v); } return o; }
//@plain-end
//@atomic-begin
//| fn stBits(a: u32, mask: u32, v: u32)
//| {
//|     if (a >= DataBase) { stw(a, (ldw(a) & ~mask) | v); return; }
//|     // (other threads may change the word's other bits meanwhile, and only those)
//|     let i = a >> 2u;
//|     atomicAnd(&heap[i], ~mask | v);
//|     atomicOr(&heap[i], v);
//|     markSt(a);
//| }
//| fn st8(a: u32, v: u32)
//| {
//|     let s = (a & 3u) * 8u;
//|     stBits(a & ~3u, 0xffu << s, (v & 0xffu) << s);
//| }
//| fn st16(a: u32, v: u32)
//| {
//|     if ((a & 3u) == 3u) { st8(a, v); st8(a + 1u, v >> 8u); return; }
//|     let s = (a & 3u) * 8u;
//|     stBits(a & ~3u, 0xffffu << s, (v & 0xffffu) << s);
//| }
//| fn imp_fakeOwlAtomicAdd(a: u32, v: u32) -> u32
//| {
//|     if (a >= DataBase) { let o = ldw(a); stw(a, o + v); return o; }
//|     markSt(a);
//|     return atomicAdd(&heap[a >> 2u], v);
//| }
//| fn imp_fakeOwlAtomicCAS(a: u32, c: u32, v: u32) -> u32
//| {
//|     if (a >= DataBase) { let o = ldw(a); if (o == c) { stw(a, v); } return o; }
//|     markSt(a);
//|     loop {
//|         let r = atomicCompareExchangeWeak(&heap[a >> 2u], c, v);
//|         if (r.exchanged || r.old_value != c) { return r.old_value; }
//|     }
//| }
//| fn imp_fakeOwlAtomicAddF32(a: u32, v: f32) -> f32
//| {
//|     var o = ldw(a);
//|     loop {
//|         let r = imp_fakeOwlAtomicCAS(a, o, bitcast<u32>(bitcast<f32>(o) + v));
//|         if (r == o) { return bitcast<f32>(o); }
//|         o = r;
//|     }
//| }
//@atomic-end

fn st32(a: u32, v: u32)
{
    if ((a & 3u) == 0u) { stw(a, v); return; }
    st8(a, v); st8(a + 1u, v >> 8u); st8(a + 2u, v >> 16u); st8(a + 3u, v >> 24u);
}

fn st64(a: u32, v: vec2u) { st32(a, v.x); st32(a + 4u, v.y); }

// word aligned
fn ld64w(a: u32) -> vec2u { return ldw2(a); }
fn st64w(a: u32, v: vec2u) { stw(a, v.x); stw(a + 4u, v.y); }

// Word aligned, in an address space the translator knows (S: the device
// stack, D: the module's data, H: host memory)
fn ldwS(a: u32) -> u32 { return stkLd((a - StackBase) >> 2u); }
fn stwS(a: u32, v: u32) { stkSt((a - StackBase) >> 2u, v); }
fn ldwD(a: u32) -> u32 { return ddata[(a - DataBase) >> 2u]; }
fn stwD(a: u32, v: u32) { ddata[(a - DataBase) >> 2u] = v; }
fn ldwH(a: u32) -> u32 { return heap[a >> 2u]; }
fn stwH(a: u32, v: u32) { heap[a >> 2u] = v; markSt(a); }
fn ld64wS(a: u32) -> vec2u { return vec2u(ldwS(a), ldwS(a + 4u)); }
fn st64wS(a: u32, v: vec2u) { stwS(a, v.x); stwS(a + 4u, v.y); }
fn ld64wD(a: u32) -> vec2u { return vec2u(ldwD(a), ldwD(a + 4u)); }
fn st64wD(a: u32, v: vec2u) { stwD(a, v.x); stwD(a + 4u, v.y); }
fn ld64wH(a: u32) -> vec2u { return vec2u(ldwH(a), ldwH(a + 4u)); }
fn st64wH(a: u32, v: vec2u) { stwH(a, v.x); stwH(a + 4u, v.y); }

fn memCopy(d: u32, s: u32, n: u32)
{
    if (d == s || n == 0u) { return; }
    let aligned = ((d | s | n) & 3u) == 0u;
    if (d < s || d >= s + n) // forwards
    {
        if (aligned) { for (var i = 0u; i < n; i += 4u) { stw(d + i, ldw(s + i)); } }
        else { for (var i = 0u; i < n; i++) { st8(d + i, ld8(s + i)); } }
    }
    else // backwards (overlapping)
    {
        if (aligned) { for (var i = n; i > 0u; i -= 4u) { stw(d + i - 4u, ldw(s + i - 4u)); } }
        else { for (var i = n; i > 0u; i--) { st8(d + i - 1u, ld8(s + i - 1u)); } }
    }
}

fn memFill(d: u32, v: u32, n: u32)
{
    let b = v & 0xffu;
    if (((d | n) & 3u) == 0u)
    {
        let w = b | (b << 8u) | (b << 16u) | (b << 24u);
        for (var i = 0u; i < n; i += 4u) { stw(d + i, w); }
    }
    else { for (var i = 0u; i < n; i++) { st8(d + i, b); } }
}

fn imp_memcpy(d: u32, s: u32, n: u32) -> u32 { memCopy(d, s, n); return d; }
fn imp_memmove(d: u32, s: u32, n: u32) -> u32 { memCopy(d, s, n); return d; }
fn imp_memset(d: u32, v: u32, n: u32) -> u32 { memFill(d, v, n); return d; }
fn imp_sincosf(x: f32, s: u32, c: u32) { stw(s, bitcast<u32>(sin(x))); stw(c, bitcast<u32>(cos(x))); }
fn imp_sincos(x: f32, s: u32, c: u32) { st64w(s, f32ToF64Bits(sin(x))); st64w(c, f32ToF64Bits(cos(x))); }

//@permodule-end

// ---- integers ----

fn sext8(x: u32) -> u32 { return bitcast<u32>((bitcast<i32>(x) << 24u) >> 24u); }
fn sext16(x: u32) -> u32 { return bitcast<u32>((bitcast<i32>(x) << 16u) >> 16u); }
fn i32DivS(a: u32, b: u32) -> u32 { return bitcast<u32>(bitcast<i32>(a) / bitcast<i32>(b)); }
fn i32RemS(a: u32, b: u32) -> u32 { return bitcast<u32>(bitcast<i32>(a) % bitcast<i32>(b)); }
fn i32Rotl(a: u32, b: u32) -> u32 { let n = b & 31u; return (a << n) | (a >> ((32u - n) & 31u)); }
fn i32Rotr(a: u32, b: u32) -> u32 { let n = b & 31u; return (a >> n) | (a << ((32u - n) & 31u)); }

fn i64ExtendS(x: u32) -> vec2u { return vec2u(x, select(0u, 0xffffffffu, bitcast<i32>(x) < 0)); }
fn i64Eq(a: vec2u, b: vec2u) -> u32 { return select(0u, 1u, all(a == b)); }
fn i64Ne(a: vec2u, b: vec2u) -> u32 { return select(0u, 1u, any(a != b)); }
fn i64LtU(a: vec2u, b: vec2u) -> u32 { return select(0u, 1u, a.y < b.y || (a.y == b.y && a.x < b.x)); }
fn i64LtS(a: vec2u, b: vec2u) -> u32
{
    return select(0u, 1u, bitcast<i32>(a.y) < bitcast<i32>(b.y) || (a.y == b.y && a.x < b.x));
}

fn i64Add(a: vec2u, b: vec2u) -> vec2u
{
    let lo = a.x + b.x;
    return vec2u(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn i64Sub(a: vec2u, b: vec2u) -> vec2u
{
    return vec2u(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn mulWide(a: u32, b: u32) -> vec2u
{
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2u(lo, hi);
}

fn i64Mul(a: vec2u, b: vec2u) -> vec2u
{
    let w = mulWide(a.x, b.x);
    return vec2u(w.x, w.y + a.x * b.y + a.y * b.x);
}

fn i64Shl(a: vec2u, b: vec2u) -> vec2u
{
    let n = b.x & 63u;
    if (n == 0u) { return a; }
    if (n < 32u) { return vec2u(a.x << n, (a.y << n) | (a.x >> (32u - n))); }
    return vec2u(0u, a.x << (n - 32u));
}

fn i64ShrU(a: vec2u, b: vec2u) -> vec2u
{
    let n = b.x & 63u;
    if (n == 0u) { return a; }
    if (n < 32u) { return vec2u((a.x >> n) | (a.y << (32u - n)), a.y >> n); }
    return vec2u(a.y >> (n - 32u), 0u);
}

fn i64ShrS(a: vec2u, b: vec2u) -> vec2u
{
    let n = b.x & 63u;
    let sign = bitcast<u32>(bitcast<i32>(a.y) >> 31u);
    if (n == 0u) { return a; }
    if (n < 32u) { return vec2u((a.x >> n) | (a.y << (32u - n)), bitcast<u32>(bitcast<i32>(a.y) >> n)); }
    return vec2u(bitcast<u32>(bitcast<i32>(a.y) >> (n - 32u)), sign);
}

fn i64Rotl(a: vec2u, b: vec2u) -> vec2u
{
    let n = b.x & 63u;
    if (n == 0u) { return a; }
    return i64Shl(a, vec2u(n, 0u)) | i64ShrU(a, vec2u(64u - n, 0u));
}

fn i64Rotr(a: vec2u, b: vec2u) -> vec2u
{
    let n = b.x & 63u;
    if (n == 0u) { return a; }
    return i64ShrU(a, vec2u(n, 0u)) | i64Shl(a, vec2u(64u - n, 0u));
}

fn i64Clz(a: vec2u) -> vec2u
{
    if (a.y != 0u) { return vec2u(countLeadingZeros(a.y), 0u); }
    return vec2u(32u + countLeadingZeros(a.x), 0u);
}

fn i64Ctz(a: vec2u) -> vec2u
{
    if (a.x != 0u) { return vec2u(countTrailingZeros(a.x), 0u); }
    return vec2u(32u + countTrailingZeros(a.y), 0u);
}

fn i64Popcnt(a: vec2u) -> vec2u { return vec2u(countOneBits(a.x) + countOneBits(a.y), 0u); }

// quotient in .xy, remainder in .zw
fn i64DivModU(a: vec2u, b: vec2u) -> vec4u
{
    if (all(b == vec2u(0u))) { return vec4u(0u); }
    var q = vec2u(0u);
    var r = vec2u(0u);
    for (var i = 63i; i >= 0i; i--)
    {
        r = i64Shl(r, vec2u(1u, 0u));
        r.x |= i64ShrU(a, vec2u(u32(i), 0u)).x & 1u;
        if (i64LtU(r, b) == 0u)
        {
            r = i64Sub(r, b);
            if (i >= 32i) { q.y |= 1u << u32(i - 32i); } else { q.x |= 1u << u32(i); }
        }
    }
    return vec4u(q, r);
}

fn i64Neg(a: vec2u) -> vec2u { return i64Sub(vec2u(0u), a); }
fn i64Abs(a: vec2u) -> vec2u { return select(a, i64Neg(a), bitcast<i32>(a.y) < 0); }
fn i64DivU(a: vec2u, b: vec2u) -> vec2u { return i64DivModU(a, b).xy; }
fn i64RemU(a: vec2u, b: vec2u) -> vec2u { return i64DivModU(a, b).zw; }

fn i64DivS(a: vec2u, b: vec2u) -> vec2u
{
    let q = i64DivModU(i64Abs(a), i64Abs(b)).xy;
    return select(q, i64Neg(q), (bitcast<i32>(a.y) < 0) != (bitcast<i32>(b.y) < 0));
}

fn i64RemS(a: vec2u, b: vec2u) -> vec2u
{
    let r = i64DivModU(i64Abs(a), i64Abs(b)).zw;
    return select(r, i64Neg(r), bitcast<i32>(a.y) < 0);
}

fn i64FromF32U(f: f32) -> vec2u
{
    if (!(f > 0.0f)) { return vec2u(0u); }
    if (f >= 18446744073709551616.0f) { return vec2u(0xffffffffu); }
    let hi = floor(f / 4294967296.0f);
    return vec2u(u32(f - hi * 4294967296.0f), u32(hi));
}

fn i64FromF32S(f: f32) -> vec2u
{
    if (f >= 9223372036854775807.0f) { return vec2u(0xffffffffu, 0x7fffffffu); }
    if (f <= -9223372036854775808.0f) { return vec2u(0u, 0x80000000u); }
    let m = i64FromF32U(abs(f));
    return select(m, i64Neg(m), f < 0.0f);
}

fn f32FromI64U(a: vec2u) -> f32 { return f32(a.y) * 4294967296.0f + f32(a.x); }
fn f32FromI64S(a: vec2u) -> f32 { return f32(bitcast<i32>(a.y)) * 4294967296.0f + f32(a.x); }

// ---- floats ----

fn f32Copysign(a: f32, b: f32) -> f32
{
    return bitcast<f32>((bitcast<u32>(a) & 0x7fffffffu) | (bitcast<u32>(b) & 0x80000000u));
}

// Infinities and NaNs (fake_owl_wgsl: not as constant expressions, which
// WGSL rejects)
fn f32FromBits(b: u32) -> f32 { return bitcast<f32>(b); }

// f64 values are computed as f32; in memory they are IEEE doubles
fn f32ToF64Bits(f: f32) -> vec2u
{
    let b = bitcast<u32>(f);
    let sign = b & 0x80000000u;
    let e = (b >> 23u) & 0xffu;
    let m = b & 0x7fffffu;
    if (e == 0u) { return vec2u(0u, sign); } // zero (denormals flush)
    if (e == 0xffu) { return vec2u(m << 29u, sign | 0x7ff00000u | (m >> 3u)); }
    return vec2u(m << 29u, sign | ((e + 896u) << 20u) | (m >> 3u));
}

fn f64BitsToF32(v: vec2u) -> f32
{
    let sign = v.y & 0x80000000u;
    let e = (v.y >> 20u) & 0x7ffu;
    let m = ((v.y & 0xfffffu) << 3u) | (v.x >> 29u);
    if (e == 0x7ffu) { return bitcast<f32>(sign | 0x7f800000u | m); }
    let e32 = i32(e) - 896i;
    if (e32 <= 0i) { return bitcast<f32>(sign); }
    if (e32 >= 255i) { return bitcast<f32>(sign | 0x7f800000u); }
    return bitcast<f32>(sign | (u32(e32) << 23u) | m);
}

// libm (float and double versions: doubles are f32 here)
fn imp_sqrtf(x: f32) -> f32 { return sqrt(x); }
fn imp_sqrt(x: f32) -> f32 { return sqrt(x); }
fn imp_sinf(x: f32) -> f32 { return sin(x); }
fn imp_sin(x: f32) -> f32 { return sin(x); }
fn imp_cosf(x: f32) -> f32 { return cos(x); }
fn imp_cos(x: f32) -> f32 { return cos(x); }
fn imp_tanf(x: f32) -> f32 { return tan(x); }
fn imp_tan(x: f32) -> f32 { return tan(x); }
fn imp_asinf(x: f32) -> f32 { return asin(x); }
fn imp_asin(x: f32) -> f32 { return asin(x); }
fn imp_acosf(x: f32) -> f32 { return acos(x); }
fn imp_acos(x: f32) -> f32 { return acos(x); }
fn imp_atanf(x: f32) -> f32 { return atan(x); }
fn imp_atan(x: f32) -> f32 { return atan(x); }
fn imp_atan2f(y: f32, x: f32) -> f32 { return atan2(y, x); }
fn imp_atan2(y: f32, x: f32) -> f32 { return atan2(y, x); }
fn imp_expf(x: f32) -> f32 { return exp(x); }
fn imp_exp(x: f32) -> f32 { return exp(x); }
fn imp_exp2f(x: f32) -> f32 { return exp2(x); }
fn imp_logf(x: f32) -> f32 { return log(x); }
fn imp_log(x: f32) -> f32 { return log(x); }
fn imp_log2f(x: f32) -> f32 { return log2(x); }
fn imp_log10f(x: f32) -> f32 { return log2(x) * 0.30102999566f; }
fn imp_powf(x: f32, y: f32) -> f32 { return pow(x, y); }
fn imp_pow(x: f32, y: f32) -> f32 { return pow(x, y); }
fn imp_fmodf(x: f32, y: f32) -> f32 { return x - y * trunc(x / y); }
fn imp_fmod(x: f32, y: f32) -> f32 { return x - y * trunc(x / y); }
fn imp_tanhf(x: f32) -> f32 { return tanh(x); }
fn imp_sinhf(x: f32) -> f32 { return sinh(x); }
fn imp_coshf(x: f32) -> f32 { return cosh(x); }
fn imp_cbrtf(x: f32) -> f32 { return sign(x) * pow(abs(x), 1.0f / 3.0f); }
fn imp_hypotf(x: f32, y: f32) -> f32 { return length(vec2f(x, y)); }
fn imp_roundf(x: f32) -> f32 { return trunc(x + f32Copysign(0.5f, x)); }
fn imp_round(x: f32) -> f32 { return trunc(x + f32Copysign(0.5f, x)); }
// C's fmin/fmax return the other operand when one is NaN
fn imp_fmaxf(x: f32, y: f32) -> f32 { return select(select(max(x, y), x, y != y), y, x != x); }
fn imp_fminf(x: f32, y: f32) -> f32 { return select(select(min(x, y), x, y != y), y, x != x); }
fn imp_fmax(x: f32, y: f32) -> f32 { return imp_fmaxf(x, y); }
fn imp_fmin(x: f32, y: f32) -> f32 { return imp_fminf(x, y); }
fn imp_exp2(x: f32) -> f32 { return exp2(x); }
fn imp_log2(x: f32) -> f32 { return log2(x); }
fn imp_log10(x: f32) -> f32 { return imp_log10f(x); }
fn imp_expm1f(x: f32) -> f32 { return select(exp(x) - 1.0f, x + 0.5f * x * x, abs(x) < 1e-4f); }
fn imp_log1pf(x: f32) -> f32 { return select(log(1.0f + x), x - 0.5f * x * x, abs(x) < 1e-4f); }
fn imp_asinhf(x: f32) -> f32 { return asinh(x); }
fn imp_acoshf(x: f32) -> f32 { return acosh(x); }
fn imp_atanhf(x: f32) -> f32 { return atanh(x); }
// (multiplications: Metal compiles ldexp() to a lot of code, and half
// decoders call it once per value)
fn pow2(e: i32) -> f32 { return bitcast<f32>(u32(e + 127) << 23u); }
fn imp_ldexpf(x: f32, e: u32) -> f32
{
    let n = clamp(bitcast<i32>(e), -252, 254);
    let h = n >> 1u;
    return x * pow2(h) * pow2(n - h);
}
fn imp_tanh(x: f32) -> f32 { return tanh(x); }
fn imp_nextafterf(x: f32, y: f32) -> f32
{
    if (x != x || y != y) { return x + y; }
    if (x == y) { return y; }
    let b = bitcast<u32>(x);
    // (the smallest normal number next to zero: denormals may be flushed)
    if ((b & 0x7fffffffu) == 0u) { return f32Copysign(bitcast<f32>(0x00800000u), y); }
    return bitcast<f32>(select(b - 1u, b + 1u, (y > x) == (x > 0.0f)));
}
fn imp_fmaf(x: f32, y: f32, z: f32) -> f32 { return fma(x, y, z); }
fn imp_fma(x: f32, y: f32, z: f32) -> f32 { return fma(x, y, z); }
fn imp_ldexp(x: f32, e: u32) -> f32 { return imp_ldexpf(x, e); }
fn imp_lroundf(x: f32) -> u32 { return bitcast<u32>(i32(imp_roundf(x))); }

// ---- launch ----

var<private> rt_launchIndex: vec2u;

fn imp_fakeOwlLaunchData() -> u32 { return U.launch; }
// (device runtime loads of words known to be in the heap: WebGPUDevice.cpp)
fn imp_fakeOwlHeapWord(a: u32) -> u32 { return heap[a >> 2u]; }
fn imp_fakeOwlLaunchIndex(d: u32) -> u32 { return select(0u, rt_launchIndex[min(d, 1u)], d < 2u); }
fn imp_fakeOwlLaunchDims(d: u32) -> u32 { return select(select(1u, U.dimY, d == 1u), U.dimX, d == 0u); }
fn imp_fakeOwlClock() -> vec2u { return vec2u(0u); }

// The device runtime (WebGPUDevice.cpp) keeps its state at StackBase, the
// stack grows down from the top
fn initThread()
{
    rt_stackPointer = StackBase + StackWords * 4u;
    if (U.pad1 == 0xffffffffu) { heap[0] = 0u; ddata[0] = 0u; dirty[0] = 0u; atomicStore(&stored[0], 0u); } // (never: the entry points use the bindings)
}

// The CUDA built-in variables of kernels
var<private> rt_threadIdx: vec3u;
var<private> rt_blockIdx: vec3u;
var<private> rt_blockDim: vec3u;
var<private> rt_gridDim: vec3u;
fn imp_fakeOwlThreadIdx(d: u32) -> u32 { return rt_threadIdx[min(d, 2u)]; }
fn imp_fakeOwlBlockIdx(d: u32) -> u32 { return rt_blockIdx[min(d, 2u)]; }
fn imp_fakeOwlBlockDim(d: u32) -> u32 { return rt_blockDim[min(d, 2u)]; }
fn imp_fakeOwlGridDim(d: u32) -> u32 { return rt_gridDim[min(d, 2u)]; }

// Bounds programs run by their kernels: the thread of a primitive
fn startBoundsThread(primID: u32)
{
    rt_threadIdx = vec3u(primID, 0u, 0u);
    rt_blockIdx = vec3u(0u);
    rt_blockDim = vec3u(1u);
    rt_gridDim = vec3u(1u);
}

// ---- entry points ----

//@kernels-begin
// Kernels (whose entry points fake_owl_wgsl writes): threads by the blocks'
// index, then theirs in the block. False: no such thread
fn startKernelThread(wg: vec3u, li: u32) -> bool
{
    let i = U.originY + wg.x * 64u + li;
    if (i >= U.dimX) { return false; }
    let bs = U.block.x * U.block.y * U.block.z;
    let t = i % bs;
    let b = i / bs;
    rt_threadIdx = vec3u(t % U.block.x, t / U.block.x % U.block.y, t / (U.block.x * U.block.y));
    rt_blockIdx = vec3u(b % U.grid.x, b / U.grid.x % U.grid.y, b / (U.grid.x * U.grid.y));
    rt_blockDim = U.block.xyz;
    rt_gridDim = U.grid.xyz;
    initThread();
    return true;
}

//@kernels-end
//@rays-begin

// Ray generation programs, for each pixel (in tiles of bands of rows)
const BandRows: u32 = 8u;

// (pixels from the workgroup's id and the invocation's index in it: with
// global_invocation_id's y, Chrome on Metal rendered only some of the rows)
@compute @workgroup_size(8, 8, 1)
fn fakeOwlLaunch(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32)
{
    let x = wg.x * 8u + li % 8u;
    let index = wg.y + U.originY;
    let bands = (U.dimY + BandRows - 1u) / BandRows;
    let y = (index * U.bandStride) % bands * BandRows + li / 8u;
    if (x < U.dimX && index < U.endY && y < U.dimY) {
        rt_launchIndex = vec2u(x, y);
        initThread();
        fakeOwlDeviceRayGen();
    }
}

// Bounds programs, for each primitive (dimX of them)
const BoundsGroupSize: u32 = 64u;
const BoundsRowSize: u32 = 65535u * BoundsGroupSize;

@compute @workgroup_size(64, 1, 1)
fn fakeOwlBoundsLaunch(@builtin(global_invocation_id) gid: vec3u)
{
    let i = gid.y * BoundsRowSize + gid.x;
    if (i < U.dimX) {
        initThread();
        fakeOwlDeviceBounds(i);
    }
}
//@rays-end
