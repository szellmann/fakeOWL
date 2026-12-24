// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The WebGPU backend's calls into the browser (an Emscripten JS library,
// linked with --js-library). They are async: with JSPI, the C++ caller
// waits for them.
//
// A launch copies the host's memory (wasm memory up to the break) into the
// GPU heap buffer, dispatches, and copies back what the GPU changed: device
// code may write anywhere into host memory (frame buffers, payloads, SBT
// data), and host code may run while the launch waits (input events), so
// words the GPU left alone keep the host's values.

addToLibrary({
  $fakeOwlGpu: null,

  // Options, from the page's URL (?fakeOwlDebug, ?fakeOwlTileMs=n,
  // ?fakeOwlTilePixels=n, ?fakeOwlMirror=full|check, see fakeOwlGpuLaunch) or, where JavaScript runs in a worker (that only
  // knows its script's URL), the environment variables FAKE_OWL_DEBUG,
  // FAKE_OWL_TILE_MS and FAKE_OWL_TILE_PIXELS (WebGPU.cpp passes them)
  $fakeOwlGpuOpts: {},
  fakeOwlGpuSetOptions__deps: ['$fakeOwlGpuOpts'],
  fakeOwlGpuSetOptions: function(debug, tileMs, tilePixels) {
    const q = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams();
    fakeOwlGpuOpts.debug = q.has('fakeOwlDebug') || debug != 0;
    fakeOwlGpuOpts.tileMs = Number(q.get('fakeOwlTileMs')) || tileMs || 75;
    fakeOwlGpuOpts.tilePixels = Number(q.get('fakeOwlTilePixels')) || tilePixels || 0;
    fakeOwlGpuOpts.mirror = { full: 1, check: 2 }[q.get('fakeOwlMirror')]; // (else FAKE_OWL_MIRROR's)
  },

  fakeOwlGpuInit__deps: ['$fakeOwlGpu'],
  fakeOwlGpuInit__async: true,
  fakeOwlGpuInit: async function() {
    if (fakeOwlGpu) return 1;
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      err('fakeOwl: WebGPU is not available in this browser');
      return 0;
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      err('fakeOwl: no WebGPU adapter');
      return 0;
    }
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    device.addEventListener('uncapturederror', (e) => err('fakeOwl: WebGPU error: ' + e.error.message));
    device.lost.then((info) => err('fakeOwl: WebGPU device lost: ' + info.message));
    const info = adapter.info || {};
    out('fakeOwl: WebGPU adapter: ' + [info.vendor, info.architecture, info.description].filter(Boolean).join(' '));
    fakeOwlGpu = { device: device, modules: [], heap: null, readback: null, uniforms: null, launches: 0 };
    return 1;
  },

  // Checks the WGSL of a module (null on errors); the pipelines of its two
  // entry points are compiled when first launched (fakeOwlGpuPipeline):
  // the WGSL of a module that is launched with others only ever is in
  // pipelines of several modules, and Metal takes long to compile big ones
  // The words of stack (StackWords in WebGPURuntime.wgsl) the module(s) in
  // code need, from what fake_owl_wgsl tells of each module's entry points
  // (//@stack lines: the most stack each uses itself, and how deep in it
  // it calls programs, of any module, and traces), or 0 if one doesn't
  // tell (keeping the runtime's)
  $fakeOwlStackWords: function(code) {
    const mods = [];
    let depth = 0, state = 0, unknown = false;
    for (const section of code.split(/\n\/\/ ---- module[^\n]*\n/)) {
      const entries = [];
      for (const line of section.split('\n')) {
        if (!line.startsWith('//@stack')) continue;
        const w = line.split(' ');
        if (w[0] == '//@stack-unknown') unknown = true;
        else if (w[0] == '//@stack-trace-depth') depth = Number(w[1]);
        else if (w[0] == '//@stack-state') state = Math.max(state, Number(w[1]));
        else if (w[0] == '//@stack')
          entries.push({ kind: w[1], own: Number(w[3]), calls: w.slice(4).map((c) => c.split(':')).map((c) => [c[0], Number(c[1])]), mod: mods.length, use: [] });
      }
      if (entries.length) mods.push(entries);
    }
    if (unknown || !mods.length || !state || !depth) return 0;
    const byKind = new Map();
    for (const entries of mods)
      for (const e of entries) {
        if (!byKind.has(e.kind)) byKind.set(e.kind, []);
        byKind.get(e.kind).push(e);
      }
    // an entry's stack use when nest traces deep (programs trace with
    // their module's fakeOwlTrace, a trace below the depth does nothing)
    const use = (e, nest) => {
      if (e.use[nest] !== undefined) return e.use[nest];
      e.use[nest] = 0;
      let d = e.own;
      for (const [kind, at] of e.calls) {
        let c = 0;
        if (kind == 'Trace') {
          if (nest < depth)
            for (const t of byKind.get('Trace') || [])
              if (t.mod == e.mod) c = Math.max(c, use(t, nest + 1));
        } else {
          for (const p of byKind.get(kind) || []) c = Math.max(c, use(p, nest));
        }
        d = Math.max(d, at + c);
      }
      return e.use[nest] = d;
    };
    let worst = 0;
    for (const r of byKind.get('root') || []) worst = Math.max(worst, use(r, 0));
    // the State at the bottom, frames from the top; in steps of 64 bytes
    return Math.ceil((state + worst + 64) / 64) * 16;
  },

  // The code with the heap as an array of atomics, for pipelines whose
  // threads change words of it together (//@atomic-heap lines, see
  // fake_owl_wgsl): WGSL has no atomic accesses to other memory
  $fakeOwlAtomicHeap: function(code) {
    return code
        .replace(/\/\/@plain-begin[\s\S]*?\/\/@plain-end/g, '')
        .replace(/^\/\/\| ?/gm, '')
        .replace('heap: array<u32>', 'heap: array<atomic<u32>>')
        .replace(/(?<!&)\bheap\[([^\]]*)\] = ([^;]*);/g, 'atomicStore(&heap[$1], $2);')
        .replace(/(?<!&)\bheap\[([^\]]*)\]/g, 'atomicLoad(&heap[$1])');
  },

  $fakeOwlGpuPipelines__deps: ['$fakeOwlGpu', '$fakeOwlStackWords', '$fakeOwlAtomicHeap', '$fakeOwlGpuOpts', 'fakeOwlGpuSetOptions'],
  $fakeOwlGpuPipelines: async function(code, what) {
    const device = fakeOwlGpu.device;
    if (/^\/\/@atomic-heap/m.test(code)) code = fakeOwlAtomicHeap(code);
    const stackWords = fakeOwlStackWords(code);
    if (stackWords) code = code.replace(/^const StackWords: u32 = \d+u;$/m, 'const StackWords: u32 = ' + stackWords + 'u;');
    if (fakeOwlGpuOpts.tileMs === undefined)
      _fakeOwlGpuSetOptions(0, 0, 0);
    if (fakeOwlGpuOpts.debug) out('fakeOwl: ' + what + ': ' + (stackWords ? stackWords * 4 + ' bytes of stack' : 'the runtime\'s stack size'));
    const module = device.createShaderModule({ code: code });
    const info = await module.getCompilationInfo();
    let failed = false;
    for (const m of info.messages) {
      (m.type === 'error' ? err : out)('fakeOwl: WGSL ' + m.type + ' at ' + m.lineNum + ':' + m.linePos + ': ' + m.message);
      failed = failed || m.type === 'error';
    }
    if (failed) return null;
    return { module: module, what: what, size: code.length, compiled: [],
             stackWords: stackWords || 2048 };
  },

  // The pipeline of an entry point (0 fakeOwlLaunch, 1 fakeOwlBoundsLaunch,
  // 2 + k fakeOwlKernel<k>)
  $fakeOwlGpuPipeline__deps: ['$fakeOwlGpu'],
  $fakeOwlGpuPipeline: async function(pipelines, entryPoint) {
    if (pipelines.compiled[entryPoint]) return pipelines.compiled[entryPoint];
    const t0 = performance.now();
    const name = ['fakeOwlLaunch', 'fakeOwlBoundsLaunch'][entryPoint] || 'fakeOwlKernel' + (entryPoint - 2);
    try {
      pipelines.compiled[entryPoint] = await fakeOwlGpu.device.createComputePipelineAsync(
          { layout: 'auto', compute: { module: pipelines.module, entryPoint: name } });
    } catch (e) {
      err('fakeOwl: pipeline creation failed: ' + e.message);
      return null;
    }
    out('fakeOwl: compiled ' + name + ' of ' + pipelines.what + ' (' + pipelines.size + ' bytes of WGSL) in '
        + (performance.now() - t0).toFixed(0) + ' ms');
    return pipelines.compiled[entryPoint];
  },

  // A module's data buffer, of parts (each { base, size, segments }: the
  // data of a module at base, see fake_owl_wgsl's //@ddata lines)
  $fakeOwlGpuData__deps: ['$fakeOwlGpu'],
  $fakeOwlGpuData: function(parts) {
    const device = fakeOwlGpu.device;
    let size = 16;
    for (const p of parts) size = Math.max(size, p.base + p.size);
    const ddata = device.createBuffer({ size: size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    for (const p of parts)
      for (const s of p.segments) {
        const padded = new Uint8Array((s.bytes.length + 3) & ~3);
        padded.set(s.bytes);
        device.queue.writeBuffer(ddata, p.base + (s.offset & ~3), padded);
      }
    return ddata;
  },

  fakeOwlGpuLoadModule__deps: ['$fakeOwlGpu', '$fakeOwlGpuPipelines', '$fakeOwlGpuData'],
  fakeOwlGpuLoadModule__async: true,
  fakeOwlGpuLoadModule: async function(wgslPtr) {
    const g = fakeOwlGpu;
    const code = UTF8ToString(wgslPtr);

    // The module's data (see fake_owl_wgsl): //@ddata size N, then
    // //@ddata offset base64 per segment; where the launch parameters go:
    // //@sym optixLaunchParams offset
    let ddataSize = 16;
    let paramsOffset = -1;
    const segments = [];
    for (const line of code.split('\n')) {
      if (line.startsWith('//@sym optixLaunchParams ')) { paramsOffset = Number(line.substring(25)); continue; }
      if (!line.startsWith('//@ddata ')) continue;
      const parts = line.substring(9).trim().split(' ');
      if (parts[0] === 'size') { ddataSize = Math.max(16, Math.ceil(Number(parts[1]) / 16) * 16); continue; }
      const bin = atob(parts[1]);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; ++i) bytes[i] = bin.charCodeAt(i);
      segments.push({ offset: Number(parts[0]), bytes: bytes });
    }

    // (kernels get a shader module each, when first launched: they differ
    // in the stack they need, and in whether the heap is atomic)
    const kernels = /^fn fakeOwlKernel0\(/m.test(code);
    const pipelines = kernels ? null : await fakeOwlGpuPipelines(code, 'module');
    if (!kernels && !pipelines) return 0;
    const data = { size: ddataSize, segments: segments, paramsOffset: paramsOffset };
    g.modules.push({
      code: code, data: data, pipelines: pipelines, kernels: kernels ? [] : null,
      ddata: fakeOwlGpuData([{ base: 0, size: ddataSize, segments: segments }]),
      paramsOffsets: paramsOffset >= 0 ? [paramsOffset] : [],
    });
    return g.modules.length;
  },

  // A module for launches with programs of several modules (ids: of
  // loaded modules, the ray generation program's first): one pipeline of
  // the runtime, then per module a copy of the runtime's functions that
  // touch module data (between its @permodule markers, reading the
  // module's part of one data buffer) and the module's functions (names
  // prefixed with m<k>_), and dispatch functions over the programs of all.
  // Programs that trace are cloned per trace level in their own modules
  // (fake_owl_wgsl), so dispatch functions of level l call those clones,
  // and other programs as they are.
  fakeOwlGpuCombineModules__deps: ['$fakeOwlGpu', '$fakeOwlGpuPipelines', '$fakeOwlGpuData', '$fakeOwlGpuOpts'],
  fakeOwlGpuCombineModules__async: true,
  // (programsPtr, numPrograms: the ids of the programs the launches use,
  // the only ones dispatched: Tint leaves out the others, Metal takes long
  // to compile big ones; those of user geometry's any-hit programs, which
  // intersection programs call, have the bits 0x55555555 flipped)
  fakeOwlGpuCombineModules: async function(idsPtr, n, programsPtr, numPrograms) {
    const g = fakeOwlGpu;
    // (addresses above 2 GB arrive negative)
    idsPtr >>>= 0; n >>>= 0; programsPtr >>>= 0; numPrograms >>>= 0;
    const ids = Array.from(HEAP32.subarray(idsPtr >>> 2, (idsPtr >>> 2) + n));
    const used = new Set(Array.from(HEAPU32.subarray(programsPtr >>> 2, (programsPtr >>> 2) + numPrograms),
                                    (id) => '0x' + id.toString(16) + 'u'));
    const key = ids.join(',') + ':' + Array.from(used).sort().join(',');
    g.combined = g.combined || new Map();
    if (g.combined.has(key)) return g.combined.get(key);
    const mods = ids.map((id) => g.modules[id - 1]);
    if (mods.some((m) => !m || !m.code)) return 0;

    const moduleMarker = '// ---- module ----';
    const first = mods[0].code;
    const runtime = first.substring(0, first.indexOf(moduleMarker));
    const pb = runtime.indexOf('//@permodule-begin');
    const pe = runtime.indexOf('//@permodule-end');
    if (pb < 0 || pe < 0) { err('fakeOwl: the modules are too old to combine (rebuild them)'); return 0; }
    const perModule = runtime.substring(pb, pe);
    const perModuleNames = Array.from(perModule.matchAll(/\bfn\s+(\w+)\s*\(/g), (x) => x[1]);
    const ident = /\b[A-Za-z_]\w*\b/g;

    let code = runtime.substring(0, pb) + runtime.substring(pe) + '\n';
    const dispatch = []; // per module: Map name -> { params, cases }
    const parts = [];
    let base = 0;
    for (let k = 0; k < mods.length; ++k) {
      const prefix = 'm' + k + '_';
      const m = mods[k];
      parts.push({ base: base, size: m.data.size, segments: m.data.segments });

      // the runtime's functions on module data, for this module's part
      const memNames = new Set(perModuleNames);
      let mem = perModule.replace(ident, (w) => memNames.has(w) ? prefix + w : w);
      mem = mem.replace(/ddata\[([^\]]*)\]/g, (all, index) => 'ddata[' + (base >> 2) + 'u + (' + index + ')]');

      // the module's functions and globals, without the //@ lines (data)
      let part = m.code.substring(m.code.indexOf(moduleMarker)).split('\n')
          .filter((line) => !line.startsWith('//@ddata') && !line.startsWith('//@sym')).join('\n');
      const db = part.indexOf('//@dispatch-begin');
      const de = part.indexOf('//@dispatch-end');
      if (db < 0 || de < 0) { err('fakeOwl: the modules are too old to combine (rebuild them)'); return 0; }
      let disp = part.substring(db, de);
      part = part.substring(0, db) + part.substring(de);
      const own = new Set(perModuleNames);
      for (const x of part.matchAll(/\bfn\s+(\w+)\s*\(/g)) own.add(x[1]);
      for (const x of part.matchAll(/(?:var<private>|const)\s+(\w+)\s*:/g)) own.add(x[1]);
      const rename = (w) => own.has(w) ? prefix + w : w;
      part = part.replace(ident, rename);
      disp = disp.replace(ident, rename);
      code += '\n// ---- module ' + k + ' ----\n\n' + mem + '\n' + part + '\n';

      const fns = new Map();
      for (const x of disp.matchAll(/fn (imp_\w+)\(([^)]*)\)\s*\{\s*switch id \{([\s\S]*?)default: \{\}/g))
        fns.set(x[1], { params: x[2], cases: x[3].split('\n').filter((line) => line.trim().startsWith('case ')) });
      dispatch.push(fns);
      base += Math.ceil(m.data.size / 16) * 16;
    }

    // dispatch functions over all modules' programs
    const names = new Set();
    for (const fns of dispatch) for (const name of fns.keys()) names.add(name);
    for (const name of names) {
      const baseName = name.replace(/_t\d+$/, '');
      let params = null;
      const seen = new Map();
      const cases = [];
      for (let k = 0; k < dispatch.length; ++k) {
        const fn = dispatch[k].get(name) || dispatch[k].get(baseName);
        if (!fn) continue;
        params = params === null ? fn.params : params;
        for (const c of fn.cases) {
          const id = c.trim().split(/\s+/)[1].replace(/:$/, '');
          if (!used.has(baseName == 'imp_fakeOwlCallUserAnyHit' ? '0x' + ((Number(id.slice(0, -1)) ^ 0x55555555) >>> 0).toString(16) + 'u' : id)) continue;
          if (seen.has(id)) {
            if (seen.get(id) !== k) err('fakeOwl: programs of several modules have the same name (' + c.trim() + '), one is not called');
            continue;
          }
          seen.set(id, k);
          cases.push(c);
        }
      }
      code += 'fn ' + name + '(' + params + ')\n{\n  switch id {\n' + cases.join('\n') + (cases.length ? '\n' : '') + '    default: {}\n  }\n}\n\n';
      if (fakeOwlGpuOpts.debug) out('fakeOwl: ' + name + ' of the pipeline: ' + cases.map((c) => c.trim().replace(/^case (\w+): .*\/\/ /, '$1 ')).join(', '));
    }

    // the entry points the runtime calls: the ray generation module's
    const bounds = code.match(/fn m0_fakeOwlDeviceBounds\(([^)]*)\)/);
    code += 'fn fakeOwlDeviceRayGen() { m0_fakeOwlDeviceRayGen(); }\n';
    if (bounds) {
      const args = bounds[1].split(',').filter((p) => p.trim()).map((p) => p.split(':')[0].trim());
      code += 'fn fakeOwlDeviceBounds(' + bounds[1] + ') { m0_fakeOwlDeviceBounds(' + args.join(', ') + '); }\n';
    }

    const pipelines = await fakeOwlGpuPipelines(code, 'a pipeline of ' + n + ' modules');
    if (!pipelines) return 0;
    const paramsOffsets = [];
    for (let k = 0; k < mods.length; ++k)
      if (mods[k].data.paramsOffset >= 0) paramsOffsets.push(parts[k].base + mods[k].data.paramsOffset);
    g.modules.push({ code: null, pipelines: pipelines, ddata: fakeOwlGpuData(parts), paramsOffsets: paramsOffsets });
    g.combined.set(key, g.modules.length);
    return g.modules.length;
  },

  // The pipelines of a module of kernels for its kernel k
  $fakeOwlGpuKernel__deps: ['$fakeOwlGpuPipelines'],
  $fakeOwlGpuKernel: async function(m, k) {
    if (m.kernels[k]) return m.kernels[k];
    const name = 'fakeOwlKernel' + k;
    const what = (m.code.match(new RegExp('^// (.*)\\n@compute[^\\n]*\\nfn ' + name + '\\(', 'm')) || ['', name])[1]
        .replace(/^.*KernelEntry<&\(?/, '').replace(/\(.*$/, '');
    const code = m.code.split('\n').filter((line) =>
        !(line.startsWith('//@stack root ') || line.startsWith('//@atomic-heap ')) || line.split(' ').includes(name)).join('\n');
    return m.kernels[k] = await fakeOwlGpuPipelines(code, 'kernel ' + what);
  },

  // Copies ranges of the GPU heap, [begin, end) (words), to host memory
  fakeOwlGpuRead__deps: ['$fakeOwlGpu'],
  fakeOwlGpuRead__async: true,
  fakeOwlGpuRead: async function(list, n) {
    const g = fakeOwlGpu;
    if (!g || !g.heap) return 0;
    list >>>= 2;
    const ranges = [];
    for (let i = 0; i < n; ++i) ranges.push([HEAPU32[list + 2 * i], HEAPU32[list + 2 * i + 1]]);
    // (in parts: a readback buffer of a limited size)
    const most = 67108864;
    for (let i = 0; i < ranges.length;) {
      const parts = [];
      let total = 0;
      while (i < ranges.length && total < most) {
        const r = ranges[i], bytes = Math.min(r[1] - r[0], most - total);
        parts.push([r[0], bytes, total]);
        total += bytes;
        r[0] += bytes;
        if (r[0] >= r[1]) ++i;
      }
      const bytes = (total + 7) & ~7; // (mapAsync wants multiples of 8)
      if (!g.readBuffer || g.readBuffer.size < bytes) {
        if (g.readBuffer) g.readBuffer.destroy();
        g.readBuffer = g.device.createBuffer({ size: Math.ceil(bytes / 1048576) * 1048576, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      const enc = g.device.createCommandEncoder();
      for (const p of parts) enc.copyBufferToBuffer(g.heap, p[0], g.readBuffer, p[2], p[1]);
      g.device.queue.submit([enc.finish()]);
      await g.readBuffer.mapAsync(GPUMapMode.READ, 0, bytes);
      const mapped = new Uint8Array(g.readBuffer.getMappedRange(0, bytes));
      for (const p of parts) HEAPU8.set(mapped.subarray(p[2], p[2] + p[1]), p[0]);
      g.readBuffer.unmap();
      g.bytesRead = (g.bytesRead || 0) + total;
    }
    return 1;
  },

  // Copies the words marked in bits (bits[m - bitsBase]: words 32 * m and
  // on, for m in [m0, m1)) from result, whose first is heap word base, to
  // heap; returns how many. A function of its own, as that is slow in a
  // closure, and frame buffers may be a million of them
  $fakeOwlCopyMarked: function(heap, result, base, bits, bitsBase, m0, m1) {
    let n = 0;
    for (let m = m0; m < m1; ++m) {
      let x = bits[m - bitsBase] | 0;
      if (m == 0) x &= ~15; // (the null page's records)
      if (x == -1) {
        // (all: with those after it that are)
        const first = m * 32;
        while (m + 1 < m1 && bits[m + 1 - bitsBase] == 0xffffffff) ++m;
        const end = (m + 1) * 32;
        heap.set(result.subarray(first - base, end - base), first);
        n += end - first;
        continue;
      }
      while (x) {
        const i = m * 32 + 31 - Math.clz32(x);
        x &= ~(1 << (i & 31));
        heap[i] = result[i - base];
        ++n;
      }
    }
    return n;
  },

  // entryPoint: 0 ray generation (w x h), 1 bounds programs (w of them),
  // 2 + k kernel k (w threads; params: the grid's and blocks' dimensions)
  fakeOwlGpuLaunch__deps: ['$fakeOwlGpu', '$fakeOwlCopyMarked', '$fakeOwlGpuKernel', '$fakeOwlGpuPipeline', '$fakeOwlGpuOpts', 'fakeOwlGpuSetOptions'],
  fakeOwlGpuLaunch__async: true,
  fakeOwlGpuLaunch: async function(moduleId, entryPoint, launch, w, h, heapTop, params, paramsSize, mirror) {
    const g = fakeOwlGpu;
    const device = g.device;
    const m = g.modules[moduleId - 1];
    if (!m) return 0;
    launch >>>= 0; w >>>= 0; h >>>= 0; heapTop >>>= 0; params >>>= 0; paramsSize >>>= 0; mirror >>>= 0;
    const isKernel = entryPoint >= 2;
    const pipelines = isKernel ? await fakeOwlGpuKernel(m, entryPoint - 2) : m.pipelines;
    const pipeline = pipelines && await fakeOwlGpuPipeline(pipelines, entryPoint);
    if (!pipeline) return 0;
    const dims = new Uint32Array(8);
    if (isKernel) {
      dims.set(HEAPU32.subarray(params >>> 2, (params >>> 2) + 3), 0);
      dims.set(HEAPU32.subarray((params >>> 2) + 3, (params >>> 2) + 6), 4);
      paramsSize = 0;
    }

    // The host's memory is mirrored (see Mirror in WebGPU.cpp, whose Info
    // "mirror" points to: mode, uploads, regions, and what was copied back
    // to them, as pairs of addresses [begin, end)). Incremental (mode 0):
    // uploaded where the host changed it, and of the pages (4 KB) the
    // launch's stores marked in "dirty", what is in a region copied back.
    // Device code may also store elsewhere (e.g. into malloc() memory),
    // where the GPU heap may be older than host memory: of pages with
    // anything outside regions, the words stores marked in "stored" are
    // copied back.
    // Full (mode 1): uploaded whole, and the dirty pages compared with what
    // was uploaded (kept in "before": the host may change memory during the
    // launch, in other threads). Check (mode 2): incremental, and checks
    // that the upload made the GPU heap equal host memory in the regions,
    // then uploads it whole.
    const info = mirror >>> 2;
    const mirrorMode = !mirror ? 1 : fakeOwlGpuOpts.mirror !== undefined ? fakeOwlGpuOpts.mirror : HEAPU32[info];
    const full = mirrorMode == 1;
    const size = Math.max(16, Math.ceil(heapTop / 4) * 4);
    const pageShift = 12, pageSize = 1 << pageShift;
    if (!g.heap || g.heap.size < size) {
      const old = g.heap;
      if (old) { if (g.before) { g.before.destroy(); g.readbackBefore.destroy(); } g.dirty.destroy(); g.dirtyRead.destroy(); g.stored.destroy(); g.storedRead.destroy(); }
      const cap = Math.min(Math.floor(device.limits.maxStorageBufferBindingSize / pageSize) * pageSize,
                           Math.max(Math.ceil(size / pageSize) * pageSize, Math.ceil(Math.min(size * 1.25, size + 134217728) / 1048576) * 1048576));
      if (cap < size) { err('fakeOwl: host memory exceeds the largest storage buffer'); return 0; }
      g.heap = device.createBuffer({ size: cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      g.before = g.readbackBefore = null;
      if (full) {
        g.before = device.createBuffer({ size: cap, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        g.readbackBefore = device.createBuffer({ size: cap, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      // (a bit per word: 128 bytes per page)
      g.stored = device.createBuffer({ size: cap / 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      g.storedRead = device.createBuffer({ size: cap / 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      if (old && !full) {
        // (it may be newer than host memory)
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(old, 0, g.heap, 0, g.mirrored);
        device.queue.submit([enc.finish()]);
      } else {
        g.mirrored = 0; // (bytes of host memory uploaded at least once)
      }
      if (old) old.destroy();
      const dirtySize = Math.ceil(cap / pageSize / 4) * 16;
      g.dirty = device.createBuffer({ size: dirtySize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      g.dirtyRead = device.createBuffer({ size: dirtySize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    // (what is copied back, packed: as big as needed)
    const readback = (bytes) => {
      if (!g.readback || g.readback.size < bytes) {
        if (g.readback) g.readback.destroy();
        g.readback = device.createBuffer({ size: Math.ceil(bytes / 1048576) * 1048576, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      return g.readback;
    };
    const numPages = Math.ceil(size / pageSize);
    const dirtyBytes = Math.ceil(numPages / 4) * 16;
    if (paramsSize > 0) {
      if (m.paramsOffsets.length == 0) {
        err('fakeOwl: the module has no optixLaunchParams for the launch parameters');
      } else {
        const bytes = new Uint8Array((paramsSize + 3) & ~3);
        bytes.set(HEAPU8.subarray(params, params + paramsSize));
        for (const offset of m.paramsOffsets)
          device.queue.writeBuffer(m.ddata, offset, bytes);
        if (g.debug && g.launches < 3) out('fakeOwl: ' + paramsSize + ' bytes of launch params at 0x' + params.toString(16) + ': ' + Array.from(new Uint32Array(bytes.buffer, 0, Math.min(8, bytes.length >> 2))).map((v) => '0x' + v.toString(16)).join(' '));
      }
    }

    // Ray generation runs in tiles of bands of rows, one submit each, waited for:
    // GPUs end command buffers that run too long (here: somewhere below
    // half a second, and sooner when the GPU is kept busy without gaps), so
    // tiles are sized to take about 75 ms (?fakeOwlTileMs=n), from what
    // the module's last tile took, changing at most 2x per tile. Tiles take
    // bands of 8 rows in a scattered order (see Uniforms in
    // WebGPURuntime.wgsl), so each is a sample of the whole image, and
    // costs about the same per pixel. ?fakeOwlTilePixels=n in the page's URL fixes the size. Bounds
    // programs run in one go.
    if (fakeOwlGpuOpts.tileMs === undefined)
      _fakeOwlGpuSetOptions(0, 0, 0);
    g.fixedTilePixels = fakeOwlGpuOpts.tilePixels;
    g.tileMs = fakeOwlGpuOpts.tileMs;
    g.debug = fakeOwlGpuOpts.debug;
    // Below about this many pixels, GPUs are not filled, and tiles take
    // as long as their slowest pixels, however few there are
    const minTilePixels = 16384;
    m.tilePixels = m.tilePixels || minTilePixels;
    const tilePixels = () => g.fixedTilePixels || m.tilePixels;

    // the regions, and the pages' marks for stores (incremental, check):
    // 0 in regions, 2 with anything outside them (see markSt)
    const regions = [];
    const marks = new Uint32Array(dirtyBytes >>> 2);
    if (!full) {
      marks.fill(2);
      const numRegions = HEAPU32[info + 3], regionList = HEAPU32[info + 4] >>> 2, lazyList = HEAPU32[info + 8] >>> 2;
      for (let i = 0; i < numRegions; ++i) {
        const b = HEAPU32[regionList + 2 * i], e = HEAPU32[regionList + 2 * i + 1];
        regions.push([b, e, HEAPU32[lazyList + i]]);
        for (let p = Math.ceil(b / pageSize), pe = Math.floor(e / pageSize); p < pe; ++p) marks[p] = 0;
      }
    }

    const t0 = performance.now();
    let uploaded = 0;
    // (in parts: one writeBuffer() of more than 2 GB loses the device)
    const writeHeap = (offset, bytes) => {
      for (let done = 0; done < bytes; done += 268435456)
        device.queue.writeBuffer(g.heap, offset + done, HEAPU8, offset + done, Math.min(268435456, bytes - done));
    };
    if (full) {
      writeHeap(0, size);
      uploaded = size;
    } else {
      if (g.mirrored < size) {
        writeHeap(g.mirrored, size - g.mirrored);
        uploaded += size - g.mirrored;
      }
      const n = HEAPU32[info + 1], list = HEAPU32[info + 2] >>> 2;
      for (let i = 0; i < n; ++i) {
        // (>>> 0: addresses above 2 GB are negative after & ~3)
        const b = (HEAPU32[list + 2 * i] & ~3) >>> 0, e = Math.min(((HEAPU32[list + 2 * i + 1] + 3) & ~3) >>> 0, g.mirrored);
        if (b >= e) continue;
        device.queue.writeBuffer(g.heap, b, HEAPU8, b, e - b);
        uploaded += e - b;
      }
      g.mirrored = Math.max(g.mirrored, size);
      if (mirrorMode == 2) {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(g.heap, 0, readback(size), 0, size);
        device.queue.submit([enc.finish()]);
        await g.readback.mapAsync(GPUMapMode.READ, 0, size);
        const gpu = new Uint32Array(g.readback.getMappedRange(0, size));
        const host = new Uint32Array(HEAPU8.buffer, 0, size >>> 2);
        // (in regions: the host changes the rest of its memory all the
        // time, which device code does not read)
        const ranges = []; let words = 0;
        for (const r of regions)
          for (let i = (r[0] + 3) >>> 2, e = Math.min(r[1], size) >>> 2; i < e; ++i) {
            if (gpu[i] === host[i]) continue;
            ++words;
            const q = ranges[ranges.length - 1];
            if (q && i * 4 - q[1] <= 64) q[1] = i * 4 + 4; else ranges.push([i * 4, i * 4 + 4]);
          }
        g.readback.unmap();
        if (ranges.length)
          out('fakeOwl: mirror check: the GPU heap differs from host memory in the regions in ' + words + ' words, ' + ranges.length + ' ranges: ' + ranges.slice(0, 16).map((r) => '0x' + r[0].toString(16) + '..0x' + r[1].toString(16)).join(' '));
        // (all of it: then stores outside regions are what differs after)
        writeHeap(0, size);
      }
    }
    device.queue.writeBuffer(g.dirty, 0, marks);
    const tSnap = performance.now();
    let tTiles = 0;
    g.uniforms = g.uniforms || [];
    let tile = 0;
    // bands of 8 rows (the workgroups' height), in a scattered order: band
    // index * stride modulo the number of bands, with a stride coprime to
    // it, near the golden ratio's share of it
    const bandRows = 8;
    const bands = entryPoint == 0 ? Math.max(1, Math.ceil(h / bandRows)) : 1;
    const gcd = (a, b) => b == 0 ? a : gcd(b, a % b);
    let bandStride = Math.max(1, Math.round(bands * 0.618));
    while (gcd(bandStride, bands) != 1) ++bandStride;
    // kernels: workgroups of 64 threads, up to 65535 per dispatch, and as
    // many as run in about the same time as tiles of rays. Few at first: a
    // thread may do a lot (e.g. each rasterize a cell of a coarse grid into
    // a fine one). Such a thread takes as long however few run beside it,
    // but the system only ends its command buffer if they fill the GPU, so
    // after a slow piece, they stay few in the rest of the launch.
    const minGroups = 16, slowMs = 50;
    let slow = false;
    if (isKernel && uploaded > 16777216 && Math.ceil(w / 64) > minGroups)
      await device.queue.onSubmittedWorkDone(); // (not to time the upload)
    const maxGroups = 65535;
    pipelines.tileGroups = pipelines.tileGroups || minGroups;
    const rowIndices = isKernel ? Math.ceil(w / 64) : bands;
    for (let originY = 0; originY < rowIndices; ++tile) {
      const rows = isKernel ? Math.min(rowIndices - originY, pipelines.tileGroups) : entryPoint == 0 ? Math.min(rowIndices - originY, Math.max(1, Math.floor(tilePixels() / Math.max(w * bandRows, 1)))) : 1;
      if (g.uniforms.length <= tile)
        g.uniforms.push(device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
      device.queue.writeBuffer(g.uniforms[tile], 0, new Uint32Array([launch, w, h, isKernel ? originY * 64 : originY, originY + rows, bandStride, 0, 0, ...dims]));
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: g.heap, size: size } },
          { binding: 1, resource: { buffer: m.ddata } },
          { binding: 2, resource: { buffer: g.uniforms[tile] } },
          { binding: 3, resource: { buffer: g.dirty, size: dirtyBytes } },
          { binding: 4, resource: { buffer: g.stored, size: Math.ceil(size / 128) * 4 } },
        ],
      });
      const encoder = device.createCommandEncoder();
      if (tile == 0) {
        if (full)
          encoder.copyBufferToBuffer(g.heap, 0, g.before, 0, size);
      }
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      if (isKernel) {
        pass.dispatchWorkgroups(rows, 1, 1);
      } else if (entryPoint == 0) {
        pass.dispatchWorkgroups(Math.ceil(w / 8), rows, 1);
      } else {
        const groups = Math.ceil(w / 64);
        pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535), 1);
      }
      pass.end();
      originY += rows;
      const last = entryPoint == 1 || originY >= rowIndices;
      if (last)
        encoder.copyBufferToBuffer(g.dirty, 0, g.dirtyRead, 0, dirtyBytes);
      const ts = performance.now();
      device.queue.submit([encoder.finish()]);
      if (!last && isKernel) {
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - ts;
        tTiles += ms;
        slow = slow || ms > slowMs;
        pipelines.tileGroups = Math.max(minGroups, Math.min(maxGroups, Math.ceil(rows * (slow ? 1.25 : 4)), Math.max(rows >> 2, Math.floor(rows * g.tileMs / Math.max(ms, 1)))));
        if (g.debug && ms > slowMs) out('fakeOwl: ' + pipelines.what + ': groups ' + (originY - rows) + '..' + originY + ' of ' + rowIndices + ': ' + ms.toFixed(1) + ' ms');
      } else if (!last && entryPoint == 0) {
        // (Tiles run one after another on the GPU, as they write the same
        // buffer, so there is nothing to gain from submitting the next
        // before this is done.) A tile takes at least as long as its
        // slowest pixel, so fewer, larger tiles are faster.
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - ts;
        tTiles += ms;
        const pixels = rows * bandRows * w;
        m.tilePixels = Math.max(minTilePixels, Math.min(pixels * 2, Math.max(pixels / 2, pixels * g.tileMs / Math.max(ms, 1))));
        if (g.debug) out('fakeOwl: tile ' + tile + ': bands ' + (originY - rows) + '..' + originY + ' of ' + bands + ' (' + rows * bandRows * w + ' pixels): ' + ms.toFixed(1) + ' ms');
      }
    }
    const tLast = performance.now();
    await g.dirtyRead.mapAsync(GPUMapMode.READ, 0, dirtyBytes);
    const flags = new Uint32Array(g.dirtyRead.getMappedRange(0, dirtyBytes));
    if (full) flags[0] = 1; // (--debug-stores' records, see dbgSt)
    const runs = [], wordRuns = []; // of dirty pages: [first, end); of those with words marked
    for (let p = 0; p < numPages; ++p) {
      if (!flags[p] || flags[p] == 2) continue;
      const list = flags[p] == 3 ? wordRuns : runs;
      const r = list[list.length - 1];
      if (r && r[1] == p) r[1] = p + 1; else list.push([p, p + 1]);
    }
    g.dirtyRead.unmap();
    let copiedBack = 0, outside = 0;
    if (full) {
      const copies = device.createCommandEncoder();
      readback(size);
      for (const r of runs) {
        const offset = r[0] * pageSize, bytes = Math.min(r[1] * pageSize, size) - offset;
        copies.copyBufferToBuffer(g.heap, offset, g.readback, offset, bytes);
        copies.copyBufferToBuffer(g.before, offset, g.readbackBefore, offset, bytes);
      }
      device.queue.submit([copies.finish()]);
      const lo = runs[0][0] * pageSize, hi = Math.min(runs[runs.length - 1][1] * pageSize, size);
      await Promise.all([g.readback.mapAsync(GPUMapMode.READ, lo, hi - lo), g.readbackBefore.mapAsync(GPUMapMode.READ, lo, hi - lo)]);
      const result = new Uint32Array(g.readback.getMappedRange(lo, hi - lo));
      const before = new Uint32Array(g.readbackBefore.getMappedRange(lo, hi - lo));
      const heap = new Uint32Array(HEAPU8.buffer, 0, size >>> 2);
      const base = lo >>> 2; // (result[i - base] is heap word i)
      if (g.debug) {
        // the address ranges the launch changed (gaps up to 64 bytes joined)
        const ranges = [];
        for (const r of runs)
          for (let i = r[0] * pageSize >>> 2, e = Math.min(r[1] * pageSize, size) >>> 2; i < e; ++i) {
            if (result[i - base] === before[i - base]) continue;
            const q = ranges[ranges.length - 1];
            if (q && i * 4 - q[1] <= 64) q[1] = i * 4 + 4; else ranges.push([i * 4, i * 4 + 4]);
          }
        if (result[2 - base] !== before[2 - base]) out('fakeOwl: out of bounds store to 0x' + result[1 - base].toString(16) + ' at site ' + result[2 - base] + ' (see //@site in the WGSL)');
        out('fakeOwl: launch changed ' + ranges.length + ' ranges in ' + runs.length + ' runs of dirty pages (' + runs.map((r) => '0x' + (r[0] * pageSize).toString(16) + '..0x' + (r[1] * pageSize).toString(16)).join(' ') + '): ' + ranges.slice(0, 8).map((r) => '0x' + r[0].toString(16) + '..0x' + r[1].toString(16)).join(' '));
      }
      // (the null page's words are --debug-stores' records, see dbgSt)
      for (const r of runs)
        for (let i = Math.max(4, r[0] * pageSize >>> 2), e = Math.min(r[1] * pageSize, size) >>> 2; i < e; ++i)
          if (result[i - base] !== before[i - base]) heap[i] = result[i - base];
      g.readback.unmap();
      g.readbackBefore.unmap();
      for (const r of runs) copiedBack += (r[1] - r[0]) * pageSize;
    } else {
      // dirty pages in regions go back; of the others, the words stored
      // (of lazy regions, only where: Mirror asks for it when the host
      // reads them)
      const inside = [], stale = []; // [begin, end), bytes
      let k = 0;
      for (const r of runs) {
        const b = r[0] * pageSize, e = Math.min(r[1] * pageSize, size);
        while (k < regions.length && regions[k][1] <= b) ++k;
        for (let j = k; j < regions.length && regions[j][0] < e; ++j) {
          const rb = Math.max(regions[j][0], b), re = Math.min(regions[j][1], e);
          if (rb < re) (regions[j][2] && mirrorMode == 0 ? stale : inside).push([rb, re]);
        }
      }
      const copies = device.createCommandEncoder();
      const parts = []; // { b, e: of the heap, at: in the readback buffer }
      let total = 0, bitsLo = g.stored.size, bitsHi = 0;
      const part = (b, e) => { parts.push({ b: b, e: e, at: total }); total += e - b; };
      for (const r of inside) part((r[0] & ~3) >>> 0, Math.min(((r[1] + 3) & ~3) >>> 0, size));
      for (const r of wordRuns) part(r[0] * pageSize, Math.min(r[1] * pageSize, size));
      total = (total + 7) & ~7; // (mapAsync wants multiples of 8)
      if (total) readback(total);
      for (const p of parts) copies.copyBufferToBuffer(g.heap, p.b, g.readback, p.at, p.e - p.b);
      for (const r of wordRuns) {
        const bb = r[0] * 128, be = r[1] * 128;
        copies.copyBufferToBuffer(g.stored, bb, g.storedRead, bb, be - bb);
        copies.clearBuffer(g.stored, bb, be - bb); // (for the next launch)
        bitsLo = Math.min(bitsLo, bb); bitsHi = Math.max(bitsHi, be);
      }
      device.queue.submit([copies.finish()]);
      if (total) {
        const maps = [g.readback.mapAsync(GPUMapMode.READ, 0, total)];
        if (bitsLo < bitsHi) maps.push(g.storedRead.mapAsync(GPUMapMode.READ, bitsLo, bitsHi - bitsLo));
        await Promise.all(maps);
        const mapped = new Uint8Array(g.readback.getMappedRange(0, total));
        inside.forEach((r, i) => {
          const at = parts[i].at - parts[i].b;
          HEAPU8.set(mapped.subarray(r[0] + at, r[1] + at), r[0]);
          copiedBack += r[1] - r[0];
        });
        if (bitsLo < bitsHi) {
          const result = new Uint32Array(mapped.buffer, mapped.byteOffset, mapped.byteLength >>> 2);
          const bits = new Uint32Array(g.storedRead.getMappedRange(bitsLo, bitsHi - bitsLo));
          const heap = new Uint32Array(HEAPU8.buffer, 0, size >>> 2);
          const bitsBase = bitsLo >>> 2;
          wordRuns.forEach((r, w) => {
            const p = parts[inside.length + w], base = (p.b - p.at) / 4; // (result[i - base] is heap word i)
            // (the null page's words are --debug-stores' records, see dbgSt)
            if (g.debug && r[0] == 0 && (bits[0] & 6) != 0) out('fakeOwl: out of bounds store to 0x' + result[1 - base].toString(16) + ' at site ' + result[2 - base] + ' (see //@site in the WGSL)');
            outside += fakeOwlCopyMarked(heap, result, base, bits, bitsBase, r[0] * 32, Math.min(r[1] * 32, Math.ceil(size / 128)));
          });
          g.storedRead.unmap();
          if (outside && g.debug && !g.warnedOutside) {
            g.warnedOutside = true;
            out('fakeOwl: launches store into pages outside the memory the device was given (cudaMalloc(), OWL buffers, ...): ' + outside + ' words, in pages ' + wordRuns.slice(0, 8).map((r) => '0x' + (r[0] * pageSize).toString(16) + '..0x' + (r[1] * pageSize).toString(16)).join(' '));
          }
        }
        g.readback.unmap();
      }
      // what went back to regions, for Mirror::finish()
      const cap = HEAPU32[info + 7], written = HEAPU32[info + 6] >>> 2;
      const nw = Math.min(inside.length, cap);
      for (let i = 0; i < nw; ++i) { HEAPU32[written + 2 * i] = inside[i][0]; HEAPU32[written + 2 * i + 1] = inside[i][1]; }
      HEAPU32[info + 5] = nw;
      // (too many: with what is between them, which is the same in both)
      while (stale.length > cap) {
        const joined = [];
        for (let i = 0; i < stale.length; i += 2) {
          const a = stale[i], b = stale[i + 1];
          if (!b) { joined.push(a); continue; }
          if (regions.some((r) => r[2] && r[0] <= a[0] && b[1] <= r[1])) joined.push([a[0], b[1]]);
          else joined.push(a, b);
        }
        if (joined.length == stale.length) break;
        stale.length = 0;
        for (const r of joined) stale.push(r);
      }
      const staleList = HEAPU32[info + 10] >>> 2;
      if (stale.length > cap) err('fakeOwl: more device memory regions stored into than can be kept track of');
      const ns = Math.min(stale.length, cap);
      for (let i = 0; i < ns; ++i) { HEAPU32[staleList + 2 * i] = stale[i][0]; HEAPU32[staleList + 2 * i + 1] = stale[i][1]; }
      HEAPU32[info + 9] = ns;
    }
    const tMapped = performance.now();
    g.lastLaunchMs = performance.now() - t0;
    if (g.debug && entryPoint != 1)
      out('fakeOwl: ' + (isKernel ? pipelines.what + ', ' + w + ' threads' : 'launch ' + w + 'x' + h) + ': ' + g.lastLaunchMs.toFixed(1) + ' ms: upload ' + (tSnap - t0).toFixed(1)
          + ', tiles but the last ' + tTiles.toFixed(1) + ', last tile, copy back and map ' + (tMapped - tLast).toFixed(1)
          + ', diff ' + (performance.now() - tMapped).toFixed(1) + ' (' + tile + ' tiles, ' + runs.length + ' runs of dirty pages; '
          + (uploaded / 1048576).toFixed(2) + ' MB uploaded, ' + (copiedBack / 1048576).toFixed(2) + ' MB copied back'
          + (full ? '' : ', ' + outside + ' words in pages outside regions') + ')');
    if (g.launches < 3 && entryPoint == 0) out('fakeOwl: launch ' + w + 'x' + h + ', ' + (size / 1048576).toFixed(1) + ' MB of host memory mirrored: ' + g.lastLaunchMs.toFixed(1) + ' ms');
    if (entryPoint == 0) g.launches += 1;
    return 1;
  },
});
