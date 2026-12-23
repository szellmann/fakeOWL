// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Emscripten's libc has sem_close() only with pthreads, but Visionaray's
// semaphore calls it (for an unnamed semaphore, where sem_destroy() is what
// counts): its thread pool, which the WebGPU backend makes for the CWBVH
// collapser without threads, has one. Weak, so builds with pthreads still
// link; as nothing names unnamed semaphores, there is nothing to close.

#ifdef __EMSCRIPTEN__

#include <semaphore.h>

extern "C" __attribute__((weak)) int sem_close(sem_t*)
{
    return 0;
}

#endif
