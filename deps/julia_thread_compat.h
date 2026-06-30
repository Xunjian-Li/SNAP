#pragma once
// ── Julia-compatible threading: prevent Julia's signal/Mach handlers
//    from interfering with C++ worker threads ──

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/thread_act.h>
#include <signal.h>
#include <pthread.h>

// Remove Julia's Mach exception handler from this thread
// so EXC_BAD_ACCESS (stack growth etc.) doesn't crash Julia
static inline void _julia_thread_detach() {
    // Reset Mach exception ports for this thread
    thread_set_exception_ports(
        mach_thread_self(),
        EXC_MASK_BAD_ACCESS | EXC_MASK_BAD_INSTRUCTION | EXC_MASK_ARITHMETIC,
        MACH_PORT_NULL,
        EXCEPTION_DEFAULT,
        MACHINE_THREAD_STATE
    );
    // Also block SIGUSR2 (Julia GC safepoint)
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGUSR2);
    sigaddset(&mask, SIGUSR1);
    pthread_sigmask(SIG_BLOCK, &mask, nullptr);
}

struct ScopedSignalBlocker {
    sigset_t old_mask;
    ScopedSignalBlocker() {
        sigset_t block_mask;
        sigemptyset(&block_mask);
        sigaddset(&block_mask, SIGUSR2);
        sigaddset(&block_mask, SIGUSR1);
        pthread_sigmask(SIG_BLOCK, &block_mask, &old_mask);
    }
    ~ScopedSignalBlocker() {
        pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
    }
};

#elif defined(__linux__)
#include <signal.h>
#include <pthread.h>

static inline void _julia_thread_detach() {
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGUSR2);
    pthread_sigmask(SIG_BLOCK, &mask, nullptr);
}

struct ScopedSignalBlocker {
    sigset_t old_mask;
    ScopedSignalBlocker() {
        sigset_t block_mask;
        sigemptyset(&block_mask);
        sigaddset(&block_mask, SIGUSR2);
        pthread_sigmask(SIG_BLOCK, &block_mask, &old_mask);
    }
    ~ScopedSignalBlocker() {
        pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
    }
};

#else
static inline void _julia_thread_detach() {}
struct ScopedSignalBlocker { ScopedSignalBlocker() {} };
#endif

// Call this at the START of every C++ worker thread body
#define JULIA_THREAD_INIT() _julia_thread_detach()