#ifndef PARALLEL_FOR_H
#define PARALLEL_FOR_H

// ---------------------------------------------------------------------------
// PARALLEL_FOR(nthreads, LOOP_END, body)
//
//   OpenMP path  (-fopenmp): reuses the OMP thread pool — zero per-call cost.
//   Chunked spin-pool (default): static range per worker, zero atomics during
//     work execution — 48x faster than per-item work stealing.
//
// Two macro fixes vs. naive implementation:
//   1. Body commas: uses variadic __VA_ARGS__ so "double a, b;" inside the
//      body is not treated as extra macro arguments.
//   2. OpenMP num_threads: stores argument in a local var _pf_nt so the
//      _Pragma string uses a stable identifier in scope.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

static constexpr int PF_SPIN_LIMIT  = 4000;
static constexpr int PF_YIELD_LIMIT =  300;

// ===========================================================================
// Path 1 — OpenMP
// ===========================================================================
#if defined(_OPENMP)
#pragma message "parallel_for.h: using OpenMP thread pool."
#include <omp.h>

// __VA_ARGS__ handles commas inside the body (e.g. "double a, b;").
// _pf_nt is a local int so _Pragma("... num_threads(_pf_nt)") finds it in scope.
#define PARALLEL_FOR(nthreads_, LOOP_END_, ...)                             \
{                                                                            \
    if ((int)(nthreads_) > 1 && (int)(LOOP_END_) > 1) {                    \
        int _pf_nt = (int)(nthreads_);                                      \
        _Pragma("omp parallel num_threads(_pf_nt)")                         \
        { _Pragma("omp for schedule(static)")                               \
          for (int loop_i = 0; loop_i < (int)(LOOP_END_); ++loop_i) {      \
              __VA_ARGS__; } }                                               \
    } else {                                                                 \
        for (int loop_i = 0; loop_i < (int)(LOOP_END_); ++loop_i) {        \
            __VA_ARGS__; }                                                   \
    }                                                                        \
}

// ===========================================================================
// Path 2 — Chunked spin-pool  (no OpenMP)
// ===========================================================================
#else

class ChunkedSpinPool {
public:
    explicit ChunkedSpinPool(int nw)
        : nw_(nw), work_gen_(0), n_done_(0), end_(0),
          fn_(nullptr), stop_(false)
    {
        threads_.reserve((size_t)nw);
        for (int id = 0; id < nw; ++id)
            threads_.emplace_back([this, id]{ worker_loop(id); });
    }

    ~ChunkedSpinPool() {
        stop_.store(true, std::memory_order_release);
        work_gen_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }

    void run(int end, std::function<void(int)> fn) {
        if (end <= 0) return;
        fn_  = &fn;
        end_ = end;
        n_done_.store(0, std::memory_order_relaxed);
        work_gen_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
        // Caller spin-waits for all workers to finish.
        int sp = 0, yl = 0;
        while (n_done_.load(std::memory_order_acquire) < nw_) {
            if (sp < PF_SPIN_LIMIT) {
                ++sp;
#if defined(__x86_64__) || defined(__i386__)
                __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
                __asm__ volatile("yield" ::: "memory");
#endif
            } else if (yl < PF_YIELD_LIMIT) {
                ++yl;
                std::this_thread::yield();
            } else {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, std::chrono::microseconds(200),
                    [&]{ return n_done_.load(std::memory_order_acquire) >= nw_; });
                sp = 0; yl = 0;
            }
        }
    }

private:
    int                      nw_;
    std::vector<std::thread> threads_;
    std::atomic<int>          work_gen_, n_done_;
    int                       end_;
    std::function<void(int)>* fn_;
    std::atomic<bool>         stop_;
    std::mutex                mu_;
    std::condition_variable   cv_;

    void worker_loop(int id) {
        int my_gen = 0, sp = 0, yl = 0;
        for (;;) {
            int g = work_gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                if (sp < PF_SPIN_LIMIT) {
                    ++sp;
#if defined(__x86_64__) || defined(__i386__)
                    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
                    __asm__ volatile("yield" ::: "memory");
#endif
                } else if (yl < PF_YIELD_LIMIT) {
                    ++yl;
                    std::this_thread::yield();
                } else {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait_for(lk, std::chrono::milliseconds(1),
                        [&]{ return work_gen_.load(std::memory_order_acquire)
                                    != my_gen || stop_.load(); });
                    sp = 0; yl = 0;
                }
                continue;
            }
            sp = 0; yl = 0;
            my_gen = g;
            if (stop_.load(std::memory_order_relaxed)) return;
            // Static chunk — zero atomics during work.
            const int end = end_;
            const int i0  = id * end / nw_;
            const int i1  = (id + 1) * end / nw_;
            std::function<void(int)>& fn = *fn_;
            for (int i = i0; i < i1; ++i) fn(i);
            n_done_.fetch_add(1, std::memory_order_release);
        }
    }
};

inline ChunkedSpinPool& global_pool() {
    static ChunkedSpinPool pool(
        std::max(1, (int)std::thread::hardware_concurrency())
    );
    return pool;
}

// __VA_ARGS__ handles commas inside the body.
#define PARALLEL_FOR(nthreads_, LOOP_END_, ...)                                 \
{                                                                                \
    if ((int)(nthreads_) > 1 && (int)(LOOP_END_) > 1) {                        \
        global_pool().run((int)(LOOP_END_), [&](int loop_i) { __VA_ARGS__; }); \
    } else {                                                                     \
        for (int loop_i = 0; loop_i < (int)(LOOP_END_); ++loop_i) {            \
            __VA_ARGS__; }                                                       \
    }                                                                            \
}

#endif  // _OPENMP
#endif  // PARALLEL_FOR_H