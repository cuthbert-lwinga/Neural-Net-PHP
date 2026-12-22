// One long-lived pool of worker threads, shared by everything.
// The original code started and joined 10 threads inside every matrix multiply;
// here threads start once and wait for work.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace nn {

class ThreadPool {
public:
    // workers = extra threads; the calling thread also does work, so total = workers + 1.
    explicit ThreadPool(size_t workers);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Total threads that run a parallel_for, counting the caller.
    size_t concurrency() const { return workers_.size() + 1; }

    // Calls fn(begin, end) over [0, n) in chunks of at least min_chunk items, and returns
    // when all are done. Runs inline when the work is small, when there are no workers, or
    // when called from inside a pool thread (so nested calls can never deadlock).
    // The first exception thrown by any chunk is rethrown here.
    void parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)>& fn);

    // Process-wide pool. Size: NEURALNET_THREADS env var if set, else hardware threads.
    static ThreadPool& global();
    // Replace the global pool (e.g. set_global_threads(1) for single-threaded runs).
    // Not safe while other threads are using the pool.
    static void set_global_threads(size_t total_threads);

private:
    void worker_loop();

#if defined(_WIN32)
    std::vector<std::thread> workers_;
#else
    std::vector<pthread_t> workers_;   // raw pthreads so workers get 8 MB stacks (musl's default is 128 KB)
#endif
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_ = false;
};

}  // namespace nn
