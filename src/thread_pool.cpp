#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <memory>

namespace nn {

namespace {
thread_local bool tl_in_pool = false;

size_t default_threads() {
    if (const char* env = std::getenv("NEURALNET_THREADS")) {
        long n = std::strtol(env, nullptr, 10);
        if (n >= 1 && n <= 1024) return static_cast<size_t>(n);
    }
    unsigned hw = std::thread::hardware_concurrency();
    return hw ? hw : 1;
}

// The global pool is deliberately never destroyed. Its destructor would join the worker threads
// during static destruction, and when the library is a DLL (PHP FFI on Windows) that happens under
// the loader lock, where joining a thread deadlocks: the process never exits. The OS reclaims the
// threads at exit anyway.
ThreadPool*& global_slot() {
    static ThreadPool* pool = nullptr;
    return pool;
}
}  // namespace

ThreadPool::ThreadPool(size_t workers) {
    workers_.reserve(workers);
#if defined(_WIN32)
    for (size_t i = 0; i < workers; ++i) workers_.emplace_back([this] { worker_loop(); });
#else
    // std::thread can't choose a stack size, and musl (Alpine) gives threads only 128 KB, which deep
    // Eigen kernels overflow. The library is loaded with dlopen (PHP FFI), so linker flags can't fix it.
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    for (size_t i = 0; i < workers; ++i) {
        pthread_t t;
        auto entry = [](void* self) -> void* {
            static_cast<ThreadPool*>(self)->worker_loop();
            return nullptr;
        };
        if (pthread_create(&t, &attr, entry, this) != 0) break;   // fewer workers is still correct
        workers_.push_back(t);
    }
    pthread_attr_destroy(&attr);
#endif
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
#if defined(_WIN32)
    for (auto& t : workers_) t.join();
#else
    for (pthread_t t : workers_) pthread_join(t, nullptr);
#endif
}

void ThreadPool::worker_loop() {
    tl_in_pool = true;
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
            if (stop_ && tasks_.empty()) return;
            task = std::move(tasks_.front());
            tasks_.pop();
        }
        task();
    }
}

void ThreadPool::parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)>& fn) {
    if (n <= 0) return;
    min_chunk = std::max<int64_t>(1, min_chunk);
    int64_t chunks = std::min<int64_t>(static_cast<int64_t>(concurrency()), (n + min_chunk - 1) / min_chunk);
    if (chunks <= 1 || tl_in_pool) {
        fn(0, n);
        return;
    }

    struct Shared {
        std::atomic<int64_t> remaining;
        std::mutex m;
        std::condition_variable done;
        std::exception_ptr error;
    };
    auto shared = std::make_shared<Shared>();
    shared->remaining = chunks;

    auto run_chunk = [shared, &fn, n, chunks](int64_t c) {
        int64_t begin = n * c / chunks;
        int64_t end = n * (c + 1) / chunks;
        try {
            fn(begin, end);
        } catch (...) {
            std::lock_guard<std::mutex> lock(shared->m);
            if (!shared->error) shared->error = std::current_exception();
        }
        if (--shared->remaining == 0) {
            std::lock_guard<std::mutex> lock(shared->m);
            shared->done.notify_all();
        }
    };

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int64_t c = 1; c < chunks; ++c) tasks_.emplace([run_chunk, c] { run_chunk(c); });
    }
    cv_.notify_all();

    // The caller does chunk 0 itself, flagged as a pool thread so nested calls stay inline.
    tl_in_pool = true;
    run_chunk(0);
    tl_in_pool = false;

    std::unique_lock<std::mutex> lock(shared->m);
    shared->done.wait(lock, [&] { return shared->remaining.load() == 0; });
    if (shared->error) std::rethrow_exception(shared->error);
}

ThreadPool& ThreadPool::global() {
    auto& slot = global_slot();
    static std::once_flag once;
    std::call_once(once, [&] {
        if (!slot) slot = new ThreadPool(default_threads() - 1);
    });
    return *slot;
}

void ThreadPool::set_global_threads(size_t total_threads) {
    global();  // make sure call_once has run
    ThreadPool* old = global_slot();
    global_slot() = new ThreadPool(total_threads > 0 ? total_threads - 1 : 0);
    delete old;   // an explicit call, not static destruction, so joining here is fine
}

}  // namespace nn
