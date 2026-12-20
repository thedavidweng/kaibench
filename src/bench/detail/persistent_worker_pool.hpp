#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace kaibench::bench::detail {

class PersistentWorkerPool {
public:
    explicit PersistentWorkerPool(std::uint32_t thread_count) : thread_count_(thread_count) {}

    ~PersistentWorkerPool() {
        stop();
    }

    PersistentWorkerPool(const PersistentWorkerPool&) = delete;
    PersistentWorkerPool& operator=(const PersistentWorkerPool&) = delete;

    bool start(std::string& error_out) {
        if (started_) {
            return true;
        }
        threads_.reserve(thread_count_);
        try {
            for (std::uint32_t index = 0; index < thread_count_; ++index) {
                threads_.emplace_back([this, index] { worker_loop(index); });
            }
        } catch (const std::system_error& ex) {
            error_out = std::string("Failed to spawn persistent worker threads: ") + ex.what();
            stop();
            return false;
        }
        started_ = true;
        return true;
    }

    template <class Task>
    bool dispatch(Task&& task) {
        if (!started_ || threads_.size() != thread_count_) {
            return false;
        }
        std::function<void(std::uint32_t)> fn = std::forward<Task>(task);
        current_task_.store(&fn, std::memory_order_relaxed);
        pending_.store(thread_count_, std::memory_order_relaxed);
        worker_exception_.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            epoch_.fetch_add(1ULL, std::memory_order_release);
        }
        cv_work_.notify_all();

        for (std::uint32_t spin = 0U; spin < 512U; ++spin) {
            if (pending_.load(std::memory_order_acquire) == 0U) {
                current_task_.store(nullptr, std::memory_order_relaxed);
                return !worker_exception_.load(std::memory_order_relaxed);
            }
            cpu_relax();
        }
        std::unique_lock<std::mutex> lock(done_mutex_);
        cv_done_.wait(lock, [&] {
            return pending_.load(std::memory_order_acquire) == 0U;
        });
        current_task_.store(nullptr, std::memory_order_relaxed);
        return !worker_exception_.load(std::memory_order_relaxed);
    }

    void stop() noexcept {
        if (!started_ && threads_.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1ULL, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) {
                t.join();
            }
        }
        threads_.clear();
        started_ = false;
    }

private:
    static void cpu_relax() noexcept {
#if defined(__x86_64__)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#else
        asm volatile("" ::: "memory");
#endif
    }

    void worker_loop(std::uint32_t index) {
        std::uint64_t seen_epoch = 0ULL;
        while (!stop_.load(std::memory_order_acquire)) {
            std::uint64_t epoch = epoch_.load(std::memory_order_acquire);
            if (epoch == seen_epoch) {
                for (std::uint32_t spin = 0U; spin < 1024U; ++spin) {
                    epoch = epoch_.load(std::memory_order_acquire);
                    if (epoch != seen_epoch || stop_.load(std::memory_order_acquire)) {
                        break;
                    }
                    cpu_relax();
                }
                if (epoch == seen_epoch && !stop_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lock(work_mutex_);
                    cv_work_.wait(lock, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               epoch_.load(std::memory_order_acquire) != seen_epoch;
                    });
                    epoch = epoch_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            if (epoch == seen_epoch) {
                continue;
            }
            seen_epoch = epoch;
            const std::function<void(std::uint32_t)>* task =
                current_task_.load(std::memory_order_acquire);
            bool threw = false;
            if (task != nullptr && *task) {
                try {
                    (*task)(index);
                } catch (...) {
                    threw = true;
                }
            }
            if (threw) {
                worker_exception_.store(true, std::memory_order_relaxed);
            }
            std::uint32_t remaining;
            {
                std::lock_guard<std::mutex> lock(done_mutex_);
                remaining = pending_.fetch_sub(1U, std::memory_order_release);
            }
            if (remaining == 1U) {
                cv_done_.notify_one();
            }
        }
    }

    std::uint32_t thread_count_{1U};
    std::atomic<std::uint64_t> epoch_{0ULL};
    std::atomic<std::uint32_t> pending_{0U};
    std::atomic<bool> stop_{false};
    std::atomic<bool> worker_exception_{false};
    std::atomic<const std::function<void(std::uint32_t)>*> current_task_{nullptr};
    std::mutex work_mutex_{};
    std::mutex done_mutex_{};
    std::condition_variable cv_work_{};
    std::condition_variable cv_done_{};
    bool started_{false};
    std::vector<std::thread> threads_{};
};

}  // namespace kaibench::bench::detail
