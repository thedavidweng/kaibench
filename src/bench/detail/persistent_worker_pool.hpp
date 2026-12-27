#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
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
        using TaskType = std::remove_cv_t<std::remove_reference_t<Task>>;
        static_assert(std::is_object_v<TaskType>);
        static_assert(std::is_invocable_v<const TaskType&, std::uint32_t>);
        const TaskType* task_ptr = std::addressof(task);
        const DispatchTaskView view{task_ptr, &invoke_task<TaskType>};
        current_task_.store(&view, std::memory_order_relaxed);
        pending_.store(thread_count_, std::memory_order_relaxed);
        worker_exception_.store(false, std::memory_order_relaxed);
        const std::uint64_t generation = dispatch_generation_.fetch_add(1U, std::memory_order_relaxed) + 1U;
        done_state_.store(encode_done_state(generation, kDoneIdle), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            epoch_.fetch_add(1ULL, std::memory_order_release);
        }
        cv_work_.notify_all();

        for (std::uint32_t spin = 0U; spin < 512U; ++spin) {
            if (pending_.load(std::memory_order_acquire) == 0U) {
                current_task_.store(nullptr, std::memory_order_relaxed);
                return !worker_exception_.load(std::memory_order_acquire);
            }
            cpu_relax();
        }
        const std::uint64_t idle_state = encode_done_state(generation, kDoneIdle);
        const std::uint64_t waiting_state = encode_done_state(generation, kDoneWaiting);
        const std::uint64_t completed_state = encode_done_state(generation, kDoneCompleted);
        std::uint64_t observed = done_state_.load(std::memory_order_acquire);
        if (observed != completed_state) {
            if (observed == idle_state &&
                done_state_.compare_exchange_strong(
                    observed, waiting_state, std::memory_order_acq_rel, std::memory_order_acquire)) {
                observed = waiting_state;
            }
            if (observed == waiting_state) {
                std::unique_lock<std::mutex> lock(done_mutex_);
                cv_done_.wait(lock, [&] {
                    return done_state_.load(std::memory_order_acquire) == completed_state;
                });
            }
        }
        current_task_.store(nullptr, std::memory_order_relaxed);
        return !worker_exception_.load(std::memory_order_acquire);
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
    struct DispatchTaskView {
        const void* ctx;
        void (*fn)(const void*, std::uint32_t);
    };

    template <class Task>
    static void invoke_task(const void* ctx, std::uint32_t index) {
        (*static_cast<const Task*>(ctx))(index);
    }

    static constexpr std::uint64_t kDoneIdle = 0ULL;
    static constexpr std::uint64_t kDoneWaiting = 1ULL;
    static constexpr std::uint64_t kDoneCompleted = 2ULL;

    static constexpr std::uint64_t encode_done_state(std::uint64_t generation,
                                                     std::uint64_t state) noexcept {
        return (generation << 2U) | state;
    }

    void complete_dispatch(std::uint64_t generation) noexcept {
        const std::uint64_t idle_state = encode_done_state(generation, kDoneIdle);
        const std::uint64_t waiting_state = encode_done_state(generation, kDoneWaiting);
        const std::uint64_t completed_state = encode_done_state(generation, kDoneCompleted);
        std::uint64_t observed = done_state_.load(std::memory_order_acquire);
        while (true) {
            if (observed == idle_state) {
                if (done_state_.compare_exchange_weak(
                        observed, completed_state, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return;
                }
                continue;
            }
            if (observed != waiting_state) {
                return;
            }
            bool should_notify = false;
            {
                std::lock_guard<std::mutex> lock(done_mutex_);
                observed = done_state_.load(std::memory_order_acquire);
                if (observed == waiting_state) {
                    done_state_.store(completed_state, std::memory_order_release);
                    should_notify = true;
                }
            }
            if (should_notify) {
                cv_done_.notify_one();
            }
            return;
        }
    }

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
                    if ((spin & 31U) == 31U) {
                        std::this_thread::yield();
                    } else {
                        cpu_relax();
                    }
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
            const std::uint64_t generation = dispatch_generation_.load(std::memory_order_acquire);
            const DispatchTaskView* task = current_task_.load(std::memory_order_acquire);
            bool threw = false;
            if (task != nullptr && task->fn != nullptr) {
                try {
                    task->fn(task->ctx, index);
                } catch (...) {
                    threw = true;
                }
            }
            if (threw) {
                worker_exception_.store(true, std::memory_order_release);
            }
            const std::uint32_t remaining = pending_.fetch_sub(1U, std::memory_order_acq_rel);
            if (remaining == 1U) {
                complete_dispatch(generation);
            }
        }
    }

    std::uint32_t thread_count_{1U};
    std::atomic<std::uint64_t> epoch_{0ULL};
    std::atomic<std::uint32_t> pending_{0U};
    std::atomic<bool> stop_{false};
    std::atomic<bool> worker_exception_{false};
    std::atomic<std::uint64_t> dispatch_generation_{0ULL};
    std::atomic<std::uint64_t> done_state_{0ULL};
    std::atomic<const DispatchTaskView*> current_task_{nullptr};
    std::mutex work_mutex_{};
    std::mutex done_mutex_{};
    std::condition_variable cv_work_{};
    std::condition_variable cv_done_{};
    bool started_{false};
    std::vector<std::thread> threads_{};
};

}  // namespace kaibench::bench::detail
