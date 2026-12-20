        w.run_control_slice = [](PreparedWorkload& base,
                                  const std::function<std::uint64_t()>& now_ns) -> ControlSliceResult {
            auto& p = static_cast<ChasePrepared&>(base);
            constexpr std::uint32_t kCalibrationFractionShift = 3U;
            std::uintptr_t v = 1U;

            volatile std::uint32_t zero_iters_source = 0U;
            const std::uint32_t zero_iters = zero_iters_source;
            auto run_zero_structure = [&] {
                for (std::uint32_t b = 0; b < p.sub_batches; ++b) {
                    for (std::uint32_t left = p.outer_iters; left > 0U;) {
                        const auto full_chunk = std::min(left, kChasePollIntervalIters);
                        v = kernel_chase_control(v, zero_iters);
                        left -= full_chunk;
                    }
                }
            };
            const std::uint64_t z0 = now_ns();
            run_zero_structure();
            const std::uint64_t z1 = now_ns();

            std::uint64_t measured_outer_total = 0ULL;
            auto run_fraction = [&] {
                for (std::uint32_t b = 0; b < p.sub_batches; ++b) {
                    for (std::uint32_t left = p.outer_iters; left > 0U;) {
                        const auto full_chunk = std::min(left, kChasePollIntervalIters);
                        const auto measured_chunk =
                            std::max(1U, full_chunk >> kCalibrationFractionShift);
                        v = kernel_chase_control(v, measured_chunk);
                        measured_outer_total += measured_chunk;
                        left -= full_chunk;
                    }
                }
            };
            const std::uint64_t f0 = now_ns();
            run_fraction();
            const std::uint64_t f1 = now_ns();
            p.control_sink = v;

            const std::uint64_t fixed_ns = (z1 > z0) ? (z1 - z0) : 0ULL;
            const std::uint64_t fractional_ns = (f1 > f0) ? (f1 - f0) : 0ULL;
            const std::uint64_t measured_work =
                measured_outer_total * 16ULL;
            const std::uint64_t linear_ns =
                (fractional_ns > fixed_ns) ? (fractional_ns - fixed_ns) : 0ULL;
            std::uint64_t scaled_linear_ns = 0ULL;
            if (measured_work != 0ULL) {
                scaled_linear_ns = static_cast<std::uint64_t>(
                    (static_cast<long double>(linear_ns) *
                     static_cast<long double>(p.total_steps) +
                     static_cast<long double>(measured_work) / 2.0L) /
                    static_cast<long double>(measured_work));
            }
            return ControlSliceResult{
                p.total_steps,
                measured_work,
                fixed_ns + scaled_linear_ns,
            };
        };