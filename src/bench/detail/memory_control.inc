        w.run_control_slice = [](PreparedWorkload& base) -> ControlSliceResult {
            auto& p = static_cast<ChasePrepared&>(base);
            constexpr std::uint32_t kCalibrationFractionShift = 3U;
            const std::uint32_t measured_outer_iters =
                std::max(1U, p.outer_iters >> kCalibrationFractionShift);
            std::uintptr_t v = 1U;
            for (std::uint32_t b = 0; b < p.sub_batches; ++b) {
                for (std::uint32_t left = measured_outer_iters; left > 0U;) {
                    const auto chunk = std::min(left, kChasePollIntervalIters);
                    v = kernel_chase_control(v, chunk);
                    left -= chunk;
                }
            }
            p.control_sink = v;
            return ControlSliceResult{
                p.total_steps,
                static_cast<std::uint64_t>(p.sub_batches) * measured_outer_iters * 16ULL,
            };
        };