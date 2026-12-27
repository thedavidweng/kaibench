AddressSpaceMeasurement measure_address_space(const MemoryQueryFn& query, AddressSpaceWalkConfig config) {
    AddressSpaceMeasurement out{};
    const std::uint64_t alignment = config.alignment_bytes == 0ULL ? 1ULL : config.alignment_bytes;
    const std::uint64_t margin = config.margin_bytes;
    out.process.alignment_bytes = alignment;
    out.process.margin_bytes = margin;

    RegionWalk regions[4]{};
    prepare_region(regions[0], config.stack);
    prepare_region(regions[1], config.alias);
    prepare_region(regions[2], config.heap);
    prepare_region(regions[3], config.aslr);
    bool any_region_active = false;
    for (const RegionWalk& region : regions) {
        any_region_active = any_region_active || region.end_ok;
    }

    const auto finish_regions = [&](bool walk_failed, std::uint32_t fail_rc, std::uint64_t cursor,
                                    bool query_missing) {
        for (RegionWalk& region : regions) {
            close_run(region.agg, alignment, margin);
        }
        HostVirtualRegion* published[4] = {&out.stack, &out.alias, &out.heap, &out.aslr};
        for (std::size_t i = 0U; i < 4U; ++i) {
            *published[i] = publish_region(regions[i], walk_failed, fail_rc, cursor, query_missing,
                                           alignment, margin);
        }
    };

    if (!query) {
        out.process.status = ProbeStatus::Unavailable;
        out.process.probe_complete = false;
        finish_regions(true, 0U, 0ULL, true);
        return out;
    }

    const std::uint32_t max_spans = config.max_spans == 0U ? kHostAddressMaxSpans : config.max_spans;
    SpanAgg process{};
    std::uint64_t cursor = 0ULL;
    bool failed = false;
    std::uint32_t fail_rc = 0U;
    bool saw_span = false;

    while (out.process.spans_visited < max_spans && !process.overflow) {
        if (config.space_limit != 0ULL && cursor >= config.space_limit) {
            break;
        }
        const MemoryQuerySpan span = query(cursor);
        if (!span.ok || span.size == 0ULL) {
            failed = true;
            if (!span.ok) {
                fail_rc = span.raw_result;
            }
            break;
        }
        if (span.address > cursor) {
            failed = true;
            break;
        }
        std::uint64_t region_end = 0ULL;
        if (!add_u64(span.address, span.size, region_end) || region_end <= cursor) {
            failed = true;
            break;
        }
        std::uint64_t piece_end = region_end;
        if (config.space_limit != 0ULL && piece_end > config.space_limit) {
            piece_end = config.space_limit;
        }
        if (piece_end <= cursor) {
            break;
        }
        const std::uint64_t piece = piece_end - cursor;
        const bool unmapped = span.type == 0U;
        const bool accounted = unmapped ? add_unmapped(process, cursor, piece_end, alignment, margin)
                                        : add_mapped(process, piece, alignment, margin);
        if (!accounted || process.overflow) {
            failed = true;
            break;
        }
        if (any_region_active) {
            for (RegionWalk& region : regions) {
                clip_piece(region, unmapped, cursor, piece_end, alignment, margin);
                if (region.agg.overflow) {
                    failed = true;
                }
            }
        }
        saw_span = true;
        ++out.process.spans_visited;
        cursor = piece_end;
        if (failed) {
            break;
        }
    }

    if (config.space_limit == 0ULL || cursor < config.space_limit) {
        failed = true;
    }
    close_run(process, alignment, margin);
    publish_process(out.process, process, failed, fail_rc, saw_span, cursor, config.space_limit);
    finish_regions(out.process.status != ProbeStatus::Ok, fail_rc, cursor, false);
    return out;
}

HostAddressSpace walk_address_space(const MemoryQueryFn& query, AddressSpaceWalkConfig config) {
    return measure_address_space(query, config).process;
}

