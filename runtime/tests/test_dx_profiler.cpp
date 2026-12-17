// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Standalone C++20 unit test for runtime/include/dx_profiler.hpp.

#include "dx_profiler.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static bool approx(double a, double b, double eps = 1e-4) { return std::abs(a - b) <= eps; }

int main(int argc, char** argv) {
    // 1. Zero-overhead nullptr guard must be a pure no-op.
    {
        dx::Profiler* disabled = nullptr;
        dx::HostScope guard(disabled, dx::HostOpKind::RmsNorm, "rms_norm", 0, 0);
    }

    // 2. Synthetic fixture matching exact roofline math.
    dx::Profiler prof("Qwen3-VL-2B-cpp-fixture");
    prof.set_poll_temperature(false);
    prof.set_resident_bytes(2ULL * 1024ULL * 1024ULL * 1024ULL);  // 2048 MiB

    prof.register_graph(dx::GraphMeta{"l00_gate_up", 29000000, 500000, 250000, 250000, 520, false, 1});
    prof.register_graph(dx::GraphMeta{"l00_qkv", 1000000, 0, 0, 0, 16, false, 1});

    prof.record_npu_call("l00_gate_up", 0.0, 1100.0, 1000.0, false, 1, 0);
    prof.record_npu_call("l00_qkv", 1200.0, 400.0, 200.0, false, 1, 0);
    prof.record_host_op(dx::HostOpKind::RmsNorm, "rms_norm", 1600.0, 120.0, 0, 0);
    prof.record_host_op(dx::HostOpKind::Attention, "spin_kv_pool", 1720.0, 280.0, 0, 0);
    prof.record_host_op(dx::HostOpKind::OutlierMatvec, "outlier_k8", 2000.0, 50.0, 0, 0);
    prof.record_host_op(dx::HostOpKind::Fwht, "fwht_hadamard", 2050.0, 30.0, 0, 0);
    prof.record_host_op(dx::HostOpKind::BankSwap, "bank_swap", 2080.0, 20.0, std::nullopt, 0);

    const double tpots[] = {10.0, 20.0, 30.0, 40.0, 50.0};
    for (std::uint32_t i = 0; i < 5; ++i) {
        prof.record_token_step(i, "decode", tpots[i], std::nullopt, 52.0 + static_cast<double>(i));
    }

    const auto summary = prof.analyze();
    require(approx(summary.total_wall_ms, 2.0), "total_wall_ms == 2.0");
    require(approx(summary.npu_fw_ms, 1.2), "npu_fw_ms == 1.2");
    require(approx(summary.ioctl_gap_ms, 0.3), "ioctl_gap_ms == 0.3");
    require(approx(summary.host_cpu_ms, 0.5), "host_cpu_ms == 0.5");
    require(approx(summary.npu_fw_pct, 60.0), "npu_fw_pct == 60.0");
    require(approx(summary.ioctl_gap_pct, 15.0), "ioctl_gap_pct == 15.0");
    require(approx(summary.host_cpu_pct, 25.0), "host_cpu_pct == 25.0");
    require(summary.overall_bottleneck == dx::BottleneckTag::Lpddr5Bound, "overall LPDDR5-bound");
    require(!summary.lpddr5_peak_gbs.has_value(), "no unsourced peak by default");
    require(!summary.aggregate_peak_bw_pct.has_value(), "no peak pct without reference peak");
    require(summary.top_graphs.size() == 2, "2 top graphs");
    require(summary.top_graphs[0].name == "l00_gate_up", "hotspot #1 is l00_gate_up");
    require(summary.top_graphs[0].achieved_bw_gbs.has_value() && approx(*summary.top_graphs[0].achieved_bw_gbs, 30.0),
            "achieved BW == 30.0");
    require(!summary.top_graphs[0].peak_bw_pct.has_value(), "graph #1 peak pct omitted by default");
    require(summary.top_graphs[0].bottleneck == dx::BottleneckTag::Balanced, "graph #1 Balanced without peak ref");
    require(summary.top_graphs[1].bottleneck == dx::BottleneckTag::LaunchIrqBound, "graph #2 Launch/IRQ-bound");
    require(summary.top_host_gaps.size() >= 2, "top_host_gaps populated");
    require(summary.top_host_gaps[0].label == "spin_kv_pool", "host gap #1 is spin_kv_pool");
    require(summary.top_host_gaps[1].label == "ioctl:l00_qkv", "host gap #2 is ioctl:l00_qkv");
    require(summary.top_host_gaps[1].source == "driver_irq", "host gap #2 source is driver_irq");
    require(summary.tpot.count == 5, "5 TPOT samples");
    require(approx(summary.tpot.p50_ms, 30.0), "p50 == 30.0");
    require(approx(summary.tpot.p95_ms, 48.0), "p95 == 48.0");
    require(approx(summary.tpot.p99_ms, 49.6), "p99 == 49.6");
    require(summary.mean_temp_c.has_value() && approx(*summary.mean_temp_c, 54.0), "mean temp == 54.0");
    require(summary.peak_temp_c.has_value() && approx(*summary.peak_temp_c, 56.0), "peak temp == 56.0");

    const std::string json = prof.export_perfetto_json();
    require(json.find("\"traceEvents\"") != std::string::npos, "traceEvents present");
    require(json.find("51.2") == std::string::npos, "no unsourced 51.2 constant in JSON");
    require(json.find("\"ph\":\"M\"") != std::string::npos, "M records present");
    require(json.find("\"ph\":\"X\"") != std::string::npos, "X records present");
    require(json.find("\"ph\":\"C\"") != std::string::npos, "C records present");

    const std::string table_default = summary.format_table();
    require(table_default.find("% peak") == std::string::npos, "no % peak without reference peak");

    // 3. User-supplied reference peak bandwidth enables % peak and per-graph Lpddr5Bound.
    prof.set_peak_bw_gbs(50.0);
    const auto with_peak = prof.analyze();
    require(with_peak.lpddr5_peak_gbs.has_value() && approx(*with_peak.lpddr5_peak_gbs, 50.0), "peak_gbs == 50.0");
    require(with_peak.top_graphs[0].peak_bw_pct.has_value() && approx(*with_peak.top_graphs[0].peak_bw_pct, 60.0),
            "graph #1 peak_bw_pct == 60.0");
    require(with_peak.top_graphs[0].bottleneck == dx::BottleneckTag::Lpddr5Bound, "graph #1 LPDDR5-bound with peak");
    const std::string table_with_peak = with_peak.format_table();
    require(table_with_peak.find("/ 50.0 ") != std::string::npos, "peak value formatted when supplied");
    require(table_with_peak.find("% peak)") != std::string::npos, "% peak formatted when supplied");
    prof.set_peak_bw_gbs(std::nullopt);

    // 4. Concurrent batches must preserve summed fw_work_us and measured wall_us without
    // fabricating elapsed firmware time or driver gap (both work > wall and work < wall cases).
    struct BatchCase {
        double wall_us;
        double fw_work_us;
        std::uint32_t batch_count;
        std::uint64_t weight_bytes;
        double expected_wall_bw;
    };
    const BatchCase cases[] = {
        {2060.0, 2200.0, 18, 41200000, 20.0},  // summed work exceeds elapsed wall
        {3000.0, 2200.0, 2, 30000000, 10.0},   // two overlapping 1.10 ms members inside 3.00 ms wall
    };
    for (const auto& c : cases) {
        dx::Profiler batch_prof("concurrent-batch-check");
        batch_prof.set_poll_temperature(false);
        batch_prof.record_npu_call_with_bytes("head_batch", 100.0, c.wall_us, c.fw_work_us, c.weight_bytes, 0, 0, true,
                                              c.batch_count, 0);
        const auto bsum = batch_prof.analyze();
        require(approx(bsum.total_wall_ms, c.wall_us / 1000.0, 1e-4), "batch total_wall_ms matches wall_us");
        require(approx(bsum.npu_fw_ms, 0.0, 1e-6), "batch must not fabricate elapsed npu_fw_ms");
        require(approx(bsum.ioctl_gap_ms, 0.0, 1e-6), "batch must not fabricate ioctl_gap_ms");
        require(approx(bsum.batch_wall_ms, c.wall_us / 1000.0, 1e-4), "batch_wall_ms matches wall_us");
        require(approx(bsum.batch_fw_work_ms, c.fw_work_us / 1000.0, 1e-4), "batch_fw_work_ms preserves summed work");
        require(approx(bsum.aggregate_bw_gbs, 0.0, 1e-6), "single-op aggregate_bw_gbs excludes concurrent batch");
        require(bsum.batch_wall_bw_gbs.has_value() && approx(*bsum.batch_wall_bw_gbs, c.expected_wall_bw, 1e-3),
                "batch_wall_bw_gbs matches dram/wall");
        require(bsum.top_host_gaps.empty(), "concurrent batch must not invent driver_irq host gap");
        require(bsum.top_graphs.size() == 1, "1 batch hotspot");
        const auto& row = bsum.top_graphs[0];
        require(!row.total_fw_us.has_value(), "batch row total_fw_us is nullopt");
        require(!row.total_ioctl_us.has_value(), "batch row total_ioctl_us is nullopt");
        require(!row.achieved_bw_gbs.has_value(), "batch row achieved_bw_gbs is nullopt");
        require(approx(row.total_fw_work_us, c.fw_work_us, 1e-3), "batch preserves summed fw_work_us");
        require(approx(row.wall_bw_gbs, c.expected_wall_bw, 1e-3), "batch wall_bw_gbs matches dram/wall");
        require(row.bottleneck == dx::BottleneckTag::ConcurrentBatch, "batch tagged Concurrent-batch");
        const std::string bjson = batch_prof.export_perfetto_json();
        require(bjson.find("\"fw_work_us\":2200") != std::string::npos, "Perfetto JSON exports fw_work_us");
        require(bjson.find("\"timing_mode\":\"concurrent_batch_summed_work\"") != std::string::npos,
                "Perfetto JSON labels concurrent_batch_summed_work");
        require(bjson.find("\"cat\":\"npu_fw\"") == std::string::npos, "no fabricated npu_fw span for batch");
        require(bjson.find("\"cat\":\"ioctl_gap\"") == std::string::npos, "no fabricated ioctl_gap span for batch");
        const std::string btable = bsum.format_table();
        require(btable.find("Batch Wall=") != std::string::npos, "table prints Batch Wall bucket");
        require(btable.find("Concurrent-batch") != std::string::npos, "table prints Concurrent-batch tag");
    }

    // 5. Mixed single-op + concurrent batch keeps single-op exact and batch unmeasured.
    {
        dx::Profiler mixed("mixed-single-and-batch");
        mixed.set_poll_temperature(false);
        mixed.record_npu_call_with_bytes("l00_qkv", 0.0, 1100.0, 1000.0, 30000000, 0, 0, false, 1, 0);
        mixed.record_npu_call_with_bytes("head_batch", 1200.0, 3000.0, 2200.0, 30000000, 0, 0, true, 2, 0);
        const auto msum = mixed.analyze();
        require(approx(msum.total_wall_ms, 4.1, 1e-4), "mixed total_wall_ms == 4.1");
        require(approx(msum.npu_fw_ms, 1.0, 1e-4), "mixed npu_fw_ms == 1.0 (single-op only)");
        require(approx(msum.ioctl_gap_ms, 0.1, 1e-4), "mixed ioctl_gap_ms == 0.1 (single-op only)");
        require(approx(msum.batch_wall_ms, 3.0, 1e-4), "mixed batch_wall_ms == 3.0");
        require(approx(msum.aggregate_bw_gbs, 30.0, 1e-3), "mixed single-op aggregate BW == 30.0");
        require(msum.batch_wall_bw_gbs.has_value() && approx(*msum.batch_wall_bw_gbs, 10.0, 1e-3),
                "mixed batch_wall_bw_gbs == 10.0");
        require(msum.top_host_gaps.size() == 1 && msum.top_host_gaps[0].label == "ioctl:l00_qkv",
                "only single-op ioctl appears in top_host_gaps");
    }

    if (argc >= 2) {
        prof.write_perfetto_json(argv[1]);
    }

    std::cout << table_default;
    std::cout << "CPP20_PROFILER_TESTS_PASS\n";
    return 0;
}
