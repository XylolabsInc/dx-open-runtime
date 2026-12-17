// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Header-only C++20 profiler for DEEPX DX-M1 runners (VLM, Whisper, vision, LLM).
// Produces the exact same Perfetto / Chrome Trace JSON schema and LPDDR5 roofline summary
// as the Rust `dx-profiler` crate, with zero runtime overhead when disabled (`nullptr`).

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dx {

inline constexpr std::uint32_t kProfilerVersion = 1;

inline constexpr std::uint32_t kPidNpu = 1;
inline constexpr std::uint32_t kPidDriver = 2;
inline constexpr std::uint32_t kPidHost = 3;
inline constexpr std::uint32_t kPidCounters = 4;

inline constexpr std::uint32_t kTidNpuFw = 1;
inline constexpr std::uint32_t kTidDriverIoctl = 1;
inline constexpr std::uint32_t kTidDriverGap = 2;
inline constexpr std::uint32_t kTidHostCpu = 1;
inline constexpr std::uint32_t kTidCtrTemp = 1;
inline constexpr std::uint32_t kTidCtrMem = 2;
inline constexpr std::uint32_t kTidCtrTpot = 3;
inline constexpr std::uint32_t kTidCtrTps = 4;

enum class HostOpKind {
    RmsNorm,
    Rope,
    Attention,
    OutlierMatvec,
    Fwht,
    ShortConv,
    BankSwap,
    Sampling,
    SwiGlu,
    Embed,
    Other,
};

inline constexpr const char* host_op_kind_str(HostOpKind kind) noexcept {
    switch (kind) {
        case HostOpKind::RmsNorm: return "rms_norm";
        case HostOpKind::Rope: return "rope";
        case HostOpKind::Attention: return "attention";
        case HostOpKind::OutlierMatvec: return "outlier_matvec";
        case HostOpKind::Fwht: return "fwht";
        case HostOpKind::ShortConv: return "short_conv";
        case HostOpKind::BankSwap: return "bank_swap";
        case HostOpKind::Sampling: return "sampling";
        case HostOpKind::SwiGlu: return "swiglu";
        case HostOpKind::Embed: return "embed";
        case HostOpKind::Other: return "other";
    }
    return "other";
}

enum class BottleneckTag {
    Lpddr5Bound,
    LaunchIrqBound,
    HostCpuBound,
    ConcurrentBatch,
    Balanced,
};

inline constexpr const char* bottleneck_tag_str(BottleneckTag tag) noexcept {
    switch (tag) {
        case BottleneckTag::Lpddr5Bound: return "LPDDR5-bound";
        case BottleneckTag::LaunchIrqBound: return "Launch/IRQ-bound";
        case BottleneckTag::HostCpuBound: return "Host-CPU-bound";
        case BottleneckTag::ConcurrentBatch: return "Concurrent-batch";
        case BottleneckTag::Balanced: return "Balanced";
    }
    return "Balanced";
}

struct GraphMeta {
    std::string name;
    std::uint64_t weight_bytes = 0;
    std::uint64_t rmap_bytes = 0;
    std::uint64_t input_bytes = 0;
    std::uint64_t output_bytes = 0;
    std::uint32_t commands = 0;
    bool is_batch = false;
    std::uint32_t batch_graphs = 1;

    [[nodiscard]] std::uint64_t io_bytes() const noexcept { return input_bytes + output_bytes; }
    [[nodiscard]] std::uint64_t dram_bytes() const noexcept {
        return weight_bytes + rmap_bytes + input_bytes + output_bytes;
    }
};

struct NpuSpan {
    std::string graph;
    double start_us = 0.0;
    double wall_us = 0.0;
    std::optional<double> fw_us;
    double fw_work_us = 0.0;
    std::optional<double> ioctl_us;
    std::uint64_t weight_bytes = 0;
    std::uint64_t rmap_bytes = 0;
    std::uint64_t io_bytes = 0;
    bool is_batch = false;
    std::uint32_t batch_count = 1;
    std::optional<std::uint32_t> token_pos;

    [[nodiscard]] std::uint64_t dram_bytes() const noexcept { return weight_bytes + rmap_bytes + io_bytes; }
    [[nodiscard]] bool is_concurrent_batch() const noexcept { return is_batch && batch_count > 1; }
};

struct HostSpan {
    HostOpKind kind = HostOpKind::Other;
    std::string label;
    double start_us = 0.0;
    double dur_us = 0.0;
    std::optional<std::uint32_t> layer;
    std::optional<std::uint32_t> token_pos;
};

struct CounterSample {
    double ts_us = 0.0;
    std::string name;
    std::uint32_t tid = 0;
    std::string key;
    double value = 0.0;
};

struct GraphHotspot {
    std::string name;
    std::uint64_t calls = 0;
    double total_wall_us = 0.0;
    std::optional<double> total_fw_us;
    double total_fw_work_us = 0.0;
    std::optional<double> total_ioctl_us;
    std::optional<double> mean_fw_us;
    std::optional<double> mean_ioctl_us;
    std::uint64_t weight_bytes = 0;
    std::uint64_t io_bytes = 0;
    std::uint64_t dram_bytes = 0;
    std::optional<double> achieved_bw_gbs;
    double wall_bw_gbs = 0.0;
    std::optional<double> peak_bw_pct;
    double share_of_total_pct = 0.0;
    BottleneckTag bottleneck = BottleneckTag::Balanced;
};

struct HostHotspot {
    std::string label;
    HostOpKind op_kind = HostOpKind::Other;
    std::uint64_t calls = 0;
    double total_us = 0.0;
    double mean_us = 0.0;
    double max_us = 0.0;
    double share_of_total_pct = 0.0;
};

struct HostGapHotspot {
    std::string source;
    std::string label;
    std::uint64_t calls = 0;
    double total_us = 0.0;
    double mean_us = 0.0;
    double max_us = 0.0;
    double share_of_total_pct = 0.0;
};

struct TpotPercentiles {
    std::size_t count = 0;
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double mean_tok_per_sec = 0.0;
};

struct ProfileSummary {
    std::string model;
    double total_wall_ms = 0.0;
    double npu_fw_ms = 0.0;
    double ioctl_gap_ms = 0.0;
    double batch_wall_ms = 0.0;
    double batch_fw_work_ms = 0.0;
    double host_cpu_ms = 0.0;
    double npu_fw_pct = 0.0;
    double ioctl_gap_pct = 0.0;
    double batch_wall_pct = 0.0;
    double host_cpu_pct = 0.0;
    std::uint64_t aggregate_dram_bytes = 0;
    std::uint64_t aggregate_weight_bytes = 0;
    double aggregate_bw_gbs = 0.0;
    std::optional<double> batch_wall_bw_gbs;
    std::optional<double> aggregate_peak_bw_pct;
    std::optional<double> lpddr5_peak_gbs;
    double resident_lpddr5_mib = 0.0;
    std::optional<double> peak_temp_c;
    std::optional<double> mean_temp_c;
    TpotPercentiles tpot;
    BottleneckTag overall_bottleneck = BottleneckTag::Balanced;
    std::vector<GraphHotspot> top_graphs;
    std::vector<HostHotspot> top_host_ops;
    std::vector<HostGapHotspot> top_host_gaps;

    [[nodiscard]] std::string format_table() const {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "=== DX-M1 Open Profiler Summary: " << model << " ===\n";
        if (batch_wall_ms > 0.0) {
            oss << std::setprecision(2)
                << "Breakdown  : total=" << total_wall_ms << " ms | NPU FW=" << npu_fw_ms << " ms ("
                << std::setprecision(1) << npu_fw_pct << "%) | Driver/IRQ Gap=" << std::setprecision(2) << ioctl_gap_ms
                << " ms (" << std::setprecision(1) << ioctl_gap_pct << "%) | Batch Wall=" << std::setprecision(2)
                << batch_wall_ms << " ms (" << std::setprecision(1) << batch_wall_pct
                << "%, work=" << std::setprecision(2) << batch_fw_work_ms << " ms, gap=n/a) | Host CPU="
                << host_cpu_ms << " ms (" << std::setprecision(1) << host_cpu_pct << "%)\n";
        } else {
            oss << std::setprecision(2)
                << "Breakdown  : total=" << total_wall_ms << " ms | NPU FW=" << npu_fw_ms << " ms ("
                << std::setprecision(1) << npu_fw_pct << "%) | Driver/IRQ Gap=" << std::setprecision(2) << ioctl_gap_ms
                << " ms (" << std::setprecision(1) << ioctl_gap_pct << "%) | Host CPU=" << std::setprecision(2)
                << host_cpu_ms << " ms (" << std::setprecision(1) << host_cpu_pct << "%)\n";
        }
        if (lpddr5_peak_gbs.has_value() && aggregate_peak_bw_pct.has_value()) {
            oss << "Roofline   : achieved=" << std::setprecision(2) << aggregate_bw_gbs << " / " << std::setprecision(1)
                << *lpddr5_peak_gbs << " GB/s (" << *aggregate_peak_bw_pct << "% peak) | DRAM traffic="
                << std::setprecision(2) << (static_cast<double>(aggregate_dram_bytes) / (1024.0 * 1024.0))
                << " MiB (weights=" << (static_cast<double>(aggregate_weight_bytes) / (1024.0 * 1024.0))
                << " MiB) | resident=" << std::setprecision(1) << resident_lpddr5_mib << " MiB\n";
        } else {
            oss << "Roofline   : achieved=" << std::setprecision(2) << aggregate_bw_gbs << " GB/s | DRAM traffic="
                << std::setprecision(2) << (static_cast<double>(aggregate_dram_bytes) / (1024.0 * 1024.0))
                << " MiB (weights=" << (static_cast<double>(aggregate_weight_bytes) / (1024.0 * 1024.0))
                << " MiB) | resident=" << std::setprecision(1) << resident_lpddr5_mib << " MiB\n";
        }
        if (tpot.count > 0) {
            oss << "TPOT (" << std::setw(3) << tpot.count << ") : mean=" << std::setprecision(3) << tpot.mean_ms
                << " ms | p50=" << tpot.p50_ms << " ms | p95=" << tpot.p95_ms << " ms | p99=" << tpot.p99_ms
                << " ms | rate=" << std::setprecision(2) << tpot.mean_tok_per_sec << " tokens/s\n";
        }
        if (mean_temp_c.has_value() && peak_temp_c.has_value()) {
            oss << "Thermal    : mean=" << std::setprecision(1) << *mean_temp_c << " C | peak=" << *peak_temp_c
                << " C\n";
        }
        oss << "Bottleneck : " << bottleneck_tag_str(overall_bottleneck) << "\n";
        if (!top_graphs.empty()) {
            oss << "\nTop-10 Hotspot Graphs:\n";
            oss << std::left << std::setw(28) << "Graph" << std::right << std::setw(7) << "Calls" << std::setw(10)
                << "Wall(ms)" << std::setw(10) << "FW(ms)" << std::setw(10) << "Gap(ms)" << std::setw(10)
                << "BW(GB/s)" << std::setw(8) << "Share%" << " " << std::left << "Tag\n";
            auto fmt_opt = [](const std::optional<double>& v, double scale, int prec) -> std::string {
                if (!v.has_value()) return "n/a";
                std::ostringstream cell;
                cell << std::fixed << std::setprecision(prec) << (*v * scale);
                return cell.str();
            };
            for (const auto& g : top_graphs) {
                oss << std::left << std::setw(28) << g.name.substr(0, 28) << std::right << std::setw(7) << g.calls
                    << std::fixed << std::setprecision(3) << std::setw(10) << (g.total_wall_us / 1000.0)
                    << std::setw(10) << fmt_opt(g.total_fw_us, 1e-3, 3) << std::setw(10)
                    << fmt_opt(g.total_ioctl_us, 1e-3, 3) << std::setw(10)
                    << fmt_opt(g.achieved_bw_gbs, 1.0, 2) << std::setprecision(1) << std::setw(7)
                    << g.share_of_total_pct << "% " << std::left << bottleneck_tag_str(g.bottleneck) << "\n";
            }
        }
        if (!top_host_gaps.empty()) {
            oss << "\nTop-10 Host Gaps (CPU Ops & Driver/IRQ):\n";
            oss << std::left << std::setw(28) << "Gap / Op" << std::setw(16) << "Source" << std::right << std::setw(7)
                << "Calls" << std::setw(10) << "Total(ms)" << std::setw(10) << "Mean(us)" << std::setw(10)
                << "Max(us)" << std::setw(8) << "Share%\n";
            for (const auto& h : top_host_gaps) {
                oss << std::left << std::setw(28) << h.label.substr(0, 28) << std::setw(16) << h.source << std::right
                    << std::setw(7) << h.calls << std::fixed << std::setprecision(3) << std::setw(10)
                    << (h.total_us / 1000.0) << std::setprecision(1) << std::setw(10) << h.mean_us << std::setw(10)
                    << h.max_us << std::setw(7) << h.share_of_total_pct << "%\n";
            }
        }
        return oss.str();
    }
};

namespace detail {

inline std::string json_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream hex;
                    hex << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                    out += hex.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    const double rank = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(rank));
    const auto hi = static_cast<std::size_t>(std::ceil(rank));
    const double frac = rank - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline std::optional<double> parse_temp_file(const std::filesystem::path& path) noexcept {
    try {
        std::ifstream ifs(path);
        if (!ifs) return std::nullopt;
        double val = 0.0;
        if (!(ifs >> val) || !std::isfinite(val)) return std::nullopt;
        const double c = (std::abs(val) > 1000.0) ? (val / 1000.0) : val;
        if (c >= -40.0 && c <= 150.0) return c;
    } catch (...) {
    }
    return std::nullopt;
}

inline std::optional<double> read_npu_temp_c() noexcept {
    if (const char* env_path = std::getenv("DX_PROFILER_TEMP_PATH"); env_path != nullptr && env_path[0] != '\0') {
        return parse_temp_file(env_path);
    }
#ifdef __linux__
    static constexpr const char* kPaths[] = {
        "/sys/class/dxrt/dxrt0/temp",
        "/sys/class/dxrt/dxrt0/temperature",
        "/sys/class/dxrt/dxrt0/device/hwmon/hwmon0/temp1_input",
    };
    for (const char* p : kPaths) {
        if (auto c = parse_temp_file(p); c.has_value()) return c;
    }
#endif
    return std::nullopt;
}

}  // namespace detail

class Profiler {
public:
    using Clock = std::chrono::steady_clock;

    explicit Profiler(std::string model_name)
        : origin_(Clock::now()), model_name_(std::move(model_name)) {}

    void set_poll_temperature(bool enabled) {
        std::lock_guard<std::mutex> lock(mu_);
        poll_temp_ = enabled;
    }

    void set_model_name(std::string name) {
        std::lock_guard<std::mutex> lock(mu_);
        model_name_ = std::move(name);
    }

    void set_peak_bw_gbs(std::optional<double> peak_gbs) {
        std::lock_guard<std::mutex> lock(mu_);
        if (peak_gbs.has_value() && std::isfinite(*peak_gbs) && *peak_gbs > 0.0) {
            lpddr5_peak_bytes_per_sec_ = *peak_gbs * 1e9;
        } else {
            lpddr5_peak_bytes_per_sec_ = std::nullopt;
        }
    }

    [[nodiscard]] double now_us() const noexcept {
        return std::chrono::duration<double, std::micro>(Clock::now() - origin_).count();
    }

    void register_graph(GraphMeta meta) {
        std::lock_guard<std::mutex> lock(mu_);
        graphs_[meta.name] = std::move(meta);
    }

    void set_resident_bytes(std::uint64_t bytes) {
        const double ts = now_us();
        std::lock_guard<std::mutex> lock(mu_);
        resident_lpddr5_bytes_ = bytes;
        counters_.push_back(
            CounterSample{ts, "lpddr5_mib", kTidCtrMem, "lpddr5_mib", static_cast<double>(bytes) / (1024.0 * 1024.0)});
    }

    void record_npu_call(std::string_view graph, double start_us, double wall_us, double fw_us,
                         bool is_batch = false, std::uint32_t batch_count = 1,
                         std::optional<std::uint32_t> token_pos = std::nullopt) {
        const std::uint32_t bc = std::max<std::uint32_t>(1, batch_count);
        const double w = std::max(0.0, wall_us);
        const double fw_work = std::max(0.0, fw_us);
        const bool concurrent = is_batch && bc > 1;
        const std::optional<double> f = concurrent ? std::nullopt : std::optional<double>(fw_work);
        const std::optional<double> gap = concurrent ? std::nullopt : std::optional<double>(std::max(0.0, w - fw_work));
        std::lock_guard<std::mutex> lock(mu_);
        std::uint64_t weight_b = 0;
        std::uint64_t rmap_b = 0;
        std::uint64_t io_b = 0;
        if (auto it = graphs_.find(std::string(graph)); it != graphs_.end()) {
            weight_b = it->second.weight_bytes;
            rmap_b = it->second.rmap_bytes;
            io_b = it->second.io_bytes();
        }
        npu_spans_.push_back(
            NpuSpan{std::string(graph), start_us, w, f, fw_work, gap, weight_b, rmap_b, io_b, is_batch, bc, token_pos});
    }

    void record_npu_call_with_bytes(std::string_view graph, double start_us, double wall_us, double fw_us,
                                    std::uint64_t weight_bytes, std::uint64_t rmap_bytes, std::uint64_t io_bytes,
                                    bool is_batch = false, std::uint32_t batch_count = 1,
                                    std::optional<std::uint32_t> token_pos = std::nullopt) {
        const std::uint32_t bc = std::max<std::uint32_t>(1, batch_count);
        const double w = std::max(0.0, wall_us);
        const double fw_work = std::max(0.0, fw_us);
        const bool concurrent = is_batch && bc > 1;
        const std::optional<double> f = concurrent ? std::nullopt : std::optional<double>(fw_work);
        const std::optional<double> gap = concurrent ? std::nullopt : std::optional<double>(std::max(0.0, w - fw_work));
        std::lock_guard<std::mutex> lock(mu_);
        npu_spans_.push_back(NpuSpan{std::string(graph), start_us, w, f, fw_work, gap, weight_bytes, rmap_bytes,
                                     io_bytes, is_batch, bc, token_pos});
    }

    void record_host_op(HostOpKind kind, std::string_view label, double start_us, double dur_us,
                        std::optional<std::uint32_t> layer = std::nullopt,
                        std::optional<std::uint32_t> token_pos = std::nullopt) {
        std::lock_guard<std::mutex> lock(mu_);
        host_spans_.push_back(HostSpan{kind, std::string(label), start_us, std::max(0.0, dur_us), layer, token_pos});
    }

    void record_token_step(std::uint32_t token_pos, std::string_view stage, double wall_ms,
                           std::optional<std::uint64_t> resident_bytes = std::nullopt,
                           std::optional<double> temp_c = std::nullopt) {
        (void)token_pos;
        const double ts = now_us();
        std::lock_guard<std::mutex> lock(mu_);
        if (resident_bytes.has_value()) {
            resident_lpddr5_bytes_ = *resident_bytes;
        }
        const auto measured_temp = temp_c.has_value() ? temp_c : (poll_temp_ ? detail::read_npu_temp_c() : std::nullopt);
        if (stage == "decode" && wall_ms > 0.0) {
            decode_tokens_ += 1;
            decode_wall_ms_ += wall_ms;
            decode_tpots_ms_.push_back(wall_ms);
            const double tps = (static_cast<double>(decode_tokens_) * 1000.0) / decode_wall_ms_;
            counters_.push_back(CounterSample{ts, "tpot_ms", kTidCtrTpot, "tpot_ms", wall_ms});
            counters_.push_back(CounterSample{ts, "tok_per_sec", kTidCtrTps, "tok_per_sec", tps});
        }
        if (resident_lpddr5_bytes_ > 0) {
            counters_.push_back(CounterSample{ts, "lpddr5_mib", kTidCtrMem, "lpddr5_mib",
                                              static_cast<double>(resident_lpddr5_bytes_) / (1024.0 * 1024.0)});
        }
        if (measured_temp.has_value()) {
            counters_.push_back(CounterSample{ts, "temp_c", kTidCtrTemp, "temp_c", *measured_temp});
        }
    }

    [[nodiscard]] std::string export_perfetto_json() const {
        std::lock_guard<std::mutex> lock(mu_);
        std::ostringstream oss;
        oss << std::setprecision(6);
        oss << "{\n";
        oss << "  \"displayTimeUnit\": \"ms\",\n";
        oss << "  \"metadata\": {\n";
        oss << "    \"profiler\": \"dx-open-profiler\",\n";
        oss << "    \"version\": " << kProfilerVersion << ",\n";
        oss << "    \"model\": \"" << detail::json_escape(model_name_) << "\",\n";
        if (lpddr5_peak_bytes_per_sec_.has_value()) {
            oss << "    \"lpddr5_peak_bytes_per_sec\": " << std::fixed << std::setprecision(1)
                << *lpddr5_peak_bytes_per_sec_ << ",\n";
        }
        oss << "    \"resident_lpddr5_bytes\": " << resident_lpddr5_bytes_ << "\n";
        oss << "  },\n";
        oss << "  \"traceEvents\": [\n";

        bool first = true;
        auto comma = [&]() {
            if (!first) oss << ",\n";
            first = false;
        };
        auto emit_meta = [&](const char* kind, std::uint32_t pid, std::uint32_t tid, const char* name) {
            comma();
            oss << "    {\"name\":\"" << kind << "\",\"ph\":\"M\",\"pid\":" << pid << ",\"tid\":" << tid
                << ",\"args\":{\"name\":\"" << detail::json_escape(name) << "\"}}";
        };

        emit_meta("process_name", kPidNpu, 0, "DX-M1 NPU Firmware");
        emit_meta("thread_name", kPidNpu, kTidNpuFw, "fw_us");
        emit_meta("process_name", kPidDriver, 0, "DX-M1 Driver / PCIe");
        emit_meta("thread_name", kPidDriver, kTidDriverIoctl, "ioctl_wall");
        emit_meta("thread_name", kPidDriver, kTidDriverGap, "ioctl_gap_us");
        emit_meta("process_name", kPidHost, 0, "Host CPU Ops");
        emit_meta("thread_name", kPidHost, kTidHostCpu, "host_ops");
        emit_meta("process_name", kPidCounters, 0, "Telemetry Counters");
        emit_meta("thread_name", kPidCounters, kTidCtrTemp, "temp_c");
        emit_meta("thread_name", kPidCounters, kTidCtrMem, "lpddr5_mib");
        emit_meta("thread_name", kPidCounters, kTidCtrTpot, "tpot_ms");
        emit_meta("thread_name", kPidCounters, kTidCtrTps, "tok_per_sec");

        oss << std::fixed << std::setprecision(3);
        for (const auto& s : npu_spans_) {
            const auto dram = s.dram_bytes();
            const double wall_bw = (s.wall_us > 0.0) ? (static_cast<double>(dram) / (s.wall_us * 1e-6) / 1e9) : 0.0;
            const std::string esc = detail::json_escape(s.graph);

            if (s.fw_us.has_value() && s.ioctl_us.has_value()) {
                const double fw_us = *s.fw_us;
                const double ioctl_us = *s.ioctl_us;
                const double bw = (fw_us > 0.0) ? (static_cast<double>(dram) / (fw_us * 1e-6) / 1e9) : 0.0;
                const double fw_start = s.start_us + ioctl_us * 0.5;

                comma();
                oss << "    {\"name\":\"" << esc << "\",\"cat\":\"npu_fw\",\"ph\":\"X\",\"pid\":" << kPidNpu
                    << ",\"tid\":" << kTidNpuFw << ",\"ts\":" << fw_start << ",\"dur\":" << fw_us
                    << ",\"args\":{\"graph\":\"" << esc << "\",\"fw_us\":" << fw_us << ",\"fw_work_us\":" << s.fw_work_us
                    << ",\"wall_us\":" << s.wall_us << ",\"ioctl_us\":" << ioctl_us
                    << ",\"weight_bytes\":" << s.weight_bytes << ",\"rmap_bytes\":" << s.rmap_bytes
                    << ",\"io_bytes\":" << s.io_bytes << ",\"dram_bytes\":" << dram << ",\"bw_gbs\":" << bw
                    << ",\"wall_bw_gbs\":" << wall_bw << ",\"is_batch\":" << (s.is_batch ? "true" : "false")
                    << ",\"batch_count\":" << s.batch_count;
                if (s.token_pos.has_value()) oss << ",\"token_pos\":" << *s.token_pos;
                oss << "}}";

                comma();
                oss << "    {\"name\":\"" << (s.is_batch ? "EXEC_BATCH " : "EXEC ") << esc
                    << "\",\"cat\":\"driver_ioctl\",\"ph\":\"X\",\"pid\":" << kPidDriver << ",\"tid\":" << kTidDriverIoctl
                    << ",\"ts\":" << s.start_us << ",\"dur\":" << s.wall_us << ",\"args\":{\"graph\":\"" << esc
                    << "\",\"wall_us\":" << s.wall_us << ",\"fw_us\":" << fw_us << ",\"fw_work_us\":" << s.fw_work_us
                    << ",\"ioctl_us\":" << ioctl_us << ",\"is_batch\":" << (s.is_batch ? "true" : "false")
                    << ",\"batch_count\":" << s.batch_count;
                if (s.token_pos.has_value()) oss << ",\"token_pos\":" << *s.token_pos;
                oss << "}}";

                if (ioctl_us > 0.0) {
                    comma();
                    oss << "    {\"name\":\"gap " << esc << "\",\"cat\":\"ioctl_gap\",\"ph\":\"X\",\"pid\":" << kPidDriver
                        << ",\"tid\":" << kTidDriverGap << ",\"ts\":" << s.start_us << ",\"dur\":" << ioctl_us
                        << ",\"args\":{\"graph\":\"" << esc << "\",\"ioctl_us\":" << ioctl_us
                        << ",\"wall_us\":" << s.wall_us << ",\"fw_us\":" << fw_us << "}}";
                }
            } else {
                // Concurrent multi-member batch: export only the measured call wall span with
                // summed member work (`fw_work_us`), never fabricating `npu_fw` or `ioctl_gap`.
                comma();
                oss << "    {\"name\":\"EXEC_BATCH " << esc
                    << "\",\"cat\":\"driver_ioctl\",\"ph\":\"X\",\"pid\":" << kPidDriver << ",\"tid\":" << kTidDriverIoctl
                    << ",\"ts\":" << s.start_us << ",\"dur\":" << s.wall_us << ",\"args\":{\"graph\":\"" << esc
                    << "\",\"wall_us\":" << s.wall_us << ",\"fw_work_us\":" << s.fw_work_us
                    << ",\"timing_mode\":\"concurrent_batch_summed_work\",\"weight_bytes\":" << s.weight_bytes
                    << ",\"rmap_bytes\":" << s.rmap_bytes << ",\"io_bytes\":" << s.io_bytes
                    << ",\"dram_bytes\":" << dram << ",\"wall_bw_gbs\":" << wall_bw
                    << ",\"is_batch\":true,\"batch_count\":" << s.batch_count;
                if (s.token_pos.has_value()) oss << ",\"token_pos\":" << *s.token_pos;
                oss << "}}";
            }
        }

        for (const auto& h : host_spans_) {
            comma();
            oss << "    {\"name\":\"" << detail::json_escape(h.label)
                << "\",\"cat\":\"host_op\",\"ph\":\"X\",\"pid\":" << kPidHost << ",\"tid\":" << kTidHostCpu
                << ",\"ts\":" << h.start_us << ",\"dur\":" << h.dur_us << ",\"args\":{\"op_kind\":\""
                << host_op_kind_str(h.kind) << "\"";
            if (h.layer.has_value()) oss << ",\"layer\":" << *h.layer;
            if (h.token_pos.has_value()) oss << ",\"token_pos\":" << *h.token_pos;
            oss << "}}";
        }

        for (const auto& c : counters_) {
            comma();
            oss << "    {\"name\":\"" << detail::json_escape(c.name)
                << "\",\"cat\":\"counter\",\"ph\":\"C\",\"pid\":" << kPidCounters << ",\"tid\":" << c.tid
                << ",\"ts\":" << c.ts_us << ",\"args\":{\"" << detail::json_escape(c.key) << "\":" << c.value << "}}";
        }

        oss << "\n  ]\n}\n";
        return oss.str();
    }

    void write_perfetto_json(const std::filesystem::path& path) const {
        std::ofstream ofs(path);
        if (!ofs) throw std::runtime_error("cannot write trace file: " + path.string());
        ofs << export_perfetto_json();
    }

    [[nodiscard]] ProfileSummary analyze() const {
        std::lock_guard<std::mutex> lock(mu_);
        std::optional<double> peak_gbs;
        if (lpddr5_peak_bytes_per_sec_.has_value() && *lpddr5_peak_bytes_per_sec_ > 0.0) {
            peak_gbs = *lpddr5_peak_bytes_per_sec_ / 1e9;
        }
        ProfileSummary out;
        out.model = model_name_;
        out.lpddr5_peak_gbs = peak_gbs;
        out.resident_lpddr5_mib = static_cast<double>(resident_lpddr5_bytes_) / (1024.0 * 1024.0);

        struct GAcc {
            std::uint64_t calls = 0;
            std::uint64_t measured_calls = 0;
            std::uint64_t unmeasured_calls = 0;
            double wall_us = 0.0;
            double fw_us = 0.0;
            double fw_work_us = 0.0;
            double ioctl_us = 0.0;
            double max_ioctl_us = 0.0;
            std::uint64_t weight_bytes = 0;
            std::uint64_t io_bytes = 0;
            std::uint64_t dram_bytes = 0;
            std::uint64_t total_dram_bytes = 0;
        };
        std::map<std::string, GAcc> gmap;
        double total_fw_us = 0.0;
        double total_ioctl_us = 0.0;
        double total_batch_wall_us = 0.0;
        double total_batch_fw_work_us = 0.0;
        std::uint64_t measured_dram_bytes = 0;
        std::uint64_t batch_dram_bytes = 0;
        for (const auto& s : npu_spans_) {
            const auto dram = s.dram_bytes();
            const double fw_work = (s.fw_work_us > 0.0) ? s.fw_work_us : s.fw_us.value_or(0.0);
            out.aggregate_dram_bytes += dram;
            out.aggregate_weight_bytes += s.weight_bytes;
            auto& a = gmap[s.graph];
            a.calls += 1;
            a.wall_us += s.wall_us;
            a.fw_work_us += fw_work;
            a.weight_bytes = std::max(a.weight_bytes, s.weight_bytes);
            a.io_bytes = std::max(a.io_bytes, s.io_bytes);
            a.dram_bytes = std::max(a.dram_bytes, dram);
            a.total_dram_bytes += dram;
            if (s.fw_us.has_value() && s.ioctl_us.has_value()) {
                total_fw_us += *s.fw_us;
                total_ioctl_us += *s.ioctl_us;
                measured_dram_bytes += dram;
                a.measured_calls += 1;
                a.fw_us += *s.fw_us;
                a.ioctl_us += *s.ioctl_us;
                a.max_ioctl_us = std::max(a.max_ioctl_us, *s.ioctl_us);
            } else {
                total_batch_wall_us += s.wall_us;
                total_batch_fw_work_us += fw_work;
                batch_dram_bytes += dram;
                a.unmeasured_calls += 1;
            }
        }

        struct HAcc {
            HostOpKind kind = HostOpKind::Other;
            std::uint64_t calls = 0;
            double total_us = 0.0;
            double max_us = 0.0;
        };
        std::map<std::string, HAcc> hmap;
        double total_host_us = 0.0;
        for (const auto& h : host_spans_) {
            total_host_us += h.dur_us;
            auto& a = hmap[h.label];
            a.kind = h.kind;
            a.calls += 1;
            a.total_us += h.dur_us;
            a.max_us = std::max(a.max_us, h.dur_us);
        }

        const double accounted_us = total_fw_us + total_ioctl_us + total_batch_wall_us + total_host_us;
        auto pct = [&](double v) { return accounted_us > 0.0 ? (v / accounted_us) * 100.0 : 0.0; };
        out.total_wall_ms = accounted_us / 1000.0;
        out.npu_fw_ms = total_fw_us / 1000.0;
        out.ioctl_gap_ms = total_ioctl_us / 1000.0;
        out.batch_wall_ms = total_batch_wall_us / 1000.0;
        out.batch_fw_work_ms = total_batch_fw_work_us / 1000.0;
        out.host_cpu_ms = total_host_us / 1000.0;
        out.npu_fw_pct = pct(total_fw_us);
        out.ioctl_gap_pct = pct(total_ioctl_us);
        out.batch_wall_pct = pct(total_batch_wall_us);
        out.host_cpu_pct = pct(total_host_us);
        out.aggregate_bw_gbs =
            (total_fw_us > 0.0) ? (static_cast<double>(measured_dram_bytes) / (total_fw_us * 1e-6) / 1e9) : 0.0;
        if (total_batch_wall_us > 0.0) {
            out.batch_wall_bw_gbs = static_cast<double>(batch_dram_bytes) / (total_batch_wall_us * 1e-6) / 1e9;
        }
        if (peak_gbs.has_value() && total_fw_us > 0.0) {
            out.aggregate_peak_bw_pct = (out.aggregate_bw_gbs / *peak_gbs) * 100.0;
        }

        for (const auto& [name, a] : gmap) {
            const double calls_f = static_cast<double>(std::max<std::uint64_t>(1, a.calls));
            const double wall_bw =
                (a.wall_us > 0.0) ? (static_cast<double>(a.total_dram_bytes) / (a.wall_us * 1e-6) / 1e9) : 0.0;
            if (a.unmeasured_calls == 0) {
                const double bw =
                    (a.fw_us > 0.0) ? (static_cast<double>(a.total_dram_bytes) / (a.fw_us * 1e-6) / 1e9) : 0.0;
                std::optional<double> peak_pct;
                if (peak_gbs.has_value()) {
                    peak_pct = (bw / *peak_gbs) * 100.0;
                }
                const double ioctl_ratio = (a.wall_us > 0.0) ? (a.ioctl_us / a.wall_us) : 0.0;
                const auto tag = (ioctl_ratio >= 0.35)
                                     ? BottleneckTag::LaunchIrqBound
                                     : ((peak_pct.has_value() && *peak_pct >= 50.0) ? BottleneckTag::Lpddr5Bound
                                                                                    : BottleneckTag::Balanced);
                out.top_graphs.push_back(GraphHotspot{name, a.calls, a.wall_us, a.fw_us, a.fw_work_us, a.ioctl_us,
                                                      a.fw_us / calls_f, a.ioctl_us / calls_f, a.weight_bytes,
                                                      a.io_bytes, a.dram_bytes, bw, wall_bw, peak_pct, pct(a.wall_us),
                                                      tag});
            } else {
                out.top_graphs.push_back(GraphHotspot{name, a.calls, a.wall_us, std::nullopt, a.fw_work_us,
                                                      std::nullopt, std::nullopt, std::nullopt, a.weight_bytes,
                                                      a.io_bytes, a.dram_bytes, std::nullopt, wall_bw, std::nullopt,
                                                      pct(a.wall_us), BottleneckTag::ConcurrentBatch});
            }
        }
        std::sort(out.top_graphs.begin(), out.top_graphs.end(), [](const GraphHotspot& a, const GraphHotspot& b) {
            if (a.total_wall_us != b.total_wall_us) return a.total_wall_us > b.total_wall_us;
            return a.name < b.name;
        });
        if (out.top_graphs.size() > 10) out.top_graphs.resize(10);

        for (const auto& [label, a] : hmap) {
            out.top_host_ops.push_back(HostHotspot{
                label, a.kind, a.calls, a.total_us,
                a.total_us / static_cast<double>(std::max<std::uint64_t>(1, a.calls)), a.max_us, pct(a.total_us)});
        }
        std::sort(out.top_host_ops.begin(), out.top_host_ops.end(), [](const HostHotspot& a, const HostHotspot& b) {
            if (a.total_us != b.total_us) return a.total_us > b.total_us;
            return a.label < b.label;
        });
        if (out.top_host_ops.size() > 10) out.top_host_ops.resize(10);

        for (const auto& [name, a] : gmap) {
            if (a.unmeasured_calls == 0 && a.ioctl_us > 0.0) {
                const double calls_f = static_cast<double>(std::max<std::uint64_t>(1, a.measured_calls));
                out.top_host_gaps.push_back(HostGapHotspot{
                    "driver_irq", "ioctl:" + name, a.measured_calls, a.ioctl_us, a.ioctl_us / calls_f, a.max_ioctl_us,
                    pct(a.ioctl_us)});
            }
        }
        for (const auto& [label, a] : hmap) {
            const double calls_f = static_cast<double>(std::max<std::uint64_t>(1, a.calls));
            out.top_host_gaps.push_back(HostGapHotspot{
                host_op_kind_str(a.kind), label, a.calls, a.total_us, a.total_us / calls_f, a.max_us,
                pct(a.total_us)});
        }
        std::sort(out.top_host_gaps.begin(), out.top_host_gaps.end(),
                  [](const HostGapHotspot& a, const HostGapHotspot& b) {
                      if (a.total_us != b.total_us) return a.total_us > b.total_us;
                      return a.label < b.label;
                  });
        if (out.top_host_gaps.size() > 10) out.top_host_gaps.resize(10);

        if (!decode_tpots_ms_.empty()) {
            auto sorted = decode_tpots_ms_;
            std::sort(sorted.begin(), sorted.end());
            double sum = 0.0;
            for (double v : sorted) sum += v;
            out.tpot.count = sorted.size();
            out.tpot.mean_ms = sum / static_cast<double>(sorted.size());
            out.tpot.min_ms = sorted.front();
            out.tpot.p50_ms = detail::percentile_sorted(sorted, 50.0);
            out.tpot.p95_ms = detail::percentile_sorted(sorted, 95.0);
            out.tpot.p99_ms = detail::percentile_sorted(sorted, 99.0);
            out.tpot.max_ms = sorted.back();
            out.tpot.mean_tok_per_sec = out.tpot.mean_ms > 0.0 ? (1000.0 / out.tpot.mean_ms) : 0.0;
        }

        double temp_sum = 0.0;
        double temp_peak = -std::numeric_limits<double>::infinity();
        std::size_t temp_count = 0;
        for (const auto& c : counters_) {
            if (c.key == "temp_c" && std::isfinite(c.value)) {
                temp_sum += c.value;
                temp_peak = std::max(temp_peak, c.value);
                temp_count += 1;
            }
        }
        if (temp_count > 0) {
            out.mean_temp_c = temp_sum / static_cast<double>(temp_count);
            out.peak_temp_c = temp_peak;
        }

        if (out.host_cpu_pct >= 30.0 && out.host_cpu_pct >= out.ioctl_gap_pct &&
            out.host_cpu_pct >= out.npu_fw_pct * 0.6) {
            out.overall_bottleneck = BottleneckTag::HostCpuBound;
        } else if (out.ioctl_gap_pct >= 25.0 && out.ioctl_gap_pct >= out.host_cpu_pct) {
            out.overall_bottleneck = BottleneckTag::LaunchIrqBound;
        } else if (out.npu_fw_pct >= 50.0 ||
                   (out.aggregate_peak_bw_pct.has_value() && *out.aggregate_peak_bw_pct >= 50.0)) {
            out.overall_bottleneck = BottleneckTag::Lpddr5Bound;
        } else {
            out.overall_bottleneck = BottleneckTag::Balanced;
        }
        return out;
    }

private:
    Clock::time_point origin_;
    mutable std::mutex mu_;
    std::string model_name_;
    std::uint64_t resident_lpddr5_bytes_ = 0;
    std::optional<double> lpddr5_peak_bytes_per_sec_;
    bool poll_temp_ = true;
    std::map<std::string, GraphMeta> graphs_;
    std::vector<NpuSpan> npu_spans_;
    std::vector<HostSpan> host_spans_;
    std::vector<CounterSample> counters_;
    std::vector<double> decode_tpots_ms_;
    std::uint64_t decode_tokens_ = 0;
    double decode_wall_ms_ = 0.0;
};

/// Zero-overhead-when-disabled RAII scope guard for C++20 host CPU operators.
class HostScope {
public:
    HostScope(Profiler* profiler, HostOpKind kind, const char* label,
              std::optional<std::uint32_t> layer = std::nullopt,
              std::optional<std::uint32_t> token_pos = std::nullopt) noexcept
        : profiler_(profiler), kind_(kind), label_(label), layer_(layer), token_pos_(token_pos) {
        if (profiler_ != nullptr) {
            start_us_ = profiler_->now_us();
            start_ = Profiler::Clock::now();
        }
    }

    HostScope(const HostScope&) = delete;
    HostScope& operator=(const HostScope&) = delete;

    ~HostScope() noexcept {
        if (profiler_ != nullptr) {
            const double dur_us =
                std::chrono::duration<double, std::micro>(Profiler::Clock::now() - start_).count();
            profiler_->record_host_op(kind_, label_, start_us_, dur_us, layer_, token_pos_);
        }
    }

private:
    Profiler* profiler_;
    HostOpKind kind_;
    const char* label_;
    std::optional<std::uint32_t> layer_;
    std::optional<std::uint32_t> token_pos_;
    double start_us_ = 0.0;
    Profiler::Clock::time_point start_{};
};

}  // namespace dx
