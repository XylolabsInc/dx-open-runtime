// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#include "lfm3.hpp"

#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace dx::llm {
namespace {
namespace fs = std::filesystem;
using D = Lfm3Dimensions;
using Clock = std::chrono::steady_clock;
constexpr int width = D::width, ffn = D::ffn, head_dim = D::head_dim;
constexpr int kv_width = D::kv_width(), qkv_gate = width + 2 * kv_width + D::heads;
constexpr float epsilon = 1.e-5f;
constexpr uint64_t page = 4096, resident_limit = uint64_t{7} << 29;

enum class Kind { convolution, full_attention, sliding_attention };
Kind layer_kind(int index) {
    if (index % 4 == 2) return Kind::full_attention;
    if (index > 0 && index % 4 == 0) return Kind::sliding_attention;
    return Kind::convolution;
}

int operator_rows(int index) {
    return layer_kind(index) == Kind::convolution ? 3 * width : qkv_gate;
}

size_t align(size_t bytes, size_t multiple) {
    return (bytes + multiple - 1) / multiple * multiple;
}

[[noreturn]] void bad_file(const fs::path& path) {
    throw std::runtime_error("invalid LFM3 pack file " + path.string());
}

template<class T>
class Mapped {
    const size_t bytes;
    void* ptr = MAP_FAILED;

public:
    Mapped(const fs::path& path, size_t count) : bytes(count * sizeof(T)) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
        struct stat info{};
        if (fstat(fd, &info) == 0 && info.st_size >= 0 && uint64_t(info.st_size) == bytes)
            ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) bad_file(path);
    }
    ~Mapped() { munmap(ptr, bytes); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;

    const T* data() const { return static_cast<const T*>(ptr); }
};

std::vector<float> floats(const fs::path& path, size_t count, bool positive = false) {
    Mapped<float> mapped(path, count);
    std::vector<float> values(mapped.data(), mapped.data() + count);
    for (float value : values)
        if (!std::isfinite(value) || (positive && value <= 0)) bad_file(path);
    return values;
}

std::string indexed(std::string_view prefix, int n) {
    std::ostringstream name;
    name << prefix << std::setfill('0') << std::setw(2) << n;
    return name.str();
}

struct Layout {
    int head_shards, mlp_shards, head_rows;
};

Layout layout(const fs::path& path) {
    std::ifstream file(path);
    std::string name, extra;
    int version, heads, mlp;
    if (!(file >> name >> version >> heads >> mlp) || name != "lfm3" || version != 1 ||
        (heads != 18 && heads != 24 && heads != 30) || (mlp != 1 && mlp != 2) || (file >> extra))
        bad_file(path);
    return {heads, mlp, int(align((D::vocab + heads - 1) / heads, 64))};
}

size_t dense_elements() {
    size_t elements = 0;
    for (int i = 0; i < D::layers; ++i)
        elements += size_t(width) * (operator_rows(i) + width + 3 * ffn);
    return elements;
}

size_t host_elements() {
    return size_t(D::layers * 4 + 1) * width + 13 * D::filter * width + 11 * 2 * head_dim + head_dim;
}

float unpack(uint16_t value) {
    return std::bit_cast<float>(uint32_t(value) << 16);
}

float dot(const float* a, const float* b, int n) {
    double sum = 0;
#ifdef DX_OPEN_SIMD
#pragma omp simd reduction(+:sum)
#endif
    for (int i = 0; i < n; ++i) sum += double(a[i]) * b[i];
    return float(sum);
}

float head_dot(const float* a, const uint16_t* b) {
    double sum = 0;
#ifdef DX_OPEN_SIMD
#pragma omp simd reduction(+:sum)
#endif
    for (int i = 0; i < width; ++i) sum += double(a[i]) * unpack(b[i]);
    return float(sum);
}

void rms(const float* input, const float* norm, float* out, int rows) {
    const float gain = 1.f / std::sqrt(dot(input, input, rows) / rows + epsilon);
    for (int i = 0; i < rows; ++i) out[i] = (input[i] * gain) * norm[i];
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

struct Rotary {
    std::array<float, head_dim / 2> cosine, sine;

    Rotary(const float* inverse, int position) {
        for (int i = 0; i < head_dim / 2; ++i) {
            const float angle = float(position) * inverse[i];
            cosine[i] = std::cos(angle);
            sine[i] = std::sin(angle);
        }
    }

    void apply(float* vector) const {
        for (int i = 0; i < head_dim / 2; ++i) {
            const float a = vector[i], b = vector[i + head_dim / 2];
            vector[i] = a * cosine[i] - b * sine[i];
            vector[i + head_dim / 2] = b * cosine[i] + a * sine[i];
        }
    }
};

struct Layer {
    Kind kind;
    int slots;
    std::vector<float> keys, values, conv;
    const float* norms;
    const float* matrices;
};

int checked_context(int context) {
    if (context < 1 || context > D::max_context)
        throw std::invalid_argument("context exceeds LFM3 limits");
    return context;
}

class OpenBackend final : public ProjectionBackend {
    static std::vector<fs::path> paths(std::span<const Projection> graphs) {
        lfm3_resident_bytes(graphs);
        std::vector<fs::path> result;
        result.reserve(graphs.size());
        for (const auto& graph : graphs) result.push_back(graph.path);
        return result;
    }

    Session session;

public:
    OpenBackend(std::span<const Projection> graphs, Submission submission, uint32_t spin_us)
        : session(paths(graphs), submission, spin_us) {}

    Residency residency() const override { return session.residency(); }

    double run(size_t graph, std::span<const float> input, std::span<float> output) override {
        return session.run_f32(graph, input, output).inf_time / 1000.;
    }

    size_t batch_limit(size_t first, size_t count) const override {
        const auto mem = session.residency();
        if (count <= 1 || mem.batch_capacity <= 1 || mem.mapped_bytes <= page) return 1;
        const size_t cap = std::min<size_t>(count, mem.batch_capacity);
        const auto& initial = session.model(first);
        uint64_t bytes = page + initial.input_bytes;
        size_t fit = 0;
        for (; fit < cap; ++fit) {
            const auto& m = session.model(first + fit);
            if (bytes + m.output_arena > mem.mapped_bytes) break;
            bytes += m.output_arena;
        }
        if (fit < count && fit >= 3) fit -= fit % 3;
        return std::max<size_t>(fit, 1);
    }

    double run_shared(size_t first, size_t count, std::span<const float> input,
                      std::span<float> output) override {
        return session.run_shared_f32(first, count, input, output) / 1000.;
    }
};
} // namespace

std::vector<Projection> lfm3_graphs(const fs::path& pack, const fs::path& graphs) {
    const auto plan = layout(pack / "layout.txt");
    std::vector<Projection> result;
    const auto add = [&](std::string name, int input, int output) {
        result.push_back({graphs / (name + ".dxnn"), size_t(input), size_t(output), align(output, 64)});
    };
    for (int i = 0; i < D::layers; ++i) {
        const auto name = indexed("l", i);
        add(name + "_operator_in", width, operator_rows(i));
        add(name + "_operator_out", width, width);
        for (int j = 0; j < plan.mlp_shards; ++j)
            add(name + "_gate_up" + (plan.mlp_shards == 1 ? "" : indexed("_", j)),
                width, 2 * ffn / plan.mlp_shards);
        add(name + "_down", ffn, width);
    }
    for (int i = 0; i < plan.head_shards; ++i)
        add(indexed("head", i), width, std::min(plan.head_rows, D::vocab - i * plan.head_rows));
    return result;
}

uint64_t lfm3_resident_bytes(std::span<const Projection> graphs) {
    uint64_t weights_commands = 0, arena = 0;
    if (graphs.empty()) throw std::invalid_argument("empty LFM3 graph list");
    for (const auto& graph : graphs) {
        const auto m = inspect(graph.path);
        if (m.inputs.size() != 1 || m.inputs[0].dtype != DType::f32 ||
            m.inputs[0].elements() != graph.input || m.outputs.size() != 1 ||
            m.outputs[0].dtype != DType::f32 || m.outputs[0].elements() != graph.padded)
            throw std::runtime_error("unexpected LFM3 DXNN I/O in " + graph.path.string());
        weights_commands += align(m.weight.size, page) + align(m.rmap.size, page);
        arena = std::max(arena, uint64_t(m.input_bytes) + m.output_arena);
    }
    const uint64_t resident = page + align(arena, page) + weights_commands;
    if (resident >= resident_limit) throw std::runtime_error("LFM3 residency exceeds the 3.5 GiB limit");
    return resident;
}

std::unique_ptr<ProjectionBackend> open_backend(std::span<const Projection> graphs,
                                                Submission submission, uint32_t spin_us) {
    return std::make_unique<OpenBackend>(graphs, submission, spin_us);
}

struct Lfm3::Impl {
    D dimensions;
    Mapped<uint16_t> embedding;
    std::vector<float> host;
    std::vector<Projection> graphs;
    std::vector<float> scales;
    std::unique_ptr<Mapped<float>> dense;
    std::unique_ptr<ProjectionBackend> backend;
    std::vector<Layer> layers;
    const float* final_norm;
    const float* inv_freq;
    std::vector<float> hidden, normalized, operator_in, operator_out, projected;
    std::vector<float> gate_up, product, logits, probabilities, scaled_input, padded_output;
    std::vector<float> head_padded;
    size_t graph = 0;
    const float* scale = nullptr;
    int next_position = 0;
    uint64_t cache_bytes = 0;
    int n_head_shards = 0;
    size_t head_first = 0;
    bool batch_head = false;

    Impl(const fs::path& pack, const fs::path& graph_dir, const fs::path& fp32,
         int context, Submission submission, uint32_t spin_us, bool use_batch,
         BackendFactory factory)
        : dimensions{checked_context(context)},
          embedding(pack / "embed.bf16", size_t(D::vocab) * width),
          host(floats(pack / "host.f32", host_elements())),
          hidden(width), normalized(width), operator_in(3 * width), operator_out(width),
          projected(width), gate_up(2 * ffn), product(ffn), logits(D::vocab),
          probabilities(context), scaled_input(ffn), padded_output(align(2 * ffn, 64)) {
        if (fp32.empty()) {
            const auto plan = layout(pack / "layout.txt");
            n_head_shards = plan.head_shards;
            graphs = lfm3_graphs(pack, graph_dir);
            head_first = graphs.size() - size_t(n_head_shards);
            size_t count = 0;
            for (const auto& g : graphs) count += g.input + g.output;
            scales = floats(pack / "scales.f32", count, true);
        } else {
            dense = std::make_unique<Mapped<float>>(fp32, dense_elements());
        }

        const float* norm = host.data();
        size_t offset = 0;
        layers.reserve(D::layers);
        for (int i = 0; i < D::layers; ++i) {
            const Kind kind = layer_kind(i);
            const int slots = kind == Kind::sliding_attention ? std::min(context, D::window) : context;
            Layer layer{kind, slots, {}, {}, {}, norm, dense ? dense->data() + offset : nullptr};
            norm += 4 * width;
            if (kind == Kind::convolution) {
                layer.conv.resize(D::filter * width);
                norm += D::filter * width;
            } else {
                layer.keys.resize(size_t(slots) * kv_width);
                layer.values.resize(layer.keys.size());
                cache_bytes += 2 * layer.keys.size() * sizeof(float);
                norm += 2 * head_dim;
            }
            offset += size_t(width) * (operator_rows(i) + width + 3 * ffn);
            layers.push_back(std::move(layer));
        }
        final_norm = norm;
        inv_freq = norm + width;

        if (fp32.empty()) {
            backend = factory(graphs, submission, spin_us);
            if (use_batch && n_head_shards > 1 && backend->batch_limit(head_first, size_t(n_head_shards)) > 1) {
                size_t scale_off = 0;
                for (size_t i = 0; i < head_first; ++i) scale_off += graphs[i].input + graphs[i].output;
                const float* base_in = scales.data() + scale_off;
                bool shared_scales = true;
                size_t total_padded = 0;
                size_t cursor = scale_off;
                for (int i = 0; i < n_head_shards; ++i) {
                    const auto& g = graphs[head_first + size_t(i)];
                    if (std::memcmp(base_in, scales.data() + cursor, g.input * sizeof(float)) != 0)
                        shared_scales = false;
                    cursor += g.input + g.output;
                    total_padded += g.padded;
                }
                if (shared_scales) {
                    batch_head = true;
                    head_padded.resize(total_padded);
                }
            }
        }
    }

    float normalize_input(std::span<const float> input, const float* in_scale, std::span<float> scaled) {
        float gain = 1.e-8f;
        for (size_t i = 0; i < input.size(); ++i) {
            scaled[i] = input[i] * in_scale[i];
            gain = std::max(gain, std::abs(scaled[i]));
        }
        const float inv = 1.f / gain;
        for (float& x : scaled) x *= inv;
        return gain;
    }

    void device_project(std::span<const float> input, std::span<float> output, Timing& time) {
        const auto& spec = graphs.at(graph);
        if (input.size() != spec.input || output.size() != spec.output)
            throw std::logic_error("unexpected LFM3 projection shape");
        auto scaled = std::span(scaled_input).first(spec.input);
        auto padded = std::span(padded_output).first(spec.padded);
        const float gain = normalize_input(input, scale, scaled);

        const auto start = Clock::now();
        time.device += backend->run(graph++, scaled, padded);
        time.runtime += std::chrono::duration<double, std::milli>(Clock::now() - start).count();

        scale += input.size();
        for (size_t i = 0; i < output.size(); ++i) output[i] = padded[i] * (scale[i] * gain);
        scale += output.size();
    }

    void project(std::span<const float> input, std::span<float> output, const float*& weight, Timing& time) {
        if (dense) {
            for (size_t i = 0; i < output.size(); ++i)
                output[i] = dot(input.data(), weight + i * input.size(), int(input.size()));
            weight += input.size() * output.size();
        } else {
            while (!output.empty()) {
                const size_t rows = graphs.at(graph).output;
                if (rows > output.size()) throw std::logic_error("invalid LFM3 projection split");
                device_project(input, output.first(rows), time);
                output = output.subspan(rows);
            }
        }
    }

    void project_head_batched(std::span<const float> input, Timing& time) {
        auto scaled = std::span(scaled_input).first(width);
        const float gain = normalize_input(input, scale, scaled);

        const auto start = Clock::now();
        double fw_ms = 0;
        size_t done = 0, padded_off = 0;
        while (done < size_t(n_head_shards)) {
            const size_t remaining = size_t(n_head_shards) - done;
            const size_t chunk = backend->batch_limit(head_first + done, remaining);
            size_t chunk_elems = 0;
            for (size_t j = 0; j < chunk; ++j)
                chunk_elems += graphs[head_first + done + j].padded;
            auto out_span = std::span(head_padded).subspan(padded_off, chunk_elems);
            if (chunk > 1)
                fw_ms += backend->run_shared(head_first + done, chunk, scaled, out_span);
            else
                fw_ms += backend->run(head_first + done, scaled, out_span);
            done += chunk;
            padded_off += chunk_elems;
        }
        time.head_wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        time.head_device = fw_ms;
        time.runtime += time.head_wall;
        time.device += time.head_device;

        size_t out_off = 0;
        padded_off = 0;
        for (int s = 0; s < n_head_shards; ++s) {
            const auto& spec = graphs[head_first + size_t(s)];
            scale += spec.input;
            const float* src = head_padded.data() + padded_off;
            float* dst = logits.data() + out_off;
            for (size_t i = 0; i < spec.output; ++i) dst[i] = src[i] * (scale[i] * gain);
            scale += spec.output;
            out_off += spec.output;
            padded_off += spec.padded;
        }
        graph += size_t(n_head_shards);
    }

    void short_conv(Layer& layer, int position) {
        const auto* kernel = layer.norms + 4 * width;
        float* state = layer.conv.data() + position % D::filter * width;
        for (int i = 0; i < width; ++i)
            state[i] = operator_in[i] * operator_in[2 * width + i];
        const int start = std::max(0, position + 1 - D::filter);
        for (int i = 0; i < width; ++i) {
            float sum = 0;
            for (int t = start; t <= position; ++t)
                sum += layer.conv[t % D::filter * width + i] * kernel[i * D::filter + t - position + D::filter - 1];
            operator_out[i] = operator_in[width + i] * sum;
        }
    }

    void attention(Layer& layer, int position, const Rotary& rotary) {
        auto* query = operator_in.data();
        auto* key = query + width;
        const auto* value = key + kv_width;
        const auto* gates = value + kv_width;
        const auto* norm = layer.norms + 4 * width;

        for (int h = 0; h < D::heads; ++h) {
            auto* q = query + h * head_dim;
            rms(q, norm, q, head_dim);
            rotary.apply(q);
        }
        for (int h = 0; h < D::kv_heads; ++h) {
            auto* k = key + h * head_dim;
            rms(k, norm + head_dim, k, head_dim);
            rotary.apply(k);
        }
        const size_t slot = size_t(position % layer.slots) * kv_width;
        std::copy_n(key, kv_width, layer.keys.data() + slot);
        std::copy_n(value, kv_width, layer.values.data() + slot);

        const int count = std::min(position + 1, layer.slots);
        const int start = position + 1 - count;
        const float attention_scale = 1.f / std::sqrt(float(head_dim));
        auto probs = std::span(probabilities).first(count);
        for (int h = 0; h < D::heads; ++h) {
            const int group = h / (D::heads / D::kv_heads) * head_dim;
            for (int j = 0; j < count; ++j) {
                const size_t kv_slot = size_t((start + j) % layer.slots) * kv_width + group;
                probs[j] = dot(query + h * head_dim, layer.keys.data() + kv_slot, head_dim) * attention_scale;
            }
            const float peak = *std::max_element(probs.begin(), probs.end());
            double total = 0;
            for (float& p : probs) {
                p = std::exp(p - peak);
                total += p;
            }

            auto* out = operator_out.data() + h * head_dim;
            std::array<double, head_dim> sum{};
            for (int j = 0; j < count; ++j) {
                const size_t kv_slot = size_t((start + j) % layer.slots) * kv_width + group;
                const auto* v = layer.values.data() + kv_slot;
                const float p = probs[j] / float(total);
                for (int i = 0; i < head_dim; ++i) sum[i] += double(p) * v[i];
            }
            const float gate = sigmoid(gates[h]);
            for (int i = 0; i < head_dim; ++i) out[i] = float(sum[i]) * gate;
        }
    }

    void residual(const float* norm) {
        rms(projected.data(), norm, projected.data(), width);
        for (int i = 0; i < width; ++i) hidden[i] += projected[i];
    }

    void forward(int token, int position, bool predict, Timing& time) {
        if (token < 0 || token >= D::vocab || position < 0 || position >= dimensions.context ||
            (position && position != next_position))
            throw std::out_of_range("invalid LFM3 token or position");
        next_position = position + 1;
        graph = 0;
        scale = scales.data();
        const auto* row = embedding.data() + size_t(token) * width;
        std::transform(row, row + width, hidden.begin(), unpack);
        const Rotary full(inv_freq, position), sliding(inv_freq + head_dim / 2, position);
        for (int i = 0; i < D::layers; ++i) {
            auto& layer = layers[i];
            auto* weight = layer.matrices;
            const auto* norm = layer.norms;
            rms(hidden.data(), norm, normalized.data(), width);
            project(normalized, std::span(operator_in).first(operator_rows(i)), weight, time);
            if (layer.kind == Kind::convolution) short_conv(layer, position);
            else attention(layer, position, layer.kind == Kind::full_attention ? full : sliding);

            project(operator_out, projected, weight, time);
            residual(norm + width);
            rms(hidden.data(), norm + 2 * width, normalized.data(), width);
            project(normalized, gate_up, weight, time);
            for (int j = 0; j < ffn; ++j)
                product[j] = (gate_up[j] / (1.f + std::exp(-gate_up[j]))) * gate_up[ffn + j];
            project(product, projected, weight, time);
            residual(norm + 3 * width);
        }
        if (!predict) return;
        rms(hidden.data(), final_norm, normalized.data(), width);
        if (dense) {
            for (int id = 0; id < D::vocab; ++id)
                logits[id] = head_dot(normalized.data(), embedding.data() + size_t(id) * width);
        } else if (batch_head) {
            project_head_batched(normalized, time);
        } else {
            const auto head_start = Clock::now();
            const double body_device = time.device;
            const float* weight = nullptr;
            project(normalized, logits, weight, time);
            time.head_wall = std::chrono::duration<double, std::milli>(Clock::now() - head_start).count();
            time.head_device = time.device - body_device;
        }
    }
};

Lfm3::Lfm3(const fs::path& pack, const fs::path& graphs, const fs::path& fp32,
           int context, Submission submission, uint32_t spin_us, bool use_batch,
           BackendFactory factory)
    : impl(std::make_unique<Impl>(pack, graphs, fp32, context, submission, spin_us, use_batch, factory)) {}
Lfm3::~Lfm3() = default;
const Lfm3Dimensions& Lfm3::dimensions() const { return impl->dimensions; }
std::span<const float> Lfm3::output() const { return impl->logits; }
Residency Lfm3::residency() const { return impl->backend ? impl->backend->residency() : Residency{}; }
uint64_t Lfm3::kv_bytes() const { return impl->cache_bytes; }
int Lfm3::head_shards() const { return impl->n_head_shards; }
bool Lfm3::head_batched() const { return impl->batch_head; }
void Lfm3::forward(int token, int position, bool predict, Timing& timing) {
    impl->forward(token, position, predict, timing);
}
} // namespace dx::llm
