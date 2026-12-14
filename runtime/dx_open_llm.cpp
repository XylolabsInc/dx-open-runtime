// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#include "lfm3.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using dx::llm::Timing;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::runtime_error invalid(const fs::path& file) {
    return std::runtime_error("invalid data in " + file.string());
}

std::vector<float> read_floats(const fs::path& file, size_t count) {
    if (fs::file_size(file) != count * sizeof(float)) throw invalid(file);
    std::vector<float> result(count);
    std::ifstream in(file, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(result.data()), count * sizeof(float)))
        throw invalid(file);
    if (!std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); }))
        throw invalid(file);
    return result;
}

class Embedding {
    size_t bytes;
    void* data = MAP_FAILED;

    static float float16(uint16_t bits) {
        const uint32_t sign = uint32_t(bits & 0x8000) << 16;
        const uint32_t exponent = (bits >> 10) & 31;
        const uint32_t fraction = bits & 1023;
        if (exponent == 0) {
            const float positive = std::ldexp(float(fraction), -24);
            return sign ? -positive : positive;
        }
        const uint32_t shifted = exponent == 31 ? 255 : exponent + 112;
        return std::bit_cast<float>(sign | shifted << 23 | fraction << 13);
    }

public:
    Embedding(const fs::path& file, size_t count) : bytes(count * sizeof(uint16_t)) {
        const int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), file.string());
        struct stat info{};
        if (fstat(fd, &info) == 0 && uint64_t(info.st_size) == bytes)
            data = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (data == MAP_FAILED) throw invalid(file);
    }

    ~Embedding() { if (data != MAP_FAILED) munmap(data, bytes); }
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;

    void lookup(int id, std::span<float> out) const {
        const auto* row = static_cast<const uint16_t*>(data) + size_t(id) * out.size();
        std::transform(row, row + out.size(), out.begin(), float16);
    }
};

struct Dimensions {
    int layers, width, ffn, heads, kv_heads, head_dim, vocab, shard, rotary_rows;
    int context;
    bool qk_norm;
    float epsilon, theta;
    std::vector<int> eos;

    Dimensions(const fs::path& file, int length) : context(length) {
        std::ifstream in(file);
        int qnorm, n_eos;
        if (!(in >> layers >> width >> ffn >> heads >> kv_heads >> head_dim >> vocab >> shard >>
              rotary_rows >> qnorm >> epsilon >> n_eos))
            throw invalid(file);

        const auto shape = std::array{layers, width, ffn, heads, kv_heads, head_dim, vocab, shard, qnorm};
        constexpr auto smol = std::array{30, 576, 1536, 9, 3, 64, 49152, 8192, 0};
        constexpr auto qwen = std::array{28, 1024, 3072, 16, 8, 128, 151936, 8192, 1};
        const bool is_smol = shape == smol;
        if ((!is_smol && shape != qwen) || n_eos < 1 || n_eos > 8 ||
            !std::isfinite(epsilon) || epsilon <= 0)
            throw invalid(file);
        const int max_context = is_smol ? 8192 : 40960;
        if (context < 1 || context > max_context || rotary_rows < 1 || rotary_rows > max_context)
            throw std::invalid_argument("context or RoPE table exceeds model limits");
        theta = is_smol ? 100000.f : 1000000.f;
        qk_norm = qnorm != 0;
        for (int i = 0, id; i < n_eos; ++i) {
            if (!(in >> id) || id < 0 || id >= vocab) throw invalid(file);
            eos.push_back(id);
        }
        std::string extra;
        if (in >> extra) throw invalid(file);
    }

    int query_width() const { return heads * head_dim; }
    int kv_width() const { return kv_heads * head_dim; }
    int norms_per_layer() const { return 2 * width + (qk_norm ? 2 * head_dim : 0); }
    int qkv_width() const { return query_width() + 2 * kv_width(); }
    int scales_per_layer() const { return 4 * width + qkv_width() + query_width() + 3 * ffn; }
    bool stop(int token) const { return std::find(eos.begin(), eos.end(), token) != eos.end(); }
};

std::string indexed(std::string_view base, int index) {
    std::ostringstream name;
    name << base << std::setw(2) << std::setfill('0') << index;
    return name.str();
}

constexpr int graphs_per_layer = 4;

std::vector<fs::path> graph_paths(const fs::path& folder, const Dimensions& dims) {
    std::vector<fs::path> paths;
    for (int layer = 0; layer < dims.layers; ++layer)
        for (std::string_view type : {"_qkv.dxnn", "_o.dxnn", "_mlp_in.dxnn", "_mlp_out.dxnn"})
            paths.push_back(folder / (indexed("l", layer) + std::string(type)));
    for (int index = 0; index * dims.shard < dims.vocab; ++index)
        paths.push_back(folder / (indexed("head", index) + ".dxnn"));
    return paths;
}

std::vector<float> rotary_table(const fs::path& pack, const Dimensions& d) {
    auto table = read_floats(pack / "rotary.f32", size_t(d.rotary_rows) * d.head_dim);
    table.resize(size_t(d.context) * d.head_dim);
    for (int j = 0; j < d.head_dim / 2; ++j) {
        const float inverse = 1.f / std::pow(d.theta, float(2 * j) / d.head_dim);
        for (int position = d.rotary_rows; position < d.context; ++position) {
            const float angle = float(position) * inverse;
            const size_t index = size_t(position) * d.head_dim + j;
            table[index] = std::cos(angle);
            table[index + d.head_dim / 2] = std::sin(angle);
        }
    }
    return table;
}

float dot(const float* a, const float* b, int n) {
    float sum = 0;
#ifdef DX_OPEN_SIMD
#pragma omp simd reduction(+:sum)
#endif
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void rms(const float* input, const float* weight, float* output, int n, float epsilon) {
    const float factor = 1.f / std::sqrt(dot(input, input, n) / n + epsilon);
    for (int i = 0; i < n; ++i) output[i] = (input[i] * factor) * weight[i];
}

struct Cache {
    std::vector<float> keys, values;
    explicit Cache(size_t elements) : keys(elements), values(elements) {}
};

class Decoder {
    Embedding embedding;
    std::vector<float> norms, qkv_scales, scales, rotary;
    std::vector<Cache> cache;
    std::vector<float> hidden, normalized, qkv, attention, projected, probabilities, scaled_input, gate_up, product;
    dx::Session session;
    bool batch;

    void rotate(float* vector, int position) const {
        const auto* cosine = rotary.data() + size_t(position) * dims.head_dim;
        const int half = dims.head_dim / 2;
        const auto* sine = cosine + half;
        for (int i = 0; i < half; ++i) {
            const float a = vector[i], b = vector[i + half];
            vector[i] = a * cosine[i] - b * sine[i];
            vector[i + half] = b * cosine[i] + a * sine[i];
        }
    }

    void project(size_t graph, std::span<const float> input, std::span<float> output, Timing& timing) {
        const auto start = Clock::now();
        const auto response = session.run_f32(graph, input, output);
        timing.runtime += milliseconds(start);
        timing.device += response.inf_time / 1000.0;
    }

    void linear(size_t graph, std::span<const float> input, std::span<float> output,
                const float*& scale, Timing& timing) {
        auto scaled = std::span(scaled_input).first(input.size());
        float gain = 0;
        for (size_t i = 0; i < input.size(); ++i) {
            scaled[i] = input[i] * scale[i];
            gain = std::max(gain, std::abs(scaled[i]));
        }
        gain = std::max(gain, 1.e-8f);
        const float inverse = 1.f / gain;
        for (auto& value : scaled) value *= inverse;
        project(graph, scaled, output, timing);
        scale += input.size();
        for (size_t i = 0; i < output.size(); ++i) output[i] *= scale[i] * gain;
        scale += output.size();
    }

    void attend(const Cache& layer, int position) {
        const int size = dims.head_dim;
        const auto width = size_t(dims.kv_width());
        const float scale = 1.f / std::sqrt(float(size));
        for (int head = 0; head < dims.heads; ++head) {
            const auto* query = qkv.data() + head * size;
            const int group = head / (dims.heads / dims.kv_heads) * size;
            for (int j = 0; j <= position; ++j)
                probabilities[j] = dot(query, layer.keys.data() + size_t(j) * width + group, size) * scale;
            const float high = *std::max_element(probabilities.begin(), probabilities.begin() + position + 1);
            float total = 0;
            for (int j = 0; j <= position; ++j) {
                probabilities[j] = std::exp(probabilities[j] - high);
                total += probabilities[j];
            }
            auto* result = attention.data() + head * size;
            std::fill_n(result, size, 0.f);
            for (int j = 0; j <= position; ++j) {
                const float p = probabilities[j] / total;
                const auto* value = layer.values.data() + size_t(j) * width + group;
                for (int i = 0; i < size; ++i) result[i] += p * value[i];
            }
        }
    }

    void forward_layer(int index, int position, Timing& timing) {
        auto& layer = cache[index];
        const int d = dims.width, head_dim = dims.head_dim;
        const int qw = dims.query_width(), kw = dims.kv_width();
        const auto* weights = norms.data() + index * dims.norms_per_layer();
        const auto* scale = scales.data() + index * dims.scales_per_layer();
        const size_t graph = index * graphs_per_layer;
        rms(hidden.data(), weights, normalized.data(), d, dims.epsilon);
        linear(graph, normalized, qkv, scale, timing);
        auto* queries = qkv.data();
        auto* keys = queries + qw;
        auto* values = keys + kw;
        const auto* undo = qkv_scales.data() + 3 * index;
        for (int i = 0; i < qw; ++i) queries[i] /= undo[0];
        for (int i = 0; i < kw; ++i) {
            keys[i] /= undo[1];
            values[i] /= undo[2];
        }
        for (int i = 0; i < dims.heads; ++i) {
            auto* query = queries + i * head_dim;
            if (dims.qk_norm) rms(query, weights + 2 * d, query, head_dim, dims.epsilon);
            rotate(query, position);
        }
        for (int i = 0; i < dims.kv_heads; ++i) {
            auto* key = keys + i * head_dim;
            if (dims.qk_norm) rms(key, weights + 2 * d + head_dim, key, head_dim, dims.epsilon);
            rotate(key, position);
        }
        std::copy_n(keys, kw, layer.keys.data() + size_t(position) * kw);
        std::copy_n(values, kw, layer.values.data() + size_t(position) * kw);
        attend(layer, position);
        linear(graph + 1, attention, projected, scale, timing);
        for (int i = 0; i < d; ++i) hidden[i] += projected[i];
        rms(hidden.data(), weights + d, normalized.data(), d, dims.epsilon);
        linear(graph + 2, normalized, gate_up, scale, timing);
        for (int i = 0; i < dims.ffn; ++i) {
            const float gate = gate_up[i];
            product[i] = (gate / (1.f + std::exp(-gate))) * gate_up[i + dims.ffn];
        }
        linear(graph + 3, product, projected, scale, timing);
        for (int i = 0; i < d; ++i) hidden[i] += projected[i];
    }

    void check_io(size_t graph, size_t input, size_t output) const {
        const auto& m = session.model(graph);
        if (m.inputs.size() != 1 || m.inputs[0].dtype != dx::DType::f32 ||
            m.inputs[0].elements() != input || m.outputs.size() != 1 ||
            m.outputs[0].dtype != dx::DType::f32 || m.outputs[0].elements() != output)
            throw std::runtime_error("projection tensor size or type mismatch for graph " + std::to_string(graph));
    }

public:
    const Dimensions& dimensions() const { return dims; }
    std::span<const float> output() const { return logits; }
    dx::Residency residency() const { return session.residency(); }
    uint64_t kv_bytes() const { return uint64_t(dims.layers) * dims.context * dims.kv_width() * 2 * sizeof(float); }
    int head_shards() const { return (dims.vocab + dims.shard - 1) / dims.shard; }
    bool head_batched() const { return batch && session.residency().batch_capacity > 0; }

    Decoder(const fs::path& pack, const fs::path& graphs, int context, dx::Submission submission,
            uint32_t spin_us, bool use_batch)
        : Decoder(pack, graphs, Dimensions(pack / "dims.txt", context), submission, spin_us, use_batch) {}

    void forward(int token, int position, bool predict, Timing& timing) {
        if (token < 0 || token >= dims.vocab || position < 0 || position >= dims.context)
            throw std::out_of_range("input token or position exceeds model limits");
        embedding.lookup(token, hidden);
        for (int index = 0; index < dims.layers; ++index) forward_layer(index, position, timing);
        if (predict) {
            rms(hidden.data(), norms.data() + dims.layers * dims.norms_per_layer(),
                normalized.data(), dims.width, dims.epsilon);
            const auto start = Clock::now();
            const double body_device = timing.device;
            if (batch && session.residency().batch_capacity) {
                const auto count = (dims.vocab + dims.shard - 1) / dims.shard;
                const auto us = session.run_shared_f32(graphs_per_layer * dims.layers, count,
                                                       normalized, logits);
                timing.head_wall = milliseconds(start);
                timing.head_device = us / 1000.0;
                timing.runtime += timing.head_wall;
                timing.device += timing.head_device;
                return;
            }
            for (int start_id = 0; start_id < dims.vocab; start_id += dims.shard) {
                auto shard = std::span(logits).subspan(start_id, std::min(dims.shard, dims.vocab - start_id));
                project(graphs_per_layer * dims.layers + start_id / dims.shard, normalized, shard, timing);
            }
            timing.head_wall = milliseconds(start);
            timing.head_device = timing.device - body_device;
        }
    }

private:
    Dimensions dims;
    std::vector<float> logits;

    Decoder(const fs::path& pack, const fs::path& graphs, Dimensions d, dx::Submission submission,
            uint32_t spin_us, bool use_batch)
        : embedding(pack / "embed_head.f16", size_t(d.vocab) * d.width),
          norms(read_floats(pack / "norms.f32", size_t(d.layers) * d.norms_per_layer() + d.width)),
          qkv_scales(read_floats(pack / "qkv_scales.f32", size_t(d.layers) * 3)),
          scales(read_floats(pack / "balanced.f32", size_t(d.layers) * d.scales_per_layer())),
          rotary(rotary_table(pack, d)), hidden(d.width), normalized(d.width),
          qkv(d.qkv_width()), attention(d.query_width()), projected(d.width), probabilities(d.context),
          scaled_input(std::max({d.width, d.query_width(), d.ffn})), gate_up(2 * d.ffn), product(d.ffn),
          session(graph_paths(graphs, d), submission, spin_us), batch(use_batch), dims(std::move(d)), logits(dims.vocab) {
        if (std::any_of(qkv_scales.begin(), qkv_scales.end(), [](float scale) { return scale <= 0; }) ||
            std::any_of(scales.begin(), scales.end(), [](float scale) { return scale <= 0; }))
            throw invalid(pack / "scale tables");
        cache.reserve(dims.layers);
        for (int index = 0; index < dims.layers; ++index) {
            const size_t graph = index * graphs_per_layer;
            check_io(graph, dims.width, dims.qkv_width());
            check_io(graph + 1, dims.query_width(), dims.width);
            check_io(graph + 2, dims.width, 2 * dims.ffn);
            check_io(graph + 3, dims.ffn, dims.width);
            cache.emplace_back(size_t(dims.context) * dims.kv_width());
        }
        for (int start = 0; start < dims.vocab; start += dims.shard)
            check_io(graphs_per_layer * dims.layers + start / dims.shard, dims.width,
                     std::min(dims.shard, dims.vocab - start));
    }
};

struct Options {
    fs::path pack, graphs, fp32, output;
    std::vector<fs::path> ids;
    int context = 1024, max_new = 16;
    float temperature = 0;
    uint64_t seed = 0;
    bool lfm3 = false, plan = false, trace = false, continuation_only = false;
    dx::Submission submission = dx::Submission::automatic;
    uint32_t spin_us = dx::default_spin_us;
    bool batch = true;
};

template<class T>
T number(std::string_view text) {
    T value{};
    const auto [next, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || next != text.data() + text.size())
        throw std::invalid_argument("invalid number: " + std::string(text));
    return value;
}

const char* usage =
    "dx_open_llm --pack DIR --graphs DIR --output DIR --ids FILE [--ids FILE ...]\n"
    "            [--lfm3] [--fp32 FILE] [--plan] [--continuation-only]\n"
    "            [--ctx N] [--max-new N] [--temperature T] [--seed N] [--trace]\n"
    "            [--split|--v2|--fast] [--spin-us N] [--no-batch]\n";

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--lfm3") { options.lfm3 = true; continue; }
        if (option == "--plan") { options.plan = true; continue; }
        if (option == "--trace") { options.trace = true; continue; }
        if (option == "--continuation-only") { options.continuation_only = true; continue; }
        if (option == "--fast") { options.submission = dx::Submission::fast; continue; }
        if (option == "--v2") { options.submission = dx::Submission::combined; continue; }
        if (option == "--no-batch") { options.batch = false; continue; }
        if (option == "--split") { options.submission = dx::Submission::split; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + std::string(option));
        const char* value = argv[i];
        if (option == "--pack") options.pack = value;
        else if (option == "--graphs") options.graphs = value;
        else if (option == "--fp32") options.fp32 = value;
        else if (option == "--output") options.output = value;
        else if (option == "--ids") options.ids.emplace_back(value);
        else if (option == "--ctx") options.context = number<int>(value);
        else if (option == "--max-new") options.max_new = number<int>(value);
        else if (option == "--temperature") options.temperature = number<float>(value);
        else if (option == "--spin-us") options.spin_us = number<uint32_t>(value);
        else if (option == "--seed") options.seed = number<uint64_t>(value);
        else throw std::invalid_argument("unknown option: " + std::string(option));
    }
    if (options.plan) {
        if (!options.lfm3 || options.pack.empty() || options.graphs.empty())
            throw std::invalid_argument(usage);
        return options;
    }
    const bool has_model = !options.graphs.empty() != !options.fp32.empty();
    if ((!options.lfm3 && !options.fp32.empty()) || options.pack.empty() || !has_model ||
        options.output.empty() || options.ids.empty() || options.max_new < 1 || options.context < 1 ||
        !std::isfinite(options.temperature) || options.temperature < 0)
        throw std::invalid_argument(usage);
    std::set<fs::path> stems;
    for (const auto& ids : options.ids)
        if (!stems.insert(ids.stem()).second)
            throw std::invalid_argument("each prompt must have a distinct filename stem");
    return options;
}

std::vector<int> token_ids(const std::string& line) {
    std::vector<int> ids;
    std::istringstream input(line);
    for (std::string token; input >> token;) ids.push_back(number<int>(token));
    return ids;
}

int sample(std::span<const float> logits, float temperature, std::mt19937_64& rng) {
    const auto first = std::max_element(logits.begin(), logits.end());
    if (temperature == 0) return int(first - logits.begin());
    const double high = *first;
    std::vector<double> weights;
    weights.reserve(logits.size());
    for (float x : logits) weights.push_back(std::exp((x - high) / temperature));
    return std::discrete_distribution<int>(weights.begin(), weights.end())(rng);
}

std::ofstream output_file(const fs::path& path, std::ios::openmode mode = std::ios::out) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path, mode);
    return stream;
}

template<class Engine>
void run_prompt(Engine& decoder, const Options& options, const fs::path& ids, std::mt19937_64& rng) {
    std::ifstream file(ids);
    std::string prompt_line, truth_line;
    if (!std::getline(file, prompt_line)) throw invalid(ids);
    if (options.trace) std::getline(file, truth_line);
    auto prompt = token_ids(prompt_line);
    const auto truth = token_ids(truth_line);
    const size_t first_prediction = prompt.size();
    const auto& dims = decoder.dimensions();
    if (prompt.empty() || (options.trace && truth.empty())) throw invalid(ids);
    if (options.trace) prompt.insert(prompt.end(), truth.begin(), truth.end() - 1);
    const size_t generated_steps = options.trace ? 0 : size_t(options.max_new - 1);
    if (prompt.size() + generated_steps > size_t(dims.context))
        throw std::invalid_argument("prompt and generation exceed --ctx");
    if (std::any_of(prompt.begin(), prompt.end(), [&](int token) { return token < 0 || token >= dims.vocab; }))
        throw invalid(ids);

    const auto stem = (options.output / ids.stem()).string();
    auto tokens = output_file(stem + ".tokens");
    auto timings = output_file(stem + ".csv");
    std::ofstream trace;
    if (options.trace) trace = output_file(stem + ".logits.f32", std::ios::binary);
    timings << "pos,stage,wall_ms,npu_ms,runtime_ms,prediction,head_ms,head_npu_sum_ms\n"
            << std::fixed << std::setprecision(7);
    const auto step = [&](int token, int position, bool predict, const char* stage) {
        Timing timing;
        const auto start = Clock::now();
        decoder.forward(token, position, predict, timing);
        const int next = predict ? sample(decoder.output(), options.trace ? 0.f : options.temperature, rng) : -1;
        timing.wall = milliseconds(start);
        timings << position << ',' << stage << ',' << timing.wall << ',' << timing.device << ','
                << timing.runtime << ',' << next << ',' << timing.head_wall << ','
                << timing.head_device << '\n';
        if (options.trace && predict) {
            const auto logits = decoder.output();
            trace.write(reinterpret_cast<const char*>(logits.data()), logits.size_bytes());
        }
        return next;
    };
    int next = -1;
    for (size_t i = 0; i < prompt.size(); ++i) {
        const char* stage = i + 1 < first_prediction ? "prefill" : i + 1 == first_prediction ? "first" : "decode";
        const bool predict = (options.trace && !options.continuation_only) || i + 1 >= first_prediction;
        next = step(prompt[i], int(i), predict, stage);
    }
    if (!options.trace) {
        for (int i = 0; i < options.max_new; ++i) {
            tokens << next << '\n';
            if (dims.stop(next) || i + 1 == options.max_new) break;
            next = step(next, int(prompt.size()) + i, true, "decode");
        }
    }
    if (options.trace) trace.close();
    tokens.close();
    timings.close();
    std::cout << "done=" << ids.stem().string() << " prompt_tokens=" << first_prediction << '\n';
}

template<class Engine>
void run(Engine& decoder, const Options& options, Clock::time_point start) {
    const auto resident = decoder.residency();
    const auto& d = decoder.dimensions();
    std::cout << std::fixed << std::setprecision(3) << "load_ms=" << milliseconds(start)
              << " graphs=" << resident.graphs << " device_bytes=" << resident.device_bytes
              << " pinned_buffers=" << resident.pinned_buffers << '/' << resident.dma_buffers
              << " mapped_bytes=" << resident.mapped_bytes << " spin_us=" << resident.spin_us
              << " head_shards=" << decoder.head_shards()
              << " batch_capacity=" << (decoder.head_batched() ? resident.batch_capacity : 0)
              << " ctx=" << d.context << " fp32_kv_bytes=" << decoder.kv_bytes() << std::endl;
    std::mt19937_64 random(options.seed);
    for (const auto& ids : options.ids) run_prompt(decoder, options, ids, random);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    const auto options = parse(argc, argv);
    if (options.plan) {
        const auto graphs = dx::llm::lfm3_graphs(options.pack, options.graphs);
        const auto bytes = dx::llm::lfm3_resident_bytes(graphs);
        std::cout << "graphs=" << graphs.size() << " device_bytes=" << bytes << '\n';
        return 0;
    }
    fs::create_directories(options.output);
    const auto start = Clock::now();
    if (options.lfm3) {
        dx::llm::Lfm3 decoder(options.pack, options.graphs, options.fp32, options.context,
                              options.submission, options.spin_us, options.batch);
        run(decoder, options, start);
    } else {
        Decoder decoder(options.pack, options.graphs, options.context, options.submission,
                        options.spin_us, options.batch);
        run(decoder, options, start);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "dx_open_llm: " << e.what() << '\n';
    return 1;
}
