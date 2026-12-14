// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// Open DX-M1 decoder for Qwen3, Qwen3-VL text, Qwen3.5 hybrid (Gated DeltaNet + attention),
// and Gemma-4 text packs. All linear projections and the tied vocabulary head execute on DX-M1
// via dx_open_rt; embeddings, norms, RoPE, attention, DeltaNet state, activations, and argmax
// run on the host.
#include "dx_open_rt.hpp"

#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr uint64_t page = 4096, resident_limit = uint64_t{7} << 29;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
size_t align(size_t v, size_t m) { return (v + m - 1) / m * m; }
float bf(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

struct Timing { double wall = 0, device = 0, runtime = 0, head_wall = 0, head_device = 0; };

template<class T>
class Mapped {
    size_t bytes = 0;
    void* ptr = MAP_FAILED;
public:
    Mapped() = default;
    Mapped(const fs::path& path, size_t count) : bytes(count * sizeof(T)) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
        struct stat info{};
        if (fstat(fd, &info) == 0 && uint64_t(info.st_size) == bytes)
            ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) throw std::runtime_error("bad size or mmap failure: " + path.string());
    }
    ~Mapped() { if (ptr != MAP_FAILED) munmap(ptr, bytes); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    const T* data() const { return static_cast<const T*>(ptr); }
};

std::vector<float> read_floats(const fs::path& path) {
    const auto n = fs::file_size(path) / 4;
    std::vector<float> v(n);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(v.data()), n * 4)) throw std::runtime_error("read " + path.string());
    for (float x : v) if (!std::isfinite(x)) throw std::runtime_error("non-finite in " + path.string());
    return v;
}

struct Dims {
    std::map<std::string, std::vector<std::string>> kv;
    explicit Dims(const fs::path& path) {
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream s(line);
            std::string key, tok;
            s >> key;
            while (s >> tok) kv[key].push_back(tok);
        }
        if (kv.empty()) throw std::runtime_error("empty dims " + path.string());
    }
    const std::vector<std::string>& at(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("missing dims key " + k);
        return it->second;
    }
    int i(const std::string& k) const { return std::stoi(at(k)[0]); }
    float f(const std::string& k) const { return std::stof(at(k)[0]); }
    std::string s(const std::string& k) const { return at(k)[0]; }
    std::vector<int> list(const std::string& k) const {
        const auto& v = at(k);
        std::vector<int> out;
        for (size_t j = 1; j < v.size(); ++j) out.push_back(std::stoi(v[j]));
        return out;
    }
};

// Host threads for head-parallel loops during batched prefill (decode stays single-threaded).
int g_threads = 1;
#ifdef _OPENMP
#include <omp.h>
inline int thread_id() { return omp_get_thread_num(); }
#else
inline int thread_id() { return 0; }
#endif

// ---------------------------------------------------------------- vector math
inline float dotf(const float* a, const float* b, int n) {
    float s = 0;
#pragma omp simd reduction(+:s)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
inline float dot_bf(const float* a, const uint16_t* b, int n) {
    float s = 0;
#pragma omp simd reduction(+:s)
    for (int i = 0; i < n; ++i) s += a[i] * bf(b[i]);
    return s;
}
void rms(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float g = float(1.0 / std::sqrt(ss / n + eps));
    if (w) for (int i = 0; i < n; ++i) out[i] = (x[i] * g) * w[i];
    else for (int i = 0; i < n; ++i) out[i] = x[i] * g;
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float gelu_tanh(float x) {
    return 0.5f * x * (1.f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

// rotate_half RoPE over the first `rot` dims of a head; inv has rot/2 entries (zeros are identity).
struct Rope {
    std::vector<float> c, s;
    void set(const float* inv, int half, int pos) {
        c.resize(half); s.resize(half);
        for (int i = 0; i < half; ++i) { const float a = float(pos) * inv[i]; c[i] = std::cos(a); s[i] = std::sin(a); }
    }
    void apply(float* v) const {
        const int half = int(c.size());
        for (int i = 0; i < half; ++i) {
            const float a = v[i], b = v[i + half];
            v[i] = a * c[i] - b * s[i];
            v[i + half] = b * c[i] + a * s[i];
        }
    }
};

// Causal softmax attention for one query head over a (ring) KV cache.
void attend(const float* q, const float* keys, const float* values, int stride, int hd, int slots,
            int pos, int window, float scale, float* probs, float* out) {
    const int count = std::min(pos + 1, window);
    const int start = pos + 1 - count;
    float peak = -INFINITY;
    for (int j = 0; j < count; ++j) {
        const size_t slot = size_t((start + j) % slots) * stride;
        probs[j] = dotf(q, keys + slot, hd) * scale;
        peak = std::max(peak, probs[j]);
    }
    double total = 0;
    for (int j = 0; j < count; ++j) { probs[j] = std::exp(probs[j] - peak); total += probs[j]; }
    const float inv = float(1.0 / total);
    std::fill_n(out, hd, 0.f);
    for (int j = 0; j < count; ++j) {
        const float p = probs[j] * inv;
        const float* v = values + size_t((start + j) % slots) * stride;
#pragma omp simd
        for (int i = 0; i < hd; ++i) out[i] += p * v[i];
    }
}

// ---------------------------------------------------------------- projections
struct Graph { std::string name; size_t input, output, padded; bool head; int seq = 1; };

class Projector {
public:
    std::vector<Graph> graphs;
    std::map<std::string, size_t> index;
    std::vector<float> scales;
    std::vector<size_t> scale_off;
    std::unique_ptr<dx::Session> session;
    // FP32 mode
    std::unique_ptr<Mapped<uint16_t>> dense;
    const uint16_t* embed = nullptr;
    std::vector<size_t> dense_off;
    std::vector<size_t> head_row;
    std::vector<float> scaled, padded, head_padded;
    size_t head_first = 0, head_count = 0;
    bool batch_head = false;
    int width = 0;

    Projector(const fs::path& pack, const fs::path& graph_dir, const fs::path& dense_path, const uint16_t* emb,
              int width_, dx::Submission sub, uint32_t spin, bool use_batch, bool use_prefill = false,
              bool use_outliers = false)
        : embed(emb), width(width_) {
        std::ifstream in(pack / "graphs.txt");
        std::string name;
        size_t input, output, max_in = 0, max_pad = 0, head_rows = 0, off = 0;
        while (in >> name >> input >> output) {
            const bool head = name.rfind("head", 0) == 0;
            index[name] = graphs.size();
            graphs.push_back({name, input, output, align(output, 64), head});
            dense_off.push_back(off);
            head_row.push_back(head_rows);
            if (head) head_rows += output; else off += input * output;
            max_in = std::max(max_in, input);
            max_pad = std::max(max_pad, align(output, 64));
        }
        if (graphs.empty()) throw std::runtime_error("no graphs");
        for (size_t g = 0; g < graphs.size(); ++g)
            if (graphs[g].head) { if (!head_count) head_first = g; ++head_count; }
        scaled.resize(max_in);
        padded.resize(max_pad);
        if (!dense_path.empty()) {
            dense = std::make_unique<Mapped<uint16_t>>(dense_path, off);
            if (use_prefill) {  // host-math check of the prefill path: alias <name>_p128 to the dense projection
                prefill_seq = 16;
                const size_t count = graphs.size();
                for (size_t g = 0; g < count; ++g)
                    if (!graphs[g].head) index[graphs[g].name + "_p16"] = g;
            }
            return;
        }
        scales = read_floats(pack / "scales.f32");
        size_t so = 0;
        for (const auto& g : graphs) { scale_off.push_back(so); so += g.input + g.output; }
        if (so != scales.size()) throw std::runtime_error("scales.f32 size mismatch");
        if (use_prefill && fs::exists(pack / "prefill.txt")) {
            // Static S-token prefill copies of the body projections; same scale tables as their decode graphs.
            std::ifstream pf(pack / "prefill.txt");
            int seq;
            while (pf >> name >> input >> output >> seq) {
                index[name] = graphs.size();
                graphs.push_back({name, input, output, align(output, 64), false, seq});
                scale_off.push_back(so);
                so += input + output;
            }
            const auto extra = read_floats(pack / "scales_prefill.f32");
            scales.insert(scales.end(), extra.begin(), extra.end());
            if (so != scales.size()) throw std::runtime_error("scales_prefill.f32 size mismatch");
        }
        for (float s : scales) if (s <= 0) throw std::runtime_error("non-positive scale");
        outlier_k.assign(graphs.size(), 0);
        outlier_wt.assign(graphs.size(), nullptr);
        if (use_outliers && fs::exists(pack / "outliers.txt")) {
            // Per-token outlier split: the k largest |x*scale| inputs of these graphs are applied on the host in
            // FP32 from bf16 W^T; the NPU sees the remaining inputs (graphs were calibrated the same way).
            std::ifstream ol(pack / "outliers.txt");
            std::vector<std::pair<size_t, int>> listed;
            size_t total = 0;
            int k;
            while (ol >> name >> k) { listed.push_back({id(name), k}); total += graphs[id(name)].input * graphs[id(name)].output; }
            if (total) {
                outlier_map = std::make_unique<Mapped<uint16_t>>(pack / "outliers_wt.bf16", total);
                size_t off = 0;
                for (auto [g, kk] : listed) {
                    outlier_k[g] = kk;
                    outlier_wt[g] = outlier_map->data() + off;
                    off += graphs[g].input * graphs[g].output;
                    auto twin = index.find(graphs[g].name + "_p" + std::to_string(prefill_seq_hint(pack)));
                    if (twin != index.end()) { outlier_k[twin->second] = kk; outlier_wt[twin->second] = outlier_wt[g]; }
                }
                outlier_graphs = listed.size();
            }
        }
        std::vector<fs::path> paths;
        uint64_t weights = 0, arena = 0;
        for (auto& g : graphs) {
            paths.push_back(graph_dir / (g.name + ".dxnn"));
            const auto m = dx::inspect(paths.back());
            const size_t S = size_t(g.seq);
            if (m.inputs.size() != 1 || m.inputs[0].dtype != dx::DType::f32 || m.inputs[0].elements() != g.input * S ||
                m.outputs.size() != 1 || m.outputs[0].dtype != dx::DType::f32 || m.outputs[0].elements() < g.output * S ||
                m.outputs[0].elements() > (g.output + 128) * S || m.outputs[0].elements() % S)
                throw std::runtime_error("unexpected DXNN I/O in " + paths.back().string());
            g.padded = m.outputs[0].elements() / S;
            if (S == 1 && g.padded > padded.size()) padded.resize(g.padded);
            if (S > 1) {
                batch_in.resize(std::max(batch_in.size(), g.input * S));
                batch_out.resize(std::max(batch_out.size(), g.padded * S));
                prefill_seq = int(S);
            }
            weights += align(m.weight.size, page) + align(m.rmap.size, page);
            arena = std::max(arena, uint64_t(m.input_bytes) + m.output_arena);
        }
        const uint64_t resident = page + align(arena, page) + weights;
        std::cerr << "planned_device_bytes=" << resident << "\n";
        if (resident >= resident_limit) throw std::runtime_error("graph set exceeds the 3.5 GiB residency limit");
        session = std::make_unique<dx::Session>(paths, sub, spin);
        if (std::getenv("ZOO_ZERO")) zero_offsets();
        if (std::getenv("ZOO_SHIFT"))
            shift_offsets(std::stof(std::getenv("ZOO_SHIFT")), std::getenv("ZOO_SHIFT_ON") ? std::getenv("ZOO_SHIFT_ON") : "_down");
        if (use_batch && head_count > 1 && batch_limit(head_first, head_count) > 1) {
            bool shared = true;
            for (size_t g = head_first + 1; g < head_first + head_count; ++g)
                if (std::memcmp(scales.data() + scale_off[head_first], scales.data() + scale_off[g], width * 4))
                    shared = false;
            if (shared) {
                batch_head = true;
                size_t total = 0;
                for (size_t g = head_first; g < head_first + head_count; ++g) total += graphs[g].padded;
                head_padded.resize(total);
            }
        }
    }

    // ZOO_ZERO=1: each graph's output for an all-zero input (it should be 0), subtracted from every later output.
    std::vector<std::vector<float>> zero;
    void zero_offsets() {
        zero.resize(graphs.size());
        double worst = 0;
        std::string worst_name;
        for (size_t g = 0; g < graphs.size(); ++g) {
            const auto& G = graphs[g];
            const size_t S = size_t(G.seq);
            std::vector<float> in(G.input * S, 0.f), out(G.padded * S);
            session->run_f32(g, in, out);
            zero[g].resize(G.padded);
            double n2 = 0;
            for (size_t o = 0; o < G.padded; ++o) { zero[g][o] = out[o * S]; n2 += double(out[o * S]) * out[o * S]; }
            if (std::sqrt(n2) > worst) { worst = std::sqrt(n2); worst_name = G.name; }
        }
        std::cerr << "zero_offsets graphs=" << graphs.size() << " largest_norm=" << worst << " (" << worst_name << ")\n";
    }
    float z(size_t g, size_t o) const { return zero.empty() || zero[g].empty() ? 0.f : zero[g][o]; }

    // ZOO_SHIFT=c on the graphs ZOO_SHIFT_ON names (a substring, or PREFIX*SUFFIX): feed (x + c) / (1 + c), so inputs
    // near 0 no longer take INT8 code 0 (rows where most inputs do carry a large device-side offset), and recover
    // x W = (1 + c) (out - r), r being the graph's output for the constant input c / (1 + c), measured here.
    std::vector<float> shift;
    static bool matches(const std::string& name, const std::string& on) {
        const auto star = on.find('*');
        if (star == std::string::npos) return name.find(on) != std::string::npos;
        return name.size() >= on.size() - 1 && name.compare(0, star, on, 0, star) == 0 &&
               name.compare(name.size() - (on.size() - star - 1), std::string::npos, on, star + 1) == 0;
    }
    void shift_offsets(float c, const std::string& on) {
        shift.assign(graphs.size(), 0.f);
        zero.resize(graphs.size());
        size_t count = 0;
        for (size_t g = 0; g < graphs.size(); ++g) {
            const auto& G = graphs[g];
            if (G.head || !matches(G.name, on)) continue;
            const size_t S = size_t(G.seq);
            std::vector<float> in(G.input * S, c / (1.f + c)), out(G.padded * S);
            session->run_f32(g, in, out);
            zero[g].resize(G.padded);
            for (size_t o = 0; o < G.padded; ++o) zero[g][o] = out[o * S];
            shift[g] = c;
            ++count;
        }
        std::cerr << "shift_offsets c=" << c << " graphs=" << count << "\n";
    }
    float sh(size_t g) const { return shift.empty() ? 0.f : shift[g]; }

    size_t batch_limit(size_t first, size_t count) const {
        const auto mem = session->residency();
        if (count <= 1 || mem.batch_capacity <= 1 || mem.mapped_bytes <= page) return 1;
        const size_t cap = std::min<size_t>(count, mem.batch_capacity);
        uint64_t bytes = page + session->model(first).input_bytes;
        size_t fit = 0;
        for (; fit < cap; ++fit) {
            const auto& m = session->model(first + fit);
            if (bytes + m.output_arena > mem.mapped_bytes) break;
            bytes += m.output_arena;
        }
        if (fit < count && fit >= 3) fit -= fit % 3;
        return std::max<size_t>(fit, 1);
    }

    std::vector<float> batch_in, batch_out, gains;
    int prefill_seq = 0;
    std::vector<int> outlier_k;
    std::vector<const uint16_t*> outlier_wt;
    std::unique_ptr<Mapped<uint16_t>> outlier_map;
    size_t outlier_graphs = 0;
    std::vector<int> order;
    static int prefill_seq_hint(const fs::path& pack) {
        std::ifstream pf(pack / "prefill.txt");
        std::string n; size_t a, b; int seq = 0;
        pf >> n >> a >> b >> seq;
        return seq;
    }
    // Pick the k largest |scaled| inputs, zero them in `scaled`, and return their indices in `order`.
    void split_outliers(float* scaled, size_t n, int k) {
        order.resize(n);
        for (size_t i = 0; i < n; ++i) order[i] = int(i);
        std::nth_element(order.begin(), order.begin() + k, order.end(),
                         [&](int a, int b) { return std::abs(scaled[a]) > std::abs(scaled[b]); });
        for (int j = 0; j < k; ++j) scaled[order[j]] = 0.f;
    }
    void add_outliers(size_t g, const float* x, float* y, int k) const {
        const auto& G = graphs[g];
        for (int j = 0; j < k; ++j) {
            const int c = order[j];
            const float xc = x[c];
            const uint16_t* w = outlier_wt[g] + size_t(c) * G.output;
            for (size_t o = 0; o < G.output; ++o) y[o] += xc * bf(w[o]);
        }
    }
    bool has(const std::string& name) const { return index.count(name) != 0; }

    // Run n <= S rows (row-major n x input) through a static S-token graph laid out [1, C, 1, S].
    void run_batch(size_t g, const float* X, int n, float* Y, Timing& t) {
        const auto& G = graphs[g];
        if (dense) {
            for (int r = 0; r < n; ++r)
                run(g, std::span(X + size_t(r) * G.input, G.input), std::span(Y + size_t(r) * G.output, G.output), t);
            return;
        }
        const size_t S = size_t(G.seq);
        if (n < 1 || size_t(n) > S) throw std::logic_error("prefill rows exceed graph seq " + G.name);
        const float* s = scales.data() + scale_off[g];
        std::fill_n(batch_in.begin(), G.input * S, 0.f);
        gains.resize(n);
        const int k = outlier_k[g];
        std::vector<std::vector<int>> picked(k ? n : 0);
        for (int r = 0; r < n; ++r) {
            const float* x = X + size_t(r) * G.input;
            for (size_t i = 0; i < G.input; ++i) scaled[i] = x[i] * s[i];
            if (k) { split_outliers(scaled.data(), G.input, k); picked[r].assign(order.begin(), order.begin() + k); }
            float gain = 1e-8f;
            for (size_t i = 0; i < G.input; ++i) gain = std::max(gain, std::abs(scaled[i]));
            const float inv = 1.f / gain;
            const float sa = 1.f / (1.f + sh(g)), sb = sh(g) * sa;
            for (size_t i = 0; i < G.input; ++i) batch_in[i * S + r] = scaled[i] * inv * sa + sb;
            gains[r] = gain;
        }
        const auto start = Clock::now();
        t.device += session->run_f32(g, std::span(batch_in).first(G.input * S),
                                     std::span(batch_out).first(G.padded * S)).inf_time / 1000.;
        t.runtime += ms_since(start);
        s += G.input;
        for (int r = 0; r < n; ++r) {
            float* y = Y + size_t(r) * G.output;
            const float m = 1.f + sh(g);
            for (size_t o = 0; o < G.output; ++o) y[o] = m * (batch_out[o * S + r] - z(g, o)) * (s[o] * gains[r]);
            if (k) {
                std::copy(picked[r].begin(), picked[r].end(), order.begin());
                add_outliers(g, X + size_t(r) * G.input, y, k);
            }
        }
    }

    size_t id(const std::string& name) const {
        auto it = index.find(name);
        if (it == index.end()) throw std::runtime_error("missing graph " + name);
        return it->second;
    }

    float normalize(std::span<const float> x, const float* s, float* out) const {
        float gain = 1e-8f;
        for (size_t i = 0; i < x.size(); ++i) { out[i] = x[i] * s[i]; gain = std::max(gain, std::abs(out[i])); }
        const float inv = 1.f / gain;
        for (size_t i = 0; i < x.size(); ++i) out[i] *= inv;
        return gain;
    }

    void run(size_t g, std::span<const float> x, std::span<float> y, Timing& t) {
        const auto& G = graphs[g];
        if (x.size() != G.input || y.size() != G.output) throw std::logic_error("projection shape " + G.name);
        if (dense) {
            const uint16_t* w = G.head ? embed + head_row[g] * size_t(width) : dense->data() + dense_off[g];
#pragma omp parallel for schedule(static)
            for (size_t r = 0; r < G.output; ++r) y[r] = dot_bf(x.data(), w + r * G.input, int(G.input));
            return;
        }
        const float* s = scales.data() + scale_off[g];
        const int k = outlier_k[g];
        float gain;
        if (k) {
            for (size_t i = 0; i < G.input; ++i) scaled[i] = x[i] * s[i];
            split_outliers(scaled.data(), G.input, k);
            gain = 1e-8f;
            for (size_t i = 0; i < G.input; ++i) gain = std::max(gain, std::abs(scaled[i]));
            const float inv = 1.f / gain;
            for (size_t i = 0; i < G.input; ++i) scaled[i] *= inv;
        } else {
            gain = normalize(x, s, scaled.data());
        }
        if (const float c = sh(g)) {
            const float sa = 1.f / (1.f + c), sb = c * sa;
            for (size_t i = 0; i < G.input; ++i) scaled[i] = scaled[i] * sa + sb;
        }
        const auto start = Clock::now();
        t.device += session->run_f32(g, std::span(scaled).first(G.input), std::span(padded).first(G.padded)).inf_time / 1000.;
        t.runtime += ms_since(start);
        s += G.input;
        const float m = 1.f + sh(g);
        for (size_t i = 0; i < G.output; ++i) y[i] = m * (padded[i] - z(g, i)) * (s[i] * gain);
        if (k) add_outliers(g, x.data(), y.data(), k);
    }

    void head(std::span<const float> x, std::span<float> logits, Timing& t) {
        const auto start = Clock::now();
        const double dev0 = t.device, rt0 = t.runtime;
        if (dense || !batch_head) {
            size_t off = 0;
            for (size_t g = head_first; g < head_first + head_count; ++g) {
                run(g, x, logits.subspan(off, graphs[g].output), t);
                off += graphs[g].output;
            }
            t.head_wall = ms_since(start);
            t.head_device = t.device - dev0;
            (void)rt0;
            return;
        }
        const float* s0 = scales.data() + scale_off[head_first];
        const float gain = normalize(x, s0, scaled.data());
        double fw = 0;
        size_t done = 0, poff = 0;
        while (done < head_count) {
            const size_t chunk = batch_limit(head_first + done, head_count - done);
            size_t elems = 0;
            for (size_t j = 0; j < chunk; ++j) elems += graphs[head_first + done + j].padded;
            auto out = std::span(head_padded).subspan(poff, elems);
            auto in = std::span(scaled).first(width);
            if (chunk > 1) fw += session->run_shared_f32(head_first + done, chunk, in, out) / 1000.;
            else fw += session->run_f32(head_first + done, in, out).inf_time / 1000.;
            done += chunk;
            poff += elems;
        }
        t.head_wall = ms_since(start);
        t.head_device = fw;
        t.runtime += t.head_wall;
        t.device += fw;
        size_t off = 0;
        poff = 0;
        for (size_t g = head_first; g < head_first + head_count; ++g) {
            const float* s = scales.data() + scale_off[g] + graphs[g].input;
            for (size_t i = 0; i < graphs[g].output; ++i)
                logits[off + i] = (head_padded[poff + i] - z(g, i)) * (s[i] * gain);
            off += graphs[g].output;
            poff += graphs[g].padded;
        }
    }

    dx::Residency residency() const { return session ? session->residency() : dx::Residency{}; }
};

// ---------------------------------------------------------------- decoders
class Decoder {
public:
    virtual ~Decoder() = default;
    virtual void forward(int token, int pos, bool predict, Timing& t) = 0;
    // Batched prompt prefill from position 0 through static S-token graphs; logits for the last token.
    virtual bool prefill(const int* /*tokens*/, int /*n*/, Timing& /*t*/) { return false; }
    std::vector<float> logits;
    std::vector<int> eos;
    int vocab = 0, context = 0;
    float softcap = 0;
    uint64_t state_bytes = 0;
    std::unique_ptr<Projector> proj;
    std::vector<float> probs_mt;  // per-thread softmax scratch for head-parallel prefill
    int prefill_threads = 1;
    float* probs_for(int tid) { return probs_mt.data() + size_t(tid) * context; }
    bool stop(int id) const { return std::find(eos.begin(), eos.end(), id) != eos.end(); }
};

struct Common {
    Dims dims;
    Mapped<uint16_t> embed;
    std::vector<float> host;
    size_t cursor = 0;
    Common(const fs::path& pack) : dims(pack / "dims.txt"),
        embed(pack / "embed.bf16", size_t(dims.i("vocab")) * dims.i("width")), host(read_floats(pack / "host.f32")) {
        if (host.size() != size_t(dims.i("host_floats"))) throw std::runtime_error("host.f32 size mismatch");
    }
    const float* take(size_t n) {
        if (cursor + n > host.size()) throw std::runtime_error("host.f32 too small");
        const float* p = host.data() + cursor;
        cursor += n;
        return p;
    }
    void finish() const { if (cursor != host.size()) throw std::runtime_error("host.f32 layout mismatch"); }
    void lookup(int id, float* out, int width, float scale = 1.f) const {
        const uint16_t* row = embed.data() + size_t(id) * width;
        for (int i = 0; i < width; ++i) out[i] = bf(row[i]) * scale;
    }
};

// Qwen3 dense decoder (Qwen3-VL-2B text model).
class Qwen3 final : public Decoder {
    Common c;
    int L, D, F, H, KV, HD;
    float eps;
    struct Layer { const float *in_norm, *post_norm, *q_norm, *k_norm; size_t g_qkv, g_o, g_gu, g_down; std::vector<float> k, v; };
    std::vector<Layer> layers;
    const float *final_norm, *inv;
    std::vector<float> h, x, qkv, att, o, gu, prod, probs;
    Rope rope;
public:
    Qwen3(const fs::path& pack, std::unique_ptr<Projector> p, int ctx) : c(pack) {
        proj = std::move(p);
        const auto& d = c.dims;
        L = d.i("layers"); D = d.i("width"); F = d.i("ffn"); H = d.i("heads"); KV = d.i("kv_heads"); HD = d.i("head_dim");
        eps = d.f("eps"); vocab = d.i("vocab"); eos = d.list("eos"); context = ctx;
        for (int l = 0; l < L; ++l) {
            Layer y;
            y.in_norm = c.take(D); y.post_norm = c.take(D); y.q_norm = c.take(HD); y.k_norm = c.take(HD);
            char pre[16]; snprintf(pre, sizeof pre, "l%02d", l);
            y.g_qkv = proj->id(std::string(pre) + "_qkv"); y.g_o = proj->id(std::string(pre) + "_o");
            y.g_gu = proj->id(std::string(pre) + "_gate_up"); y.g_down = proj->id(std::string(pre) + "_down");
            y.k.resize(size_t(ctx) * KV * HD); y.v.resize(y.k.size());
            state_bytes += 2 * y.k.size() * 4;
            layers.push_back(std::move(y));
        }
        final_norm = c.take(D); inv = c.take(HD / 2); c.finish();
        h.resize(D); x.resize(D); qkv.resize((H + 2 * KV) * HD); att.resize(H * HD); o.resize(D);
        gu.resize(2 * F); prod.resize(F); probs.resize(ctx); logits.resize(vocab);
    }
    void forward(int token, int pos, bool predict, Timing& t) override {
        if (pos >= context) throw std::out_of_range("context");
        c.lookup(token, h.data(), D);
        rope.set(inv, HD / 2, pos);
        const float scale = 1.f / std::sqrt(float(HD));
        for (auto& y : layers) {
            rms(h.data(), y.in_norm, x.data(), D, eps);
            proj->run(y.g_qkv, x, qkv, t);
            float* q = qkv.data(); float* k = q + H * HD; float* v = k + KV * HD;
            for (int i = 0; i < H; ++i) { rms(q + i * HD, y.q_norm, q + i * HD, HD, eps); rope.apply(q + i * HD); }
            for (int i = 0; i < KV; ++i) { rms(k + i * HD, y.k_norm, k + i * HD, HD, eps); rope.apply(k + i * HD); }
            std::copy_n(k, KV * HD, y.k.data() + size_t(pos) * KV * HD);
            std::copy_n(v, KV * HD, y.v.data() + size_t(pos) * KV * HD);
            for (int i = 0; i < H; ++i) {
                const int g = i / (H / KV) * HD;
                attend(q + i * HD, y.k.data() + g, y.v.data() + g, KV * HD, HD, context, pos, context, scale,
                       probs_for(0), att.data() + i * HD);
            }
            proj->run(y.g_o, att, o, t);
            for (int i = 0; i < D; ++i) h[i] += o[i];
            rms(h.data(), y.post_norm, x.data(), D, eps);
            proj->run(y.g_gu, x, gu, t);
            for (int i = 0; i < F; ++i) prod[i] = silu(gu[i]) * gu[F + i];
            proj->run(y.g_down, prod, o, t);
            for (int i = 0; i < D; ++i) h[i] += o[i];
        }
        if (!predict) return;
        rms(h.data(), final_norm, x.data(), D, eps);
        proj->head(x, logits, t);
    }

    void prefill_chunk(const int* tokens, int n, int p0, Timing& t) {
        const std::string sfx = "_p" + std::to_string(proj->prefill_seq);
        const int QKV = (H + 2 * KV) * HD;
        std::vector<float> Hs(size_t(n) * D), X(size_t(n) * D), Q(size_t(n) * QKV), A(size_t(n) * H * HD),
            O(size_t(n) * D), GU(size_t(n) * 2 * F), P(size_t(n) * F);
        for (int r = 0; r < n; ++r) c.lookup(tokens[r], Hs.data() + size_t(r) * D, D);
        const float scale = 1.f / std::sqrt(float(HD));
        char pre[16];
        for (int l = 0; l < L; ++l) {
            auto& y = layers[l];
            snprintf(pre, sizeof pre, "l%02d", l);
            const std::string b(pre);
            for (int r = 0; r < n; ++r) rms(Hs.data() + size_t(r) * D, y.in_norm, X.data() + size_t(r) * D, D, eps);
            proj->run_batch(proj->id(b + "_qkv" + sfx), X.data(), n, Q.data(), t);
            for (int pos = 0; pos < n; ++pos) {
                const int ap = p0 + pos;
                rope.set(inv, HD / 2, ap);
                float* q = Q.data() + size_t(pos) * QKV; float* k = q + H * HD; float* v = k + KV * HD;
                for (int i = 0; i < H; ++i) { rms(q + i * HD, y.q_norm, q + i * HD, HD, eps); rope.apply(q + i * HD); }
                for (int i = 0; i < KV; ++i) { rms(k + i * HD, y.k_norm, k + i * HD, HD, eps); rope.apply(k + i * HD); }
                std::copy_n(k, KV * HD, y.k.data() + size_t(ap) * KV * HD);
                std::copy_n(v, KV * HD, y.v.data() + size_t(ap) * KV * HD);
#pragma omp parallel for num_threads(g_threads) if(g_threads > 1)
                for (int i = 0; i < H; ++i) {
                    const int g = i / (H / KV) * HD;
                    attend(q + i * HD, y.k.data() + g, y.v.data() + g, KV * HD, HD, context, ap, context, scale,
                           probs_for(thread_id()), A.data() + size_t(pos) * H * HD + i * HD);
                }
            }
            proj->run_batch(proj->id(b + "_o" + sfx), A.data(), n, O.data(), t);
            for (size_t i = 0; i < Hs.size(); ++i) Hs[i] += O[i];
            for (int r = 0; r < n; ++r) rms(Hs.data() + size_t(r) * D, y.post_norm, X.data() + size_t(r) * D, D, eps);
            proj->run_batch(proj->id(b + "_gate_up" + sfx), X.data(), n, GU.data(), t);
            for (int r = 0; r < n; ++r)
                for (int i = 0; i < F; ++i)
                    P[size_t(r) * F + i] = silu(GU[size_t(r) * 2 * F + i]) * GU[size_t(r) * 2 * F + F + i];
            proj->run_batch(proj->id(b + "_down" + sfx), P.data(), n, O.data(), t);
            for (size_t i = 0; i < Hs.size(); ++i) Hs[i] += O[i];
        }
        std::copy_n(Hs.data() + size_t(n - 1) * D, D, h.data());
    }

    bool prefill(const int* tokens, int n, Timing& t) override {
        const int S = proj->prefill_seq;
        if (!S || !proj->has("l00_qkv_p" + std::to_string(S))) return false;
        const int saved = g_threads;
        g_threads = prefill_threads;
        for (int p0 = 0; p0 < n; p0 += S) prefill_chunk(tokens + p0, std::min(S, n - p0), p0, t);
        g_threads = saved;
        rms(h.data(), final_norm, x.data(), D, eps);
        proj->head(x, logits, t);
        return true;
    }
};

// Qwen3.5 hybrid decoder: Gated DeltaNet (linear attention) + gated full attention.
class Qwen35 final : public Decoder {
    Common c;
    int L, D, F, H, KV, HD, ROT, Hk, Hv, Dk, Dv, K, conv_dim, key_dim, value_dim;
    float eps;
    std::string types;
    struct Layer {
        bool full;
        const float *in_norm, *post_norm, *conv_w = nullptr, *dt_bias = nullptr, *neg_a = nullptr, *gnorm = nullptr;
        const float *q_norm = nullptr, *k_norm = nullptr;
        size_t g_in, g_out, g_gu, g_down;
        std::vector<float> state, hist, k, v;
    };
    std::vector<Layer> layers;
    const float *final_norm, *inv;
    std::vector<float> h, x, in, conv, core, att, o, gu, prod, probs, qh, kvmem;
    Rope rope;
public:
    Qwen35(const fs::path& pack, std::unique_ptr<Projector> p, int ctx) : c(pack) {
        proj = std::move(p);
        const auto& d = c.dims;
        L = d.i("layers"); D = d.i("width"); F = d.i("ffn"); H = d.i("heads"); KV = d.i("kv_heads"); HD = d.i("head_dim");
        ROT = d.i("rotary_dim"); Hk = d.i("lin_k_heads"); Hv = d.i("lin_v_heads"); Dk = d.i("lin_k_dim"); Dv = d.i("lin_v_dim");
        K = d.i("conv_kernel"); eps = d.f("eps"); vocab = d.i("vocab"); eos = d.list("eos"); context = ctx;
        types = d.s("layer_types");
        key_dim = Hk * Dk; value_dim = Hv * Dv; conv_dim = 2 * key_dim + value_dim;
        size_t in_max = 0;
        for (int l = 0; l < L; ++l) {
            Layer y;
            y.full = types.at(l) == 'F';
            y.in_norm = c.take(D); y.post_norm = c.take(D);
            if (!y.full) {
                y.conv_w = c.take(size_t(conv_dim) * K); y.dt_bias = c.take(Hv); y.neg_a = c.take(Hv); y.gnorm = c.take(Dv);
                y.state.resize(size_t(Hv) * Dk * Dv); y.hist.resize(size_t(K) * conv_dim);
                state_bytes += (y.state.size() + y.hist.size()) * 4;
            } else {
                y.q_norm = c.take(HD); y.k_norm = c.take(HD);
                y.k.resize(size_t(ctx) * KV * HD); y.v.resize(y.k.size());
                state_bytes += 2 * y.k.size() * 4;
            }
            char pre[16]; snprintf(pre, sizeof pre, "l%02d", l);
            const std::string s(pre);
            y.g_in = proj->id(s + "_in"); y.g_out = proj->id(s + "_out");
            y.g_gu = proj->id(s + "_gate_up"); y.g_down = proj->id(s + "_down");
            in_max = std::max(in_max, proj->graphs[y.g_in].output);
            const size_t want = y.full ? size_t(H) * 2 * HD + 2 * KV * HD : size_t(conv_dim + value_dim + 2 * Hv);
            if (proj->graphs[y.g_in].output != want) throw std::runtime_error("qwen35 in-proj rows mismatch at " + s);
            layers.push_back(std::move(y));
        }
        final_norm = c.take(D); inv = c.take(ROT / 2); c.finish();
        h.resize(D); x.resize(D); in.resize(in_max); conv.resize(conv_dim); core.resize(std::max(value_dim, H * HD));
        att.resize(H * HD); o.resize(D); gu.resize(2 * F); prod.resize(F); probs.resize(ctx); logits.resize(vocab);
        qh.resize(HD); kvmem.resize(Dv);
    }

    void linear_attn(Layer& y, int pos) {
        // causal depthwise conv over the last K inputs (ring), then SiLU
        float* slot = y.hist.data() + size_t(pos % K) * conv_dim;
        std::copy_n(in.data(), conv_dim, slot);
        const int first = std::max(0, pos - K + 1);
#pragma omp parallel for num_threads(g_threads) if(g_threads > 1) schedule(static)
        for (int ch = 0; ch < conv_dim; ++ch) {
            float s = 0;
            for (int t = first; t <= pos; ++t) s += y.hist[size_t(t % K) * conv_dim + ch] * y.conv_w[size_t(ch) * K + (K - 1 - (pos - t))];
            conv[ch] = silu(s);
        }
        float* q = conv.data(); float* k = q + key_dim; float* v = k + key_dim;
        const float* z = in.data() + conv_dim;
        const float* b = z + value_dim;
        const float* a = b + Hv;
        for (int i = 0; i < Hk; ++i) {
            float* qi = q + i * Dk; float* ki = k + i * Dk;
            const float qn = 1.f / std::sqrt(dotf(qi, qi, Dk) + 1e-6f), kn = 1.f / std::sqrt(dotf(ki, ki, Dk) + 1e-6f);
            const float qs = qn / std::sqrt(float(Dk));
            for (int j = 0; j < Dk; ++j) { qi[j] *= qs; ki[j] *= kn; }
        }
        const int rep = Hv / Hk;
#pragma omp parallel for num_threads(g_threads) if(g_threads > 1)
        for (int hv = 0; hv < Hv; ++hv) {
            float kvmem[512];
            const float* qi = q + (hv / rep) * Dk; const float* ki = k + (hv / rep) * Dk; const float* vi = v + hv * Dv;
            const float beta = sigmoid(b[hv]);
            const float decay = std::exp(y.neg_a[hv] * softplus(a[hv] + y.dt_bias[hv]));
            float* S = y.state.data() + size_t(hv) * Dk * Dv;
            std::fill_n(kvmem, Dv, 0.f);
            for (int r = 0; r < Dk; ++r) {
                float* row = S + size_t(r) * Dv;
                const float kr = ki[r];
#pragma omp simd
                for (int j = 0; j < Dv; ++j) { row[j] *= decay; kvmem[j] += row[j] * kr; }
            }
            for (int j = 0; j < Dv; ++j) kvmem[j] = (vi[j] - kvmem[j]) * beta;  // delta
            float* out = core.data() + hv * Dv;
            std::fill_n(out, Dv, 0.f);
            for (int r = 0; r < Dk; ++r) {
                float* row = S + size_t(r) * Dv;
                const float kr = ki[r], qr = qi[r];
#pragma omp simd
                for (int j = 0; j < Dv; ++j) { row[j] += kr * kvmem[j]; out[j] += row[j] * qr; }
            }
            // gated RMSNorm with z
            rms(out, y.gnorm, out, Dv, eps);
            const float* zi = z + hv * Dv;
            for (int j = 0; j < Dv; ++j) out[j] *= silu(zi[j]);
        }
    }

    void full_attn(Layer& y, int pos) {
        float* k = in.data() + size_t(H) * 2 * HD; float* v = k + KV * HD;
        for (int i = 0; i < KV; ++i) { rms(k + i * HD, y.k_norm, k + i * HD, HD, eps); rope.apply(k + i * HD); }
        std::copy_n(k, KV * HD, y.k.data() + size_t(pos) * KV * HD);
        std::copy_n(v, KV * HD, y.v.data() + size_t(pos) * KV * HD);
        const float scale = 1.f / std::sqrt(float(HD));
#pragma omp parallel for num_threads(g_threads) if(g_threads > 1)
        for (int i = 0; i < H; ++i) {
            float qh[512];
            float* qr = in.data() + size_t(i) * 2 * HD;
            const float* gate = qr + HD;
            rms(qr, y.q_norm, qh, HD, eps);
            rope.apply(qh);
            const int g = i / (H / KV) * HD;
            float* out = core.data() + i * HD;
            attend(qh, y.k.data() + g, y.v.data() + g, KV * HD, HD, context, pos, context, scale, probs_for(thread_id()), out);
            for (int j = 0; j < HD; ++j) out[j] *= sigmoid(gate[j]);
        }
    }

    void prefill_chunk(const int* tokens, int n, int p0, Timing& t) {
        const std::string sfx = "_p" + std::to_string(proj->prefill_seq);
        const size_t IN = in.size(), CORE = core.size();
        std::vector<float> Hs(size_t(n) * D), X(size_t(n) * D), I(size_t(n) * IN), C(size_t(n) * CORE),
            O(size_t(n) * D), GU(size_t(n) * 2 * F), P(size_t(n) * F);
        for (int r = 0; r < n; ++r) c.lookup(tokens[r], Hs.data() + size_t(r) * D, D);
        char pre[16];
        for (int l = 0; l < L; ++l) {
            auto& y = layers[l];
            snprintf(pre, sizeof pre, "l%02d", l);
            const std::string b(pre);
            const size_t gi = proj->id(b + "_in" + sfx), go = proj->id(b + "_out" + sfx);
            const size_t in_rows = proj->graphs[gi].output, core_rows = proj->graphs[go].input;
            for (int r = 0; r < n; ++r) rms(Hs.data() + size_t(r) * D, y.in_norm, X.data() + size_t(r) * D, D, eps);
            proj->run_batch(gi, X.data(), n, I.data(), t);   // rows packed at stride in_rows
            for (int pos = 0; pos < n; ++pos) {
                std::copy_n(I.data() + size_t(pos) * in_rows, in_rows, in.data());
                rope.set(inv, ROT / 2, p0 + pos);
                if (y.full) full_attn(y, p0 + pos); else linear_attn(y, p0 + pos);
                std::copy_n(core.data(), core_rows, C.data() + size_t(pos) * core_rows);
            }
            proj->run_batch(go, C.data(), n, O.data(), t);
            for (size_t i = 0; i < size_t(n) * D; ++i) Hs[i] += O[i];
            for (int r = 0; r < n; ++r) rms(Hs.data() + size_t(r) * D, y.post_norm, X.data() + size_t(r) * D, D, eps);
            proj->run_batch(proj->id(b + "_gate_up" + sfx), X.data(), n, GU.data(), t);
            for (int r = 0; r < n; ++r)
                for (int i = 0; i < F; ++i)
                    P[size_t(r) * F + i] = silu(GU[size_t(r) * 2 * F + i]) * GU[size_t(r) * 2 * F + F + i];
            proj->run_batch(proj->id(b + "_down" + sfx), P.data(), n, O.data(), t);
            for (size_t i = 0; i < size_t(n) * D; ++i) Hs[i] += O[i];
        }
        std::copy_n(Hs.data() + size_t(n - 1) * D, D, h.data());
    }

    bool prefill(const int* tokens, int n, Timing& t) override {
        const int S = proj->prefill_seq;
        if (!S || !proj->has("l00_in_p" + std::to_string(S))) return false;
        for (auto& y : layers) { std::fill(y.state.begin(), y.state.end(), 0.f); std::fill(y.hist.begin(), y.hist.end(), 0.f); }
        const int saved = g_threads;
        g_threads = prefill_threads;
        for (int p0 = 0; p0 < n; p0 += S) prefill_chunk(tokens + p0, std::min(S, n - p0), p0, t);
        g_threads = saved;
        rms(h.data(), final_norm, x.data(), D, eps);
        proj->head(x, logits, t);
        return true;
    }

    void forward(int token, int pos, bool predict, Timing& t) override {
        if (pos >= context) throw std::out_of_range("context");
        if (pos == 0) for (auto& y : layers) { std::fill(y.state.begin(), y.state.end(), 0.f); std::fill(y.hist.begin(), y.hist.end(), 0.f); }
        c.lookup(token, h.data(), D);
        rope.set(inv, ROT / 2, pos);
        for (auto& y : layers) {
            rms(h.data(), y.in_norm, x.data(), D, eps);
            auto in_span = std::span(in).first(proj->graphs[y.g_in].output);
            proj->run(y.g_in, x, in_span, t);
            if (y.full) full_attn(y, pos); else linear_attn(y, pos);
            proj->run(y.g_out, std::span(core).first(proj->graphs[y.g_out].input), o, t);
            for (int i = 0; i < D; ++i) h[i] += o[i];
            rms(h.data(), y.post_norm, x.data(), D, eps);
            proj->run(y.g_gu, x, gu, t);
            for (int i = 0; i < F; ++i) prod[i] = silu(gu[i]) * gu[F + i];
            proj->run(y.g_down, prod, o, t);
            for (int i = 0; i < D; ++i) h[i] += o[i];
        }
        if (!predict) return;
        rms(h.data(), final_norm, x.data(), D, eps);
        proj->head(x, logits, t);
    }
};

// Gemma-4 text decoder: per-layer embeddings, sliding/global attention, KV sharing, GeGLU.
class Gemma4 final : public Decoder {
    Common c;
    std::unique_ptr<Mapped<uint16_t>> ple;
    int L, D, F, H, KV, HD, GHD, GKV, P, W;
    float eps, embed_scale, ple_scale;
    std::string types;
    std::vector<int> source;
    struct Layer {
        bool full, shared;
        int hd, kvh, slots, src;
        const float *in_norm, *post_attn, *pre_ffn, *post_ffn, *post_ple, *q_norm, *k_norm = nullptr;
        float scalar;
        size_t g_qkv, g_o, g_gu, g_down, g_pg, g_pu;
        std::vector<float> k, v;
    };
    std::vector<Layer> layers;
    const float *ple_norm, *final_norm, *inv_s, *inv_f;
    size_t g_ple;
    std::vector<float> h, x, emb, ple_ctx, ple_in, qkv, att, o, gu, prod, probs, pg, pu;
    Rope rope_s, rope_f;
public:
    Gemma4(const fs::path& pack, std::unique_ptr<Projector> p, int ctx) : c(pack) {
        proj = std::move(p);
        const auto& d = c.dims;
        L = d.i("layers"); D = d.i("width"); F = d.i("ffn"); H = d.i("heads"); KV = d.i("kv_heads"); HD = d.i("head_dim");
        GHD = d.i("global_head_dim"); GKV = d.i("global_kv_heads"); P = d.i("ple_dim"); W = d.i("window");
        eps = d.f("eps"); vocab = d.i("vocab"); eos = d.list("eos"); context = ctx;
        embed_scale = d.f("embed_scale"); ple_scale = d.f("ple_embed_scale");
        types = d.s("layer_types"); source = d.list("kv_source");
        ple = std::make_unique<Mapped<uint16_t>>(pack / "ple.bf16", size_t(vocab) * L * P);
        ple_norm = c.take(P);
        g_ple = proj->id("ple_proj");
        size_t qkv_max = 0, gu_max = 0;
        for (int l = 0; l < L; ++l) {
            Layer y;
            y.full = types.at(l) == 'F';
            y.src = source.at(l);
            y.shared = y.src != l;
            y.hd = y.full ? GHD : HD;
            y.kvh = y.full ? GKV : KV;
            y.slots = y.full ? ctx : std::min(ctx, W);
            y.in_norm = c.take(D); y.post_attn = c.take(D); y.pre_ffn = c.take(D); y.post_ffn = c.take(D); y.post_ple = c.take(D);
            y.q_norm = c.take(y.hd);
            if (!y.shared) {
                y.k_norm = c.take(y.hd);
                y.k.resize(size_t(y.slots) * y.kvh * y.hd); y.v.resize(y.k.size());
                state_bytes += 2 * y.k.size() * 4;
            }
            y.scalar = *c.take(1);
            char pre[16]; snprintf(pre, sizeof pre, "l%02d", l);
            const std::string s(pre);
            y.g_qkv = proj->id(s + "_qkv"); y.g_o = proj->id(s + "_o"); y.g_gu = proj->id(s + "_gate_up");
            y.g_down = proj->id(s + "_down"); y.g_pg = proj->id(s + "_ple_gate"); y.g_pu = proj->id(s + "_ple_up");
            qkv_max = std::max(qkv_max, proj->graphs[y.g_qkv].output);
            gu_max = std::max(gu_max, proj->graphs[y.g_gu].output);
            layers.push_back(std::move(y));
        }
        final_norm = c.take(D); inv_s = c.take(HD / 2); inv_f = c.take(GHD / 2); c.finish();
        h.resize(D); x.resize(D); emb.resize(D); ple_ctx.resize(size_t(L) * P); ple_in.resize(size_t(L) * P);
        qkv.resize(qkv_max); att.resize(size_t(H) * GHD); o.resize(D); gu.resize(gu_max); prod.resize(gu_max / 2);
        probs.resize(ctx); pg.resize(P); pu.resize(D); logits.resize(vocab);
    }
    ~Gemma4() override = default;

    // PLE inputs for one token: ctx row = per_layer_model_projection(emb) (L*P), out = combined per-layer input.
    void ple_combine(int token, float* ctx, float* out) const {
        const float pscale = 1.f / std::sqrt(float(D));
        const uint16_t* prow = ple->data() + size_t(token) * L * P;
        for (int l = 0; l < L; ++l) {
            float* pc = ctx + size_t(l) * P;
            for (int i = 0; i < P; ++i) pc[i] *= pscale;
            rms(pc, ple_norm, pc, P, eps);
            float* pi = out + size_t(l) * P;
            for (int i = 0; i < P; ++i) pi[i] = (pc[i] + bf(prow[size_t(l) * P + i]) * ple_scale) * 0.70710678118654752f;
        }
    }

    // q/k/v post-processing for one position; q is normalized and rotated in place, k/v stored in the cache.
    void qkv_post(Layer& y, float* q, int pos) {
        const Rope& rope = y.full ? rope_f : rope_s;
        const int hd = y.hd;
        for (int i = 0; i < H; ++i) { rms(q + i * hd, y.q_norm, q + i * hd, hd, eps); rope.apply(q + i * hd); }
        if (y.shared) return;
        float* k = q + H * hd; float* v = k + y.kvh * hd;
        for (int i = 0; i < y.kvh; ++i) {
            rms(k + i * hd, y.k_norm, k + i * hd, hd, eps); rope.apply(k + i * hd);
            rms(v + i * hd, nullptr, v + i * hd, hd, eps);
        }
        const size_t slot = size_t(pos % y.slots) * y.kvh * hd;
        std::copy_n(k, y.kvh * hd, y.k.data() + slot);
        std::copy_n(v, y.kvh * hd, y.v.data() + slot);
    }

    void attention(const Layer& y, const float* q, int pos, float* out) {
        const Layer& kvl = layers[y.src];
        const int window = y.full ? context : W, hd = y.hd;
#pragma omp parallel for num_threads(g_threads) if(g_threads > 1)
        for (int i = 0; i < H; ++i) {
            const int g = i / (H / y.kvh) * hd;
            attend(q + i * hd, kvl.k.data() + g, kvl.v.data() + g, y.kvh * hd, hd, kvl.slots, pos, window, 1.f,
                   probs_for(thread_id()), out + i * hd);
        }
    }

    void decode_layer(int l, int pos, Timing& t) {
        auto& y = layers[l];
        const int hd = y.hd;
        rms(h.data(), y.in_norm, x.data(), D, eps);
        proj->run(y.g_qkv, x, std::span(qkv).first(proj->graphs[y.g_qkv].output), t);
        qkv_post(y, qkv.data(), pos);
        attention(y, qkv.data(), pos, att.data());
        proj->run(y.g_o, std::span(att).first(size_t(H) * hd), o, t);
        rms(o.data(), y.post_attn, o.data(), D, eps);
        for (int i = 0; i < D; ++i) h[i] += o[i];
        rms(h.data(), y.pre_ffn, x.data(), D, eps);
        const int ff = int(proj->graphs[y.g_gu].output / 2);
        proj->run(y.g_gu, x, std::span(gu).first(2 * ff), t);
        for (int i = 0; i < ff; ++i) prod[i] = gelu_tanh(gu[i]) * gu[ff + i];
        proj->run(y.g_down, std::span(prod).first(ff), o, t);
        rms(o.data(), y.post_ffn, o.data(), D, eps);
        for (int i = 0; i < D; ++i) h[i] += o[i];
        proj->run(y.g_pg, h, pg, t);
        const float* pin = ple_in.data() + size_t(l) * P;
        for (int i = 0; i < P; ++i) pg[i] = gelu_tanh(pg[i]) * pin[i];
        proj->run(y.g_pu, pg, pu, t);
        rms(pu.data(), y.post_ple, pu.data(), D, eps);
        for (int i = 0; i < D; ++i) h[i] = (h[i] + pu[i]) * y.scalar;
    }

    void forward(int token, int pos, bool predict, Timing& t) override {
        if (pos >= context) throw std::out_of_range("context");
        c.lookup(token, emb.data(), D, embed_scale);
        proj->run(g_ple, emb, ple_ctx, t);
        ple_combine(token, ple_ctx.data(), ple_in.data());
        h = emb;
        rope_s.set(inv_s, HD / 2, pos);
        rope_f.set(inv_f, GHD / 2, pos);
        for (int l = 0; l < L; ++l) decode_layer(l, pos, t);
        if (!predict) return;
        rms(h.data(), final_norm, x.data(), D, eps);
        proj->head(x, logits, t);  // final softcap is monotonic; applied by the accuracy script, not needed for argmax
    }

    // Batched prompt prefill: layers before KV sharing run all n tokens through S-token graphs (they fill the KV
    // caches); the KV-shared layers only matter for the last prompt token and run once with the decode graphs.
    void prefill_chunk(const int* tokens, int n, int p0, Timing& t) {
        const std::string sfx = "_p" + std::to_string(proj->prefill_seq);
        int split = 0;
        while (split < L && !layers[split].shared) ++split;
        size_t qkv_max = 0;
        for (int l = 0; l < split; ++l) qkv_max = std::max(qkv_max, proj->graphs[layers[l].g_qkv].output);
        const size_t LP = size_t(L) * P;
        std::vector<float> E(size_t(n) * D), PC(size_t(n) * LP), PI(size_t(n) * LP), X(size_t(n) * D),
            Q(size_t(n) * qkv_max), A(size_t(n) * H * GHD), O(size_t(n) * D), GU(size_t(n) * gu.size()),
            PR(size_t(n) * prod.size()), PG(size_t(n) * P), PU(size_t(n) * D);
        for (int r = 0; r < n; ++r) c.lookup(tokens[r], E.data() + size_t(r) * D, D, embed_scale);
        proj->run_batch(proj->id("ple_proj" + sfx), E.data(), n, PC.data(), t);
        for (int r = 0; r < n; ++r) ple_combine(tokens[r], PC.data() + r * LP, PI.data() + r * LP);
        std::vector<float>& Hs = E;
        char pre[16];
        for (int l = 0; l < split; ++l) {
            auto& y = layers[l];
            snprintf(pre, sizeof pre, "l%02d", l);
            const std::string b(pre);
            const size_t gq = proj->id(b + "_qkv" + sfx), gg = proj->id(b + "_gate_up" + sfx);
            const size_t QW = proj->graphs[gq].output, FF = proj->graphs[gg].output / 2, AW = size_t(H) * y.hd;
            for (int r = 0; r < n; ++r) rms(Hs.data() + size_t(r) * D, y.in_norm, X.data() + size_t(r) * D, D, eps);
            proj->run_batch(gq, X.data(), n, Q.data(), t);
            for (int pos = 0; pos < n; ++pos) {
                rope_s.set(inv_s, HD / 2, p0 + pos);
                rope_f.set(inv_f, GHD / 2, p0 + pos);
                float* q = Q.data() + size_t(pos) * QW;
                qkv_post(y, q, p0 + pos);
                attention(y, q, p0 + pos, A.data() + size_t(pos) * AW);
            }
            proj->run_batch(proj->id(b + "_o" + sfx), A.data(), n, O.data(), t);
            for (int r = 0; r < n; ++r) {
                float* o_r = O.data() + size_t(r) * D;
                rms(o_r, y.post_attn, o_r, D, eps);
                for (int i = 0; i < D; ++i) Hs[size_t(r) * D + i] += o_r[i];
                rms(Hs.data() + size_t(r) * D, y.pre_ffn, X.data() + size_t(r) * D, D, eps);
            }
            proj->run_batch(gg, X.data(), n, GU.data(), t);
            for (int r = 0; r < n; ++r)
                for (size_t i = 0; i < FF; ++i)
                    PR[r * FF + i] = gelu_tanh(GU[r * 2 * FF + i]) * GU[r * 2 * FF + FF + i];
            proj->run_batch(proj->id(b + "_down" + sfx), PR.data(), n, O.data(), t);
            for (int r = 0; r < n; ++r) {
                float* o_r = O.data() + size_t(r) * D;
                rms(o_r, y.post_ffn, o_r, D, eps);
                for (int i = 0; i < D; ++i) Hs[size_t(r) * D + i] += o_r[i];
            }
            proj->run_batch(proj->id(b + "_ple_gate" + sfx), Hs.data(), n, PG.data(), t);
            for (int r = 0; r < n; ++r) {
                const float* pin = PI.data() + r * LP + size_t(l) * P;
                for (int i = 0; i < P; ++i) PG[size_t(r) * P + i] = gelu_tanh(PG[size_t(r) * P + i]) * pin[i];
            }
            proj->run_batch(proj->id(b + "_ple_up" + sfx), PG.data(), n, PU.data(), t);
            for (int r = 0; r < n; ++r) {
                float* pu_r = PU.data() + size_t(r) * D;
                rms(pu_r, y.post_ple, pu_r, D, eps);
                for (int i = 0; i < D; ++i) Hs[size_t(r) * D + i] = (Hs[size_t(r) * D + i] + pu_r[i]) * y.scalar;
            }
        }
        std::copy_n(Hs.data() + size_t(n - 1) * D, D, h.data());
        std::copy_n(PI.data() + size_t(n - 1) * LP, LP, ple_in.data());
    }

    bool prefill(const int* tokens, int n, Timing& t) override {
        const int S = proj->prefill_seq;
        if (!S || !proj->has("ple_proj_p" + std::to_string(S))) return false;
        const int saved = g_threads;
        g_threads = prefill_threads;
        for (int p0 = 0; p0 < n; p0 += S) prefill_chunk(tokens + p0, std::min(S, n - p0), p0, t);
        g_threads = saved;
        int split = 0;
        while (split < L && !layers[split].shared) ++split;
        rope_s.set(inv_s, HD / 2, n - 1);
        rope_f.set(inv_f, GHD / 2, n - 1);
        for (int l = split; l < L; ++l) decode_layer(l, n - 1, t);
        rms(h.data(), final_norm, x.data(), D, eps);
        proj->head(x, logits, t);
        return true;
    }
};

// ---------------------------------------------------------------- driver
// Rule-7 scorer: each traced row against the full-vocabulary FP32 reference (float16 log-softmax NAME.lp16 and
// exact FP32 argmax NAME.arg), accumulating KL(FP32 || device), top-1 agreement and NLL, without storing logits.
struct RefScore {
    std::ifstream file, arg;
    std::vector<uint16_t> half;
    double kl = 0, nll = 0;
    long rows = 0, top1 = 0;
    float softcap;
    static double f16(uint16_t h) {
        const int e = (h >> 10) & 31, m = h & 1023;
        if (e == 31) return (h & 0x8000) ? -INFINITY : INFINITY;
        const double v = e == 0 ? std::ldexp(double(m), -24) : std::ldexp(double(m | 1024), e - 25);
        return (h & 0x8000) ? -v : v;
    }
    RefScore(const fs::path& lp16, size_t vocab, float cap)
        : file(lp16, std::ios::binary), arg(fs::path(lp16).replace_extension(".arg"), std::ios::binary),
          half(vocab), softcap(cap) {
        if (!file || !arg) throw std::runtime_error("cannot open reference " + lp16.string());
    }
    void score(std::span<const float> raw, int target) {
        int32_t ref_top = -1;
        if (!file.read(reinterpret_cast<char*>(half.data()), half.size() * 2) ||
            !arg.read(reinterpret_cast<char*>(&ref_top), 4))
            throw std::runtime_error("reference shorter than the trace");
        std::vector<double> x(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) x[i] = softcap > 0 ? std::tanh(raw[i] / softcap) * softcap : raw[i];
        const double hi = *std::max_element(x.begin(), x.end());
        double z = 0;
        for (double v : x) z += std::exp(v - hi);
        const double logz = hi + std::log(z);
        double part = 0;
        for (size_t i = 0; i < half.size(); ++i) {
            const double lr = f16(half[i]);
            if (std::isfinite(lr)) part += std::exp(lr) * (lr - (x[i] - logz));
        }
        kl += part;
        top1 += int(std::max_element(x.begin(), x.end()) - x.begin()) == ref_top;
        if (target >= 0) nll -= x[target] - logz;
        ++rows;
    }
};

struct Options {
    fs::path pack, graphs, dense, output, ref;
    std::vector<int> stop;  // --stop ID,ID: replaces the model's EOS list (answer check: the set's stop ids)
    std::vector<fs::path> ids;
    int context = 320, max_new = 128, repeat = 1, threads = 1;
    bool trace = false, continuation_only = false, ignore_eos = false, batch = true, prefill = false, outliers = false;
    dx::Submission submission = dx::Submission::automatic;
    uint32_t spin_us = dx::default_spin_us;
};

const char* usage =
    "dx_open_vlm --pack DIR (--graphs DIR | --fp32 dense.bf16) --output DIR --ids FILE [--ids FILE ...]\n"
    "        [--ctx N] [--max-new N] [--repeat N] [--ignore-eos] [--trace] [--continuation-only]\n"
    "        [--split|--v2|--fast] [--spin-us N] [--no-batch] [--prefill] [--outliers] [--threads N] [--ref DIR]\n";

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--trace") { o.trace = true; continue; }
        if (a == "--continuation-only") { o.continuation_only = true; continue; }
        if (a == "--ignore-eos") { o.ignore_eos = true; continue; }
        if (a == "--no-batch") { o.batch = false; continue; }
        if (a == "--prefill") { o.prefill = true; continue; }
        if (a == "--outliers") { o.outliers = true; continue; }
        if (a == "--fast") { o.submission = dx::Submission::fast; continue; }
        if (a == "--v2") { o.submission = dx::Submission::combined; continue; }
        if (a == "--split") { o.submission = dx::Submission::split; continue; }
        if (++i == argc) throw std::invalid_argument(usage);
        const std::string v = argv[i];
        if (a == "--pack") o.pack = v;
        else if (a == "--graphs") o.graphs = v;
        else if (a == "--fp32") o.dense = v;
        else if (a == "--output") o.output = v;
        else if (a == "--ids") o.ids.emplace_back(v);
        else if (a == "--ctx") o.context = std::stoi(v);
        else if (a == "--max-new") o.max_new = std::stoi(v);
        else if (a == "--repeat") o.repeat = std::stoi(v);
        else if (a == "--threads") o.threads = std::stoi(v);
        else if (a == "--ref") o.ref = v;
        else if (a == "--stop") { std::istringstream ss(v); for (std::string t; std::getline(ss, t, ',');) o.stop.push_back(std::stoi(t)); }
        else if (a == "--spin-us") o.spin_us = uint32_t(std::stoul(v));
        else throw std::invalid_argument("unknown option " + std::string(a) + "\n" + usage);
    }
    if (o.pack.empty() || o.output.empty() || o.ids.empty() || (o.graphs.empty() == o.dense.empty()))
        throw std::invalid_argument(usage);
    return o;
}

std::vector<int> token_line(const std::string& line) {
    std::vector<int> ids;
    std::istringstream s(line);
    for (int t; s >> t;) ids.push_back(t);
    return ids;
}

int argmax(std::span<const float> x) { return int(std::max_element(x.begin(), x.end()) - x.begin()); }

void run_prompt(Decoder& m, const Options& o, const fs::path& ids, int rep) {
    std::ifstream file(ids);
    std::string pl, tl;
    std::getline(file, pl);
    std::getline(file, tl);
    auto prompt = token_line(pl);
    const auto truth = token_line(tl);
    const size_t first = prompt.size();
    if (o.trace) prompt.insert(prompt.end(), truth.begin(), truth.end() - 1);
    if (prompt.size() + (o.trace ? 0 : o.max_new) > size_t(m.context)) throw std::invalid_argument("prompt exceeds --ctx");
    std::string stem = (o.output / ids.stem()).string();
    if (o.repeat > 1) stem += ".r" + std::to_string(rep);
    std::ofstream tokens(stem + ".tokens"), csv(stem + ".csv");
    std::ofstream trace;
    std::unique_ptr<RefScore> ref;
    if (o.trace && !o.ref.empty()) ref = std::make_unique<RefScore>(o.ref / (ids.stem().string() + ".lp16"),
                                                                    m.logits.size(), m.softcap);
    else if (o.trace) trace.open(stem + ".logits.f32", std::ios::binary);
    csv << "pos,stage,wall_ms,npu_ms,runtime_ms,host_ms,prediction,head_ms,head_npu_sum_ms\n" << std::fixed << std::setprecision(4);
    auto step = [&](int tok, int pos, bool predict, const char* stage) {
        Timing t;
        const auto start = Clock::now();
        m.forward(tok, pos, predict, t);
        const int next = predict ? argmax(m.logits) : -1;
        t.wall = ms_since(start);
        csv << pos << ',' << stage << ',' << t.wall << ',' << t.device << ',' << t.runtime << ',' << (t.wall - t.runtime)
            << ',' << next << ',' << t.head_wall << ',' << t.head_device << '\n';
        if (o.trace && predict) {
            if (ref) ref->score(m.logits, size_t(pos) + 1 < prompt.size() ? prompt[pos + 1] : truth.back());
            else trace.write(reinterpret_cast<const char*>(m.logits.data()), m.logits.size() * 4);
        }
        return next;
    };
    int next = -1;
    size_t begin = 0;
    if (o.prefill && (!o.trace || o.continuation_only)) {
        // Batched prompt prefill (positions 0..first-1), logits for the first generated token.
        Timing t;
        const auto start = Clock::now();
        if (m.prefill(prompt.data(), int(first), t)) {
            next = argmax(m.logits);
            t.wall = ms_since(start);
            csv << (first - 1) << ",prefill_batch," << t.wall << ',' << t.device << ',' << t.runtime << ','
                << (t.wall - t.runtime) << ',' << next << ',' << t.head_wall << ',' << t.head_device << '\n';
            if (o.trace) trace.write(reinterpret_cast<const char*>(m.logits.data()), m.logits.size() * 4);
            begin = first;
        }
    }
    for (size_t i = begin; i < prompt.size(); ++i) {
        const char* stage = i + 1 < first ? "prefill" : i + 1 == first ? "first" : "decode";
        const bool predict = (o.trace && !o.continuation_only) || i + 1 >= first;
        next = step(prompt[i], int(i), predict, stage);
    }
    if (!o.trace) {
        for (int i = 0; i < o.max_new; ++i) {
            tokens << next << '\n';
            if ((!o.ignore_eos && m.stop(next)) || i + 1 == o.max_new) break;
            next = step(next, int(prompt.size()) + i, true, "decode");
        }
    }
    if (ref) {
        std::ofstream st(stem + ".stats");
        st << std::setprecision(12) << "{\"rows\": " << ref->rows << ", \"kl_sum\": " << ref->kl << ", \"top1\": "
           << ref->top1 << ", \"nll_sum\": " << ref->nll << "}\n";
    }
    std::cout << "done=" << ids.stem().string() << " rep=" << rep << " prompt_tokens=" << first << std::endl;
}
} // namespace

int main(int argc, char** argv) try {
    const auto o = parse(argc, argv);
    fs::create_directories(o.output);
    const auto start = Clock::now();
    const Dims dims(o.pack / "dims.txt");
    const std::string kind = dims.s("kind");
    // Embedding is mapped twice (decoder + projector head in fp32 mode); both are read-only mmaps.
    Mapped<uint16_t> emb(o.pack / "embed.bf16", size_t(dims.i("vocab")) * dims.i("width"));
    auto p = std::make_unique<Projector>(o.pack, o.graphs, o.dense, emb.data(), dims.i("width"), o.submission,
                                         o.spin_us, o.batch, o.prefill, o.outliers);
    std::unique_ptr<Decoder> m;
    if (kind == "qwen3") m = std::make_unique<Qwen3>(o.pack, std::move(p), o.context);
    else if (kind == "qwen35") m = std::make_unique<Qwen35>(o.pack, std::move(p), o.context);
    else if (kind == "gemma4") m = std::make_unique<Gemma4>(o.pack, std::move(p), o.context);
    else throw std::runtime_error("unknown model kind " + kind);
    m->prefill_threads = std::max(1, o.threads);
    if (dims.kv.count("softcap")) m->softcap = dims.f("softcap");
    if (!o.stop.empty()) m->eos = o.stop;
    m->probs_mt.assign(size_t(std::max(1, o.threads)) * o.context, 0.f);
    const auto r = m->proj->residency();
    std::cout << std::fixed << std::setprecision(3) << "kind=" << kind << " load_ms=" << ms_since(start)
              << " graphs=" << m->proj->graphs.size() << " device_bytes=" << r.device_bytes
              << " pinned_buffers=" << r.pinned_buffers << '/' << r.dma_buffers << " mapped_bytes=" << r.mapped_bytes
              << " batch_head=" << m->proj->batch_head << " batch_capacity=" << r.batch_capacity
              << " ctx=" << o.context << " host_state_bytes=" << m->state_bytes
              << " outlier_graphs=" << m->proj->outlier_graphs << std::endl;
    for (int rep = 0; rep < o.repeat; ++rep)
        for (const auto& ids : o.ids) run_prompt(*m, o, ids, rep);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "dx_open_vlm: " << e.what() << '\n';
    return 1;
}
