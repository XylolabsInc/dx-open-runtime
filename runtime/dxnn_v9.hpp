// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dx {
static_assert(sizeof(float) == 4);
namespace v9 {
inline void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("DXNN v9: " + what);
}

// The supported compiler schema uses unsigned integers and plain strings.
// Reject other scalar encodings instead of guessing their meaning.
struct Json {
    enum Kind { object, array, string, number, boolean, null } kind = null;
    std::map<std::string, Json> fields;
    std::vector<Json> items;
    std::string value;

    const Json& operator[](const std::string& key) const {
        auto it = fields.find(key);
        if (it == fields.end()) throw std::runtime_error("DXNN v9: missing " + key);
        return it->second;
    }
    const auto& list() const {
        require(kind == array, "expected array");
        return items;
    }
    const std::string& str() const {
        require(kind == string, "expected string");
        return value;
    }
    uint32_t u32() const {
        uint32_t n{};
        require(kind == number && std::from_chars(value.data(), value.data() + value.size(), n)
                                      .ec == std::errc{}, "expected uint32");
        return n;
    }
};

class Parser {
    std::string_view s;
    void space() { s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \r\n\t"))); }
    bool take(std::string_view token) {
        space();
        if (!s.starts_with(token)) return false;
        s.remove_prefix(token.size());
        return true;
    }
    std::string quoted() {
        require(take("\""), "expected quoted string");
        auto n = s.find_first_of("\"\\");
        require(n != s.npos && s[n] == '"' &&
                std::none_of(s.begin(), s.begin() + n, [](unsigned char c) { return c < 32; }), "invalid or escaped string");
        std::string result(s.substr(0, n));
        s.remove_prefix(n + 1);
        return result;
    }
    Json parse(unsigned depth) {
        require(depth < 48, "JSON nesting limit");
        Json j;
        if (take("{")) {
            j.kind = Json::object;
            if (take("}")) return j;
            do {
                auto key = quoted();
                require(take(":"), "expected colon");
                require(j.fields.emplace(key, parse(depth + 1)).second, "duplicate key");
            } while (take(","));
            require(take("}"), "expected object end");
        } else if (take("[")) {
            j.kind = Json::array;
            if (take("]")) return j;
            do { j.items.push_back(parse(depth + 1)); } while (take(","));
            require(take("]"), "expected array end");
        } else if (s.starts_with('"')) {
            j.kind = Json::string;
            j.value = quoted();
        } else if (take("true") || take("false")) {
            j.kind = Json::boolean;
        } else if (!take("null")) {
            const auto n = std::min(s.size(), s.find_first_not_of("0123456789"));
            require(n > 0 && (n == 1 || s.front() != '0'), "unsupported JSON scalar");
            j.kind = Json::number;
            j.value = s.substr(0, n);
            s.remove_prefix(n);
        }
        return j;
    }
public:
    explicit Parser(std::string_view text) : s(text) {}
    Json read() {
        Json j = parse(0);
        space();
        require(s.empty(), "trailing JSON data");
        return j;
    }
};

inline uint32_t crc32(std::string_view s) {
    uint32_t crc = ~0u;
    for (unsigned char c : s) {
        crc ^= c;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    return ~crc;
}

struct Blob { uint64_t offset; uint32_t size; };

class Container {
    std::ifstream file;
    uint64_t base = 0, length = 0;
    std::string text(Blob b) {
        require(b.size > 0 && b.size <= (4u << 20), "metadata size");
        std::string s(b.size, '\0');
        read(b, s.data());
        return s;
    }
public:
    explicit Container(const std::filesystem::path& path) : file(path, std::ios::binary) {
        require(file.good(), "cannot open " + path.string());
        file.exceptions(std::ios::failbit | std::ios::badbit);
    }
    void read(Blob b, void* dst) {
        file.seekg(b.offset);
        file.read(static_cast<char*>(dst), b.size);
    }
    Json header() {
        static_assert(std::endian::native == std::endian::little);
        std::array<uint32_t, 8> prefix{};
        read({0, 32}, prefix.data());
        require(std::memcmp(prefix.data(), "DXNN", 4) == 0 && prefix[1] == 9 &&
                prefix[3] == 0, "invalid preamble");
        auto raw = text({32, prefix[2]});
        require(crc32(raw) == prefix[4], "header CRC mismatch");
        auto j = Parser(raw).read();
        base = j["payload_offset"].u32();
        length = j["payload_size"].u32();
        file.seekg(0, std::ios::end);
        require(j["version"].u32() == 9 && j["schema_version"].u32() == 1 &&
                base == 32 + raw.size() && base + length == uint64_t(file.tellg()),
                "invalid version or payload extent");
        require(j["hw_config"]["chip_version"].str() == "M1A" &&
                j["hw_config"]["mac"].u32() == 4, "expected M1A 4K");
        return j;
    }
    Blob section(const Json& j, const char* type) const {
        uint64_t offset = j["offset"].u32();
        auto size = j["size"].u32();
        require(j["type"].str() == type && size && offset + size <= length, "bad section");
        return {base + offset, size};
    }
    Json metadata(const Json& j) { return Parser(text(section(j, "str"))).read(); }
};
} // namespace v9

struct Tensor {
    std::string name;
    std::vector<uint32_t> shape;
    uint32_t offset, bytes;
    size_t batch, rows, channels, stride;
    bool transpose;

    size_t elements() const { return batch * rows * channels; }

    // Offsets and sizes in the memory map are bytes. Strides are FP32 elements.
    template<bool Pack, class Raw, class Encoded>
    void convert(std::span<Raw> raw, std::span<Encoded> dma) const {
        if (raw.size() != elements() || dma.size_bytes() < uint64_t(offset) + bytes)
            throw std::invalid_argument("tensor size mismatch: " + name);
        auto* data = dma.data() + offset / sizeof(float);
        for (size_t n = 0; n < batch; ++n) {
            auto* plane = raw.data() + n * rows * channels;
            for (size_t r = 0; r < rows; ++r) {
                auto* row = data + (n * rows + r) * stride;
                if (transpose) {
                    for (size_t c = 0; c < channels; ++c) {
                        if constexpr (Pack) row[c] = plane[c * rows + r];
                        else plane[c * rows + r] = row[c];
                    }
                } else {
                    if constexpr (Pack) std::copy_n(plane + r * channels, channels, row);
                    else std::copy_n(row, channels, plane + r * channels);
                }
                if constexpr (Pack) std::fill(row + channels, row + stride, 0.f);
            }
        }
    }
    void pack(std::span<const float> raw, std::span<float> dma) const {
        convert<true>(raw, dma);
    }
    void unpack(std::span<const float> dma, std::span<float> raw) const {
        convert<false>(raw, dma);
    }
};

struct Model {
    v9::Blob rmap, weight;
    uint32_t commands, input_bytes, output_bytes, output_arena;
    std::vector<Tensor> inputs, outputs;
};

namespace v9 {
inline Tensor tensor(const Json& j, const std::string& region, uint32_t limit) {
    Tensor t{};
    t.name = j["name"].str();
    require(!t.name.empty() && t.name.find_first_not_of(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") == std::string::npos,
        "unsupported tensor name");
    require(j["dtype"].str() == "FLOAT32" && j["dtype_encoded"].str() == "FLOAT32" &&
            j["align_unit"].u32() == 64 && j["layout"].str() == "ALIGNED" &&
            j["scale"].kind == Json::null && j["bias"].kind == Json::null, "encoding " + t.name);
    const auto& mem = j["memory"];
    t.offset = mem["offset"].u32();
    t.bytes = mem["size"].u32();
    require(mem["name"].str() == region && mem["type"].str() == "DRAM" &&
            t.offset % 64 == 0 && uint64_t(t.offset) + t.bytes <= limit, "extent " + t.name);
    for (auto& dim : j["shape"].list()) t.shape.push_back(dim.u32());
    require(!t.shape.empty(), "empty shape");
    t.transpose = j["transpose"].kind != Json::null;
    auto encoded = t.shape;
    if (t.transpose) {
        require(j["transpose"].str() == "CHANNEL_FIRST_TO_LAST" && encoded.size() >= 3,
                "transpose " + t.name);
        std::rotate(encoded.begin() + 1, encoded.begin() + 2, encoded.end());
    }
    const auto& declared = j["shape_encoded"].list();
    require(declared.size() == encoded.size(), "encoded rank");
    t.batch = encoded.size() > 1 ? encoded.front() : 1;
    t.channels = encoded.back();
    t.stride = (t.channels + 63) / 64 * 64;
    size_t size = t.stride * sizeof(float);
    for (size_t i = 0; i < encoded.size(); ++i) {
        require(encoded[i] && declared[i].u32() == encoded[i], "encoded shape");
        if (i + 1 < encoded.size()) {
            require(size <= t.bytes / encoded[i], "oversize tensor");
            size *= encoded[i];
        }
    }
    require(size == t.bytes, "stride " + t.name);
    t.rows = size / sizeof(float) / t.batch / t.stride;
    return t;
}

inline Model parse(Container& file) {
    const auto header = file.header();
    const auto& data = header["data"];
    const auto graph = file.metadata(data["graph_info"]);
    const auto& nodes = graph["graphs"].list();
    const auto& order = graph["toposort_order"].list();
    require(nodes.size() == 1 && order.size() == 1 && nodes[0]["device"].str() == "NPU" &&
            nodes[0]["name"].str() == order[0].str(), "expected one NPU graph");
    const auto& compiled = data["compiled_data"]["M1A_4K"][order[0].str()];
    const auto info = file.metadata(compiled["rmap_info"]);
    require(info["name"].str() == order[0].str() && info["version"]["npu"].str() == "M1A_4K",
            "incompatible rmap");
    Model m{};
    m.rmap = file.section(compiled["rmap"], "bytes");
    m.weight = file.section(compiled["weight"], "bytes");
    m.commands = info["counts"]["cmd"].u32();
    require(m.commands && uint64_t(m.commands) * 960 == m.rmap.size, "command count");
    std::map<std::string, uint32_t> sizes;
    for (const auto& mem : info["memory"].list()) {
        require(mem["type"].str() == "DRAM" && !mem["offset"].u32() &&
                sizes.emplace(mem["name"].str(), mem["size"].u32()).second, "memory map");
    }
    require(sizes.size() == 5 && sizes.at("RMAP") == m.rmap.size &&
            sizes.at("WEIGHT") == m.weight.size && sizes.at("TEMP") == 0, "memory regions");
    m.input_bytes = sizes.at("INPUT");
    m.output_arena = sizes.at("OUTPUT");
    require(m.input_bytes % 64 == 0 && m.output_arena % 64 == 0, "arena alignment");
    auto tensors = [&](const char* key, const char* region, uint32_t limit) {
        std::vector<Tensor> result;
        const auto& names = graph[key].list();
        for (const auto& j : info[key].list()) {
            auto t = tensor(j, region, limit);
            require(std::count_if(names.begin(), names.end(), [&](auto& n) {
                return n.str() == t.name;
            }) == 1, "graph tensor " + t.name);
            for (const auto& prev : result)
                require(prev.name != t.name && (prev.offset + prev.bytes <= t.offset ||
                        t.offset + t.bytes <= prev.offset), "duplicate or overlapping tensor");
            result.push_back(std::move(t));
        }
        require(!result.empty() && result.size() == names.size(), "graph tensor count");
        return result;
    };
    m.inputs = tensors("inputs", "INPUT", m.input_bytes);
    m.outputs = tensors("outputs", "OUTPUT", m.output_arena);
    for (const auto& t : m.outputs) m.output_bytes = std::max(m.output_bytes, t.offset + t.bytes);
    return m;
}
} // namespace v9
} // namespace dx
