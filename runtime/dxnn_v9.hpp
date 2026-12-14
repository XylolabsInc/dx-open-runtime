// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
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
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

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

enum class DType { f32, u8 };

struct Tensor {
    std::string name;
    std::vector<uint32_t> shape;
    uint32_t offset, bytes;
    size_t batch, rows, channels, stride;
    DType dtype;
    bool transpose;

    size_t elements() const { return batch * rows * channels; }
    size_t element_bytes() const { return dtype == DType::f32 ? sizeof(float) : 1; }
    size_t logical_bytes() const { return elements() * element_bytes(); }

    void pack(std::span<const std::byte> raw, std::span<std::byte> dma) const {
        convert<true>(raw, dma);
    }
    void unpack(std::span<const std::byte> dma, std::span<std::byte> raw) const {
        convert<false>(raw, dma);
    }
    void pack(std::span<const float> raw, std::span<float> dma) const {
        pack(std::as_bytes(raw), std::as_writable_bytes(dma));
    }
    void unpack(std::span<const float> dma, std::span<float> raw) const {
        unpack(std::as_bytes(dma), std::as_writable_bytes(raw));
    }

private:
    template<bool Pack, class Raw, class Encoded>
    void convert(std::span<Raw> raw, std::span<Encoded> dma) const {
        if (raw.size() != logical_bytes() || dma.size() < uint64_t(offset) + bytes)
            throw std::invalid_argument("tensor size mismatch: " + name);
        const auto width = channels * element_bytes();
        if ((!transpose || rows == 1) && stride == width) {
            if constexpr (Pack) std::memcpy(dma.data() + offset, raw.data(), bytes);
            else std::memcpy(raw.data(), dma.data() + offset, bytes);
            return;
        }
        for (size_t n = 0; n < batch; ++n) {
            auto* plane = raw.data() + n * rows * width;
#if defined(__SSE2__)
            // Four adjacent rows and channels form a reversible 4x4 transpose.
            // Group channels into tiles to keep the output working set small.
            if (transpose && rows % 4 == 0 && channels % 4 == 0) {
                auto* encoded = dma.data() + offset + n * rows * stride;
                for (size_t start = 0; start < channels; start += 16) {
                    for (size_t r = 0; r < rows; r += 4) {
                        for (size_t c = start; c < std::min(start + 16, channels); c += 4) {
                            auto* a = plane + (c * rows + r) * sizeof(float);
                            auto* b = encoded + r * stride + c * sizeof(float);
                            __m128 v[4];
                            for (size_t k = 0; k < 4; ++k) {
                                if constexpr (Pack) std::memcpy(&v[k], a + k * rows * sizeof(float), 16);
                                else std::memcpy(&v[k], b + k * stride, 16);
                            }
                            _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]);
                            for (size_t k = 0; k < 4; ++k) {
                                if constexpr (Pack) std::memcpy(b + k * stride, &v[k], 16);
                                else std::memcpy(a + k * rows * sizeof(float), &v[k], 16);
                            }
                        }
                        if constexpr (Pack) {
                            if (start + 16 >= channels && width < stride)
                                for (size_t k = 0; k < 4; ++k)
                                    std::memset(encoded + (r + k) * stride + width, 0, stride - width);
                        }
                    }
                }
                continue;
            }
#endif
            for (size_t r = 0; r < rows; ++r) {
                auto* row = dma.data() + offset + (n * rows + r) * stride;
                if (transpose && rows > 1) {
                    // Only float tensors have a channel transpose.
                    for (size_t c = 0; c < channels; ++c) {
                        auto* raw_element = plane + (c * rows + r) * sizeof(float);
                        auto* encoded_element = row + c * sizeof(float);
                        if constexpr (Pack) std::memcpy(encoded_element, raw_element, sizeof(float));
                        else std::memcpy(raw_element, encoded_element, sizeof(float));
                    }
                } else {
                    if constexpr (Pack) std::memcpy(row, plane + r * width, width);
                    else std::memcpy(plane + r * width, row, width);
                }
                if constexpr (Pack) std::memset(row + width, 0, stride - width);
            }
        }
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
    const auto& type = j["dtype"].str();
    const auto& layout = j["layout"].str();
    const bool image = region == "INPUT" && type == "UINT8" && layout == "PRE_IM2COL";
    require((image || (type == "FLOAT32" && layout == "ALIGNED")) &&
            type == j["dtype_encoded"].str() && j["align_unit"].u32() == 64 &&
            j["scale"].kind == Json::null && j["bias"].kind == Json::null, "encoding " + t.name);
    t.dtype = image ? DType::u8 : DType::f32;
    const auto& mem = j["memory"];
    t.offset = mem["offset"].u32();
    t.bytes = mem["size"].u32();
    require(mem["name"].str() == region && mem["type"].str() == "DRAM" &&
            t.offset % 64 == 0 && uint64_t(t.offset) + t.bytes <= limit, "extent " + t.name);
    for (auto& dim : j["shape"].list()) {
        require(dim.u32() != 0, "zero tensor dimension");
        t.shape.push_back(dim.u32());
    }
    require(!t.shape.empty() && t.shape.size() <= 8, "tensor rank");
    t.transpose = j["transpose"].kind != Json::null;
    auto encoded = t.shape;
    if (t.transpose) {
        const auto& transform = j["transpose"].str();
        require(!image && (transform == "CHANNEL_FIRST_TO_LAST" ||
                           (region == "OUTPUT" && transform == "CHANNEL_LAST_TO_FIRST")) &&
                encoded.size() >= 3, "transpose " + t.name);
        std::rotate(encoded.begin() + 1, encoded.begin() + 2, encoded.end());
    }
    const auto& declared = j["shape_encoded"].list();
    require(declared.size() == encoded.size(), "encoded rank");
    for (size_t i = 0; i < encoded.size(); ++i)
        require(declared[i].u32() == encoded[i], "encoded shape");
    const auto align = [](size_t size) { return (size + 63) / 64 * 64; };
    t.batch = encoded.size() > 1 ? encoded.front() : 1;
    if (image) {
        require(encoded.size() == 4 && encoded[3] == 3, "expected a packed RGB image");
        t.channels = size_t(encoded[2]) * encoded[3];
        t.stride = align(t.channels);
        require(t.stride <= t.bytes / encoded[1] / t.batch, "oversize image");
        t.rows = encoded[1];
    } else {
        t.channels = encoded.back();
        t.stride = align(t.channels) * sizeof(float);
        t.rows = 1;
        for (size_t i = 1; i + 1 < encoded.size(); ++i) {
            require(t.rows <= t.bytes / encoded[i], "oversize tensor");
            t.rows *= encoded[i];
        }
    }
    require(t.stride <= t.bytes / t.batch / t.rows &&
            t.stride * t.batch * t.rows == t.bytes, "stride " + t.name);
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
