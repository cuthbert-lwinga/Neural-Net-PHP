#include "neuralnet/format.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace nn {

namespace {

constexpr char kMagic[4] = {'N', 'N', 'P', 'F'};
constexpr char kLegacyMagic[4] = {'G', 'L', 'N', 'N'};   // files written before the rename
constexpr size_t kAlign = 64;
constexpr size_t kPreamble = 16;                       // magic(4) + version(4) + header_len(8)
constexpr uint64_t kMaxHeader = 64ull << 20;           // 64 MB of JSON is already absurd

bool host_is_little_endian() {
    const uint16_t x = 1;
    unsigned char b;
    std::memcpy(&b, &x, 1);
    return b == 1;
}

size_t align_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

void put_u32(std::string& out, uint32_t v) { for (int i = 0; i < 4; ++i) out += static_cast<char>((v >> (8 * i)) & 0xFF); }
void put_u64(std::string& out, uint64_t v) { for (int i = 0; i < 8; ++i) out += static_cast<char>((v >> (8 * i)) & 0xFF); }

uint32_t get_u32(const unsigned char* p) { uint32_t v = 0; for (int i = 3; i >= 0; --i) v = (v << 8) | p[i]; return v; }
uint64_t get_u64(const unsigned char* p) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | p[i]; return v; }

[[noreturn]] void bad(const std::string& path, const std::string& why) {
    throw std::runtime_error("nnp: " + path + ": " + why);
}

}  // namespace

const Tensor& TensorFile::tensor(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("nnp: file has no tensor \"" + name + "\"");
    return it->second;
}

uint32_t crc32(const void* data, size_t size, uint32_t crc) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const unsigned char*>(data);
    crc = ~crc;
    for (size_t i = 0; i < size; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

void write_tensor_file(const std::string& path, const json::Value& header_in,
                       const std::vector<std::pair<std::string, const Tensor*>>& tensors) {
    if (!host_is_little_endian()) throw std::runtime_error("nnp: big-endian hosts are not supported");
    for (const char* key : {"tensors", "blob_size", "blob_crc32"})
        if (header_in.contains(key)) throw std::invalid_argument(std::string("nnp: header key \"") + key + "\" is reserved");

    // Lay out the blob: each tensor starts on a 64-byte boundary.
    json::Value table = json::Value::object();
    std::string blob;
    for (const auto& [name, t] : tensors) {
        if (name.empty()) throw std::invalid_argument("nnp: empty tensor name");
        if (table.contains(name)) throw std::invalid_argument("nnp: duplicate tensor name \"" + name + "\"");
        blob.resize(align_up(blob.size()), '\0');
        json::Value entry = json::Value::object();
        entry["dtype"] = "float32";
        json::Value shape = json::Value::array();
        for (int64_t d : t->shape()) shape.push_back(d);
        entry["shape"] = shape;
        entry["offset"] = static_cast<uint64_t>(blob.size());
        entry["nbytes"] = static_cast<uint64_t>(t->size()) * 4u;
        table[name] = entry;
        blob.append(reinterpret_cast<const char*>(t->data()), static_cast<size_t>(t->size()) * 4u);
    }

    json::Value header = header_in.is_null() ? json::Value::object() : header_in;
    header["tensors"] = table;
    header["blob_size"] = static_cast<uint64_t>(blob.size());
    header["blob_crc32"] = crc32(blob.data(), blob.size());
    const std::string text = header.dump();

    std::string head(kMagic, 4);
    put_u32(head, kFormatVersion);
    put_u64(head, text.size());
    head += text;
    head.resize(align_up(head.size()), '\0');

    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("nnp: cannot write " + tmp);
        out.write(head.data(), static_cast<std::streamsize>(head.size()));
        out.write(blob.data(), static_cast<std::streamsize>(blob.size()));
        out.flush();
        if (!out) throw std::runtime_error("nnp: write failed for " + tmp);
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("nnp: cannot move " + tmp + " to " + path);
    }
}

TensorFile read_tensor_file(const std::string& path) {
    if (!host_is_little_endian()) throw std::runtime_error("nnp: big-endian hosts are not supported");
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) bad(path, "cannot open");
    const std::streamoff file_size = in.tellg();
    if (file_size < static_cast<std::streamoff>(kPreamble)) bad(path, "too short to be a .nnp file");
    in.seekg(0);
    std::string bytes(static_cast<size_t>(file_size), '\0');
    if (!in.read(bytes.data(), file_size)) bad(path, "read failed");
    const auto* p = reinterpret_cast<const unsigned char*>(bytes.data());

    if (std::memcmp(p, kMagic, 4) != 0 && std::memcmp(p, kLegacyMagic, 4) != 0) bad(path, "not a .nnp file (bad magic)");
    const uint32_t version = get_u32(p + 4);
    if (version == 0 || version > kFormatVersion)
        bad(path, "format version " + std::to_string(version) + " is newer than this reader (" + std::to_string(kFormatVersion) + ")");
    const uint64_t header_len = get_u64(p + 8);
    if (header_len > kMaxHeader || kPreamble + header_len > bytes.size()) bad(path, "header length is invalid");

    json::Value header;
    try {
        header = json::Value::parse(bytes.substr(kPreamble, static_cast<size_t>(header_len)));
    } catch (const std::exception& e) {
        bad(path, std::string("header is not valid JSON: ") + e.what());
    }
    if (!header.is_object()) bad(path, "header is not an object");

    const size_t blob_start = align_up(kPreamble + static_cast<size_t>(header_len));
    const int64_t blob_size = header.contains("blob_size") ? header.at("blob_size").as_int() : -1;
    if (blob_size < 0 || blob_start + static_cast<size_t>(blob_size) > bytes.size()) bad(path, "file is truncated or blob_size is wrong");
    const unsigned char* blob = p + blob_start;
    if (header.contains("blob_crc32")) {
        const int64_t want = header.at("blob_crc32").as_int();
        if (static_cast<int64_t>(crc32(blob, static_cast<size_t>(blob_size))) != want) bad(path, "checksum mismatch (file is damaged)");
    }

    TensorFile file;
    const json::Value* table = header.find("tensors");
    if (table && !table->is_object()) bad(path, "\"tensors\" is not an object");
    if (table) {
        for (const std::string& name : table->keys()) {
            const json::Value& e = table->at(name);
            if (e.get_string("dtype", "") != "float32") bad(path, "tensor \"" + name + "\" has unsupported dtype");
            Shape shape;
            for (const json::Value& d : e.at("shape").items()) {
                int64_t v = d.as_int();
                if (v < 0) bad(path, "tensor \"" + name + "\" has a negative dimension");
                shape.push_back(v);
            }
            const int64_t count = shape_size(shape);
            const int64_t offset = e.at("offset").as_int();
            const int64_t nbytes = e.at("nbytes").as_int();
            if (nbytes != count * 4) bad(path, "tensor \"" + name + "\" size does not match its shape");
            if (offset < 0 || offset % 4 != 0 || offset + nbytes > blob_size) bad(path, "tensor \"" + name + "\" lies outside the data");
            Tensor t(shape);
            if (nbytes > 0) std::memcpy(t.data(), blob + offset, static_cast<size_t>(nbytes));
            file.tensors.emplace(name, std::move(t));
        }
    }

    // Hand back the header without the bookkeeping keys.
    json::Value clean = json::Value::object();
    for (const std::string& k : header.keys())
        if (k != "tensors" && k != "blob_size" && k != "blob_crc32") clean[k] = header.at(k);
    file.header = clean;
    return file;
}

}  // namespace nn
