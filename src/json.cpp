#include "neuralnet/json.h"

#include <cctype>
#include <charconv>
#include <locale>
#include <sstream>
#include <cmath>
#include <cstdio>

namespace nn::json {

namespace {

[[noreturn]] void type_error(const char* want) {
    throw std::runtime_error(std::string("json: value is not ") + want);
}

constexpr int kMaxDepth = 64;  // files can come from elsewhere; never recurse without bound

class Parser {
public:
    explicit Parser(const std::string& text) : s_(text) {}

    Value parse_document() {
        Value v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) fail("unexpected trailing characters");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& msg) const {
        throw ParseError("json: " + msg + " at offset " + std::to_string(pos_));
    }

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t')) ++pos_;
    }

    bool consume(const char* word) {
        size_t n = std::char_traits<char>::length(word);
        if (s_.compare(pos_, n, word) == 0) { pos_ += n; return true; }
        return false;
    }

    Value parse_value(int depth) {
        if (depth > kMaxDepth) fail("nesting too deep");
        skip_ws();
        if (pos_ >= s_.size()) fail("unexpected end of input");
        char c = s_[pos_];
        if (c == '{') return parse_object(depth);
        if (c == '[') return parse_array(depth);
        if (c == '"') return Value(parse_string());
        if (consume("true")) return Value(true);
        if (consume("false")) return Value(false);
        if (consume("null")) return Value();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail("unexpected character");
    }

    Value parse_number() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
                                    s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        // A stream with the classic locale: locale-proof (PHP or the host app may call setlocale), and
        // unlike std::from_chars for double it exists on every platform (Apple's libc++ lacks it before macOS 13.3).
        std::istringstream in(std::string(s_.data() + start, pos_ - start));
        in.imbue(std::locale::classic());
        double value = 0.0;
        in >> value;
        if (in.fail() || in.peek() != std::char_traits<char>::eof()) fail("bad number");
        return Value(value);
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) fail("bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char h = s_[pos_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= h - '0';
            else if (h >= 'a' && h <= 'f') v |= h - 'a' + 10;
            else if (h >= 'A' && h <= 'F') v |= h - 'A' + 10;
            else fail("bad \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        ++pos_;  // opening quote
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') break;
            if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
            if (c != '\\') { out += c; continue; }
            if (pos_ >= s_.size()) fail("unterminated escape");
            char e = s_[pos_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (!consume("\\u")) fail("lone surrogate");
                        uint32_t lo = parse_hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        fail("lone surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }

    Value parse_array(int depth) {
        ++pos_;
        Value arr = Value::array();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return arr; }
        while (true) {
            arr.push_back(parse_value(depth + 1));
            skip_ws();
            if (pos_ >= s_.size()) fail("unterminated array");
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == ']') { ++pos_; return arr; }
            fail("expected , or ]");
        }
    }

    Value parse_object(int depth) {
        ++pos_;
        Value obj = Value::object();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return obj; }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') fail("expected key");
            std::string key = parse_string();
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') fail("expected :");
            ++pos_;
            if (obj.contains(key)) fail("duplicate key \"" + key + "\"");
            obj[key] = parse_value(depth + 1);
            skip_ws();
            if (pos_ >= s_.size()) fail("unterminated object");
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == '}') { ++pos_; return obj; }
            fail("expected , or }");
        }
    }

    const std::string& s_;
    size_t pos_ = 0;
};

void dump_string(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

void newline(std::string& out, int indent, int depth) {
    if (indent < 0) return;
    out += '\n';
    out.append(static_cast<size_t>(indent * depth), ' ');
}

}  // namespace

bool Value::as_bool() const { if (!is_bool()) type_error("a bool"); return bool_; }
double Value::as_number() const { if (!is_number()) type_error("a number"); return num_; }

int64_t Value::as_int() const {
    double n = as_number();
    if (!std::isfinite(n) || std::floor(n) != n || std::fabs(n) > 9007199254740992.0) type_error("a whole number");
    return static_cast<int64_t>(n);
}

const std::string& Value::as_string() const { if (!is_string()) type_error("a string"); return str_; }

size_t Value::size() const {
    if (!is_array() && !is_object()) type_error("an array or object");
    return items_.size();
}

const Value& Value::operator[](size_t i) const {
    if (!is_array()) type_error("an array");
    if (i >= items_.size()) throw std::out_of_range("json: array index out of range");
    return items_[i];
}

Value& Value::push_back(Value v) {
    if (is_null()) type_ = Type::Array;
    if (!is_array()) type_error("an array");
    items_.push_back(std::move(v));
    return items_.back();
}

const std::vector<Value>& Value::items() const {
    if (!is_array() && !is_object()) type_error("an array or object");
    return items_;
}

const Value* Value::find(const std::string& key) const {
    if (!is_object()) return nullptr;
    for (size_t i = 0; i < keys_.size(); ++i)
        if (keys_[i] == key) return &items_[i];
    return nullptr;
}

bool Value::contains(const std::string& key) const { return find(key) != nullptr; }

const Value& Value::at(const std::string& key) const {
    if (!is_object()) type_error("an object");
    const Value* v = find(key);
    if (!v) throw std::runtime_error("json: missing key \"" + key + "\"");
    return *v;
}

Value& Value::operator[](const std::string& key) {
    if (is_null()) type_ = Type::Object;
    if (!is_object()) type_error("an object");
    for (size_t i = 0; i < keys_.size(); ++i)
        if (keys_[i] == key) return items_[i];
    keys_.push_back(key);
    items_.emplace_back();
    return items_.back();
}

const std::vector<std::string>& Value::keys() const {
    if (!is_object()) type_error("an object");
    return keys_;
}

double Value::get_number(const std::string& key, double fallback) const {
    const Value* v = find(key);
    return (v && v->is_number()) ? v->num_ : fallback;
}

std::string Value::get_string(const std::string& key, const std::string& fallback) const {
    const Value* v = find(key);
    return (v && v->is_string()) ? v->str_ : fallback;
}

bool Value::get_bool(const std::string& key, bool fallback) const {
    const Value* v = find(key);
    return (v && v->is_bool()) ? v->bool_ : fallback;
}

std::string Value::dump(int indent) const {
    std::string out;
    dump_to(out, indent, 0);
    return out;
}

void Value::dump_to(std::string& out, int indent, int depth) const {
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += bool_ ? "true" : "false"; break;
        case Type::Number: {
            if (!std::isfinite(num_)) { out += "null"; break; }  // JSON has no inf/nan
            char buf[32];
            if (std::floor(num_) == num_ && std::fabs(num_) < 9007199254740992.0)
                std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(num_));
            else
                std::snprintf(buf, sizeof buf, "%.17g", num_);
            out += buf;
            break;
        }
        case Type::String: dump_string(out, str_); break;
        case Type::Array: {
            out += '[';
            for (size_t i = 0; i < items_.size(); ++i) {
                if (i) out += ',';
                newline(out, indent, depth + 1);
                items_[i].dump_to(out, indent, depth + 1);
            }
            if (!items_.empty()) newline(out, indent, depth);
            out += ']';
            break;
        }
        case Type::Object: {
            out += '{';
            for (size_t i = 0; i < items_.size(); ++i) {
                if (i) out += ',';
                newline(out, indent, depth + 1);
                dump_string(out, keys_[i]);
                out += indent >= 0 ? ": " : ":";
                items_[i].dump_to(out, indent, depth + 1);
            }
            if (!items_.empty()) newline(out, indent, depth);
            out += '}';
            break;
        }
    }
}

Value Value::parse(const std::string& text) { return Parser(text).parse_document(); }

}  // namespace nn::json
