// Minimal JSON value, parser and writer. Used for model file headers and metadata.
// Objects keep insertion order so files written twice are byte-identical.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace glnn::json {

class ParseError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : type_(Type::Bool), bool_(b) {}
    Value(double n) : type_(Type::Number), num_(n) {}
    Value(float n) : type_(Type::Number), num_(n) {}
    Value(int n) : type_(Type::Number), num_(n) {}
    Value(long n) : type_(Type::Number), num_(static_cast<double>(n)) {}
    Value(long long n) : type_(Type::Number), num_(static_cast<double>(n)) {}
    Value(unsigned n) : type_(Type::Number), num_(n) {}
    Value(unsigned long n) : type_(Type::Number), num_(static_cast<double>(n)) {}
    Value(unsigned long long n) : type_(Type::Number), num_(static_cast<double>(n)) {}
    Value(const char* s) : type_(Type::String), str_(s) {}
    Value(std::string s) : type_(Type::String), str_(std::move(s)) {}

    static Value array() { Value v; v.type_ = Type::Array; return v; }
    static Value object() { Value v; v.type_ = Type::Object; return v; }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool() const;
    double as_number() const;
    int64_t as_int() const;                 // number that must be a whole value
    const std::string& as_string() const;

    // Arrays
    size_t size() const;                    // array items or object members
    const Value& operator[](size_t i) const;
    Value& push_back(Value v);
    const std::vector<Value>& items() const;

    // Objects
    bool contains(const std::string& key) const;
    const Value* find(const std::string& key) const;
    const Value& at(const std::string& key) const;   // throws if missing
    Value& operator[](const std::string& key);       // inserts null if missing
    const std::vector<std::string>& keys() const;

    // Typed lookups with a default, for optional fields.
    double get_number(const std::string& key, double fallback) const;
    std::string get_string(const std::string& key, const std::string& fallback) const;
    bool get_bool(const std::string& key, bool fallback) const;

    std::string dump(int indent = -1) const;
    static Value parse(const std::string& text);

private:
    void dump_to(std::string& out, int indent, int depth) const;

    Type type_ = Type::Null;
    bool bool_ = false;
    double num_ = 0.0;
    std::string str_;
    std::vector<std::string> keys_;   // objects only
    std::vector<Value> items_;        // array items, or object values (parallel to keys_)
};

}  // namespace glnn::json
