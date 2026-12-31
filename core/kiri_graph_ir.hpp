#pragma once

/*
 * kiri_graph_ir.hpp — Zero-dependency C++20 JSON parser, KIRI Graph IR v1 structs,
 * and Exact Static Arena Memory Planner (`plan_static_arena`).
 */

#include "kiri_runtime.h"

#include "kiri_wasm_compat.hpp"

namespace kiri {

// =========================================================================
// Scalar DType Utilities
// =========================================================================

inline size_t dtype_nbytes(KiriDType dt) {
    switch (dt) {
        case KIRI_DTYPE_F32:  return 4;
        case KIRI_DTYPE_F16:  return 2;
        case KIRI_DTYPE_BF16: return 2;
        case KIRI_DTYPE_I8:   return 1;
        case KIRI_DTYPE_U8:   return 1;
        case KIRI_DTYPE_I32:  return 4;
        case KIRI_DTYPE_I64:  return 8;
        default:              return 0;
    }
}

inline bool parse_dtype(StrView s, KiriDType& out) {
    if (s == "f32" || s == "F32" || s == "float32" || s == "FLOAT32") {
        out = KIRI_DTYPE_F32; return true;
    }
    if (s == "f16" || s == "F16" || s == "float16" || s == "FLOAT16") {
        out = KIRI_DTYPE_F16; return true;
    }
    if (s == "bf16" || s == "BF16" || s == "bfloat16" || s == "BFLOAT16") {
        out = KIRI_DTYPE_BF16; return true;
    }
    if (s == "i8" || s == "I8" || s == "int8" || s == "INT8") {
        out = KIRI_DTYPE_I8; return true;
    }
    if (s == "u8" || s == "U8" || s == "uint8" || s == "UINT8") {
        out = KIRI_DTYPE_U8; return true;
    }
    if (s == "i32" || s == "I32" || s == "int32" || s == "INT32") {
        out = KIRI_DTYPE_I32; return true;
    }
    if (s == "i64" || s == "I64" || s == "int64" || s == "INT64") {
        out = KIRI_DTYPE_I64; return true;
    }
    return false;
}

inline constexpr size_t KIRI_ARENA_ALIGN = 64;

inline size_t align_up(size_t n, size_t alignment = KIRI_ARENA_ALIGN) {
    if (n == 0) return 0;
    return (n + alignment - 1) & ~(alignment - 1);
}

// =========================================================================
// Minimal Zero-Dependency Recursive-Descent JSON Parser
// =========================================================================

namespace json {

struct Value {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    Str str_val;
    Vec<Value> arr_val;
    // Preserves insertion order while allowing key lookup
    Vec<Pair<Str, Value>> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_double() const { return type == Type::Double; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool as_bool(bool def = false) const {
        return type == Type::Bool ? bool_val : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return int_val;
        if (type == Type::Double) return static_cast<int64_t>(double_val);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == Type::Double) return double_val;
        if (type == Type::Int) return static_cast<double>(int_val);
        return def;
    }
    const Str& as_string() const { return str_val; }
    const Vec<Value>& as_array() const { return arr_val; }
    const Vec<Pair<Str, Value>>& as_object() const { return obj_val; }

    const Value* find(StrView key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    bool get_bool(StrView key, bool def = false) const {
        const Value* v = find(key);
        return (v && v->is_bool()) ? v->bool_val : def;
    }
    int64_t get_int(StrView key, int64_t def = 0) const {
        const Value* v = find(key);
        return (v && v->is_number()) ? v->as_int(def) : def;
    }
    double get_double(StrView key, double def = 0.0) const {
        const Value* v = find(key);
        return (v && v->is_number()) ? v->as_double(def) : def;
    }
    Str get_string(StrView key, StrView def = "") const {
        const Value* v = find(key);
        return (v && v->is_string()) ? v->str_val : Str(def);
    }
    bool get_int_array(StrView key, Vec<int64_t>& out) const {
        const Value* v = find(key);
        if (!v || !v->is_array()) return false;
        out.clear();
        out.reserve(v->arr_val.size());
        for (const auto& elem : v->arr_val) {
            if (!elem.is_number()) return false;
            out.push_back(elem.as_int());
        }
        return true;
    }
};

class Parser {
public:
    explicit Parser(StrView src) : src_(src), pos_(0) {}

    bool parse(Value& out, Str& err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != src_.size()) {
            err = "Unexpected trailing characters at byte " + to_str(pos_);
            return false;
        }
        return true;
    }

private:
    static constexpr int MAX_DEPTH = 256;

    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool append_utf8(Str& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            return false;
        }
        return true;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(Str& out, Str& err) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            err = "Expected '\"' at byte " + to_str(pos_);
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            unsigned char ch = static_cast<unsigned char>(src_[pos_++]);
            if (ch == '"') {
                return true;
            }
            if (ch < 0x20u) {
                err = "Unescaped control character in string at byte " + to_str(pos_ - 1);
                return false;
            }
            if (ch == '\\') {
                if (pos_ >= src_.size()) {
                    err = "Unterminated escape sequence at end of input";
                    return false;
                }
                char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) {
                            err = "Invalid \\uXXXX escape at byte " + to_str(pos_);
                            return false;
                        }
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t u2 = 0;
                                if (!parse_hex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                                    err = "Invalid UTF-16 surrogate pair";
                                    return false;
                                }
                                uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                append_utf8(out, cp);
                            } else {
                                err = "Lone high surrogate in JSON string";
                                return false;
                            }
                        } else {
                            append_utf8(out, u1);
                        }
                        break;
                    }
                    default:
                        err = Str("Invalid escape '\\") + esc + "'";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(ch));
            }
        }
        err = "Unterminated string literal";
        return false;
    }

    bool parse_number(Value& out, Str& err) {
        size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) {
            err = "Unexpected end of number";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            err = "Invalid number at byte " + to_str(start);
            return false;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err = "Expected digit after decimal point at byte " + to_str(pos_);
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err = "Expected digit in exponent at byte " + to_str(pos_);
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }

        StrView tok = src_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t iv = 0;
            if (parse_i64(tok, iv)) {
                out.type = Value::Type::Int;
                out.int_val = iv;
                out.double_val = static_cast<double>(iv);
                return true;
            }
        }
        double dv = 0.0;
        if (!parse_f64(tok, dv)) {
            err = "Failed to parse float at byte " + to_str(start);
            return false;
        }
        out.type = Value::Type::Double;
        out.double_val = dv;
        return true;
    }

    bool parse_array(Value& out, int depth, Str& err) {
        ++pos_; // '['
        out.type = Value::Type::Array;
        out.arr_val.clear();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            Value elem;
            if (!parse_value(elem, depth + 1, err)) return false;
            out.arr_val.push_back(move_val(elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                err = "Unterminated JSON array";
                return false;
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') {
                err = "Expected ',' or ']' in array at byte " + to_str(pos_);
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(Value& out, int depth, Str& err) {
        ++pos_; // '{'
        out.type = Value::Type::Object;
        out.obj_val.clear();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            Str key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                err = "Expected ':' after object key at byte " + to_str(pos_);
                return false;
            }
            ++pos_;
            skip_ws();
            Value val;
            if (!parse_value(val, depth + 1, err)) return false;
            out.obj_val.emplace_back(move_val(key), move_val(val));
            skip_ws();
            if (pos_ >= src_.size()) {
                err = "Unterminated JSON object";
                return false;
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') {
                err = "Expected ',' or '}' in object at byte " + to_str(pos_);
                return false;
            }
            ++pos_;
        }
    }

    bool parse_value(Value& out, int depth, Str& err) {
        if (depth > MAX_DEPTH) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            err = "Unexpected end of JSON input";
            return false;
        }
        char c = src_[pos_];
        if (c == '{') return parse_object(out, depth, err);
        if (c == '[') return parse_array(out, depth, err);
        if (c == '"') {
            out.type = Value::Type::String;
            return parse_string(out.str_val, err);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.type = Value::Type::Bool;
            out.bool_val = true;
            return true;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.type = Value::Type::Bool;
            out.bool_val = false;
            return true;
        }
        if (src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.type = Value::Type::Null;
            return true;
        }
        err = Str("Unexpected character '") + c + "' at byte " + to_str(pos_);
        return false;
    }

    StrView src_;
    size_t pos_;
};

inline bool parse(StrView src, Value& out, Str& err) {
    Parser p(src);
    return p.parse(out, err);
}

} // namespace json

// =========================================================================
// KIRI Graph IR v1 Structs
// =========================================================================

struct TensorDesc {
    int32_t id = -1;
    Str name;
    KiriDType dtype = KIRI_DTYPE_F32;
    Vec<int64_t> shape;       // Concrete shape (max shape for dynamic graphs)
    Vec<int64_t> max_shape;   // Concrete maximum shape (for static arena sizing)
    Vec<Str> sym_shape; // Optional per-dim symbol name ("" if concrete int)
    int64_t arena_offset = -1;        // -1 means unassigned (run planner)
    size_t bytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }

    bool has_symbolic_dims() const {
        for (const auto& s : sym_shape) {
            if (!s.empty()) return true;
        }
        return false;
    }
};

struct OpDesc {
    Str op;
    Vec<int32_t> inputs;
    Vec<int32_t> outputs;
    Map<Str, Str> weights;
    json::Value attrs;
};

struct GraphIR {
    Str format = "kiri_graph_ir";
    int version = 1;
    Str name;
    size_t arena_bytes = 0;
    size_t naive_bytes = 0;
    uint32_t num_slots = 0;

    Map<Str, int64_t> max_dims; // Optional symbolic max dims e.g. {"B": 1, "T": 256}
    Vec<TensorDesc> tensors;
    Map<int32_t, size_t> id_to_index;
    Vec<int32_t> input_ids;
    Vec<int32_t> output_ids;
    Vec<OpDesc> ops;

    TensorDesc* find_tensor(int32_t id) {
        auto it = id_to_index.find(id);
        return (it == id_to_index.end()) ? nullptr : &tensors[it->second];
    }
    const TensorDesc* find_tensor(int32_t id) const {
        auto it = id_to_index.find(id);
        return (it == id_to_index.end()) ? nullptr : &tensors[it->second];
    }
};

// =========================================================================
// Exact Static Arena Memory Planner (Greedy Best-Fit Interval Coloring)
// =========================================================================

inline bool plan_static_arena(GraphIR& graph, bool force = false, Str* err = nullptr) {
    const size_t nt = graph.tensors.size();
    const int64_t num_ops = static_cast<int64_t>(graph.ops.size());

    // Ensure every tensor has valid byte size
    size_t naive_sum = 0;
    bool needs_planning = force || (graph.arena_bytes == 0);
    for (auto& t : graph.tensors) {
        size_t elem_sz = dtype_nbytes(t.dtype);
        if (elem_sz == 0) {
            if (err) *err = "Unsupported dtype on tensor '" + t.name + "'";
            return false;
        }
        int64_t nel = 1;
        for (int64_t d : t.shape) {
            if (d < 0) {
                if (err) *err = "Negative dimension on tensor '" + t.name + "'";
                return false;
            }
            if (d > 0 && nel > max_int64() / d) {
                if (err) *err = "Shape overflow on tensor '" + t.name + "'";
                return false;
            }
            nel *= d;
        }
        size_t computed_bytes = static_cast<size_t>(nel) * elem_sz;
        if (t.bytes == 0) {
            t.bytes = computed_bytes;
        } else if (t.bytes < computed_bytes) {
            if (err) *err = "Tensor '" + t.name + "' bytes smaller than shape*dtype";
            return false;
        }
        naive_sum += t.bytes;
        if (t.arena_offset < 0) {
            needs_planning = true;
        }
    }
    graph.naive_bytes = naive_sum;

    if (nt == 0) {
        graph.arena_bytes = 0;
        graph.num_slots = 0;
        return true;
    }

    // Compute exact liveness intervals [birth, death] for every tensor index
    constexpr int64_t INF_OP = max_int64() / 4;
    Vec<int64_t> birth(nt, INF_OP);
    Vec<int64_t> death(nt, -INF_OP);

    // Graph inputs live from -1 through num_ops (pinned so repeated runs never overwrite inputs)
    for (int32_t id : graph.input_ids) {
        auto it = graph.id_to_index.find(id);
        if (it != graph.id_to_index.end()) {
            birth[it->second] = -1;
            death[it->second] = num_ops;
        }
    }

    for (int64_t k = 0; k < num_ops; ++k) {
        const OpDesc& op = graph.ops[static_cast<size_t>(k)];
        for (int32_t tid : op.outputs) {
            auto it = graph.id_to_index.find(tid);
            if (it != graph.id_to_index.end()) {
                size_t idx = it->second;
                if (k < birth[idx]) birth[idx] = k;
                if (k > death[idx]) death[idx] = k;
            }
        }
        for (int32_t tid : op.inputs) {
            auto it = graph.id_to_index.find(tid);
            if (it != graph.id_to_index.end()) {
                size_t idx = it->second;
                if (birth[idx] == INF_OP) birth[idx] = -1;
                if (k > death[idx]) death[idx] = k;
            }
        }
    }

    // Graph outputs stay pinned alive until num_ops
    for (int32_t id : graph.output_ids) {
        auto it = graph.id_to_index.find(id);
        if (it != graph.id_to_index.end()) {
            size_t idx = it->second;
            if (birth[idx] == INF_OP) birth[idx] = 0;
            death[idx] = num_ops;
        }
    }

    // Handle any unused tensors cleanly
    for (size_t i = 0; i < nt; ++i) {
        if (birth[i] == INF_OP) {
            birth[i] = 0;
            death[i] = 0;
        }
    }

    if (!needs_planning) {
        // Validate pre-assigned offsets: ensure non-negative, bounds, and no live overlaps
        size_t max_end = 0;
        Set<int64_t> unique_offsets;
        for (size_t i = 0; i < nt; ++i) {
            if (graph.tensors[i].arena_offset < 0) {
                needs_planning = true;
                break;
            }
            size_t start_i = static_cast<size_t>(graph.tensors[i].arena_offset);
            size_t end_i = start_i + graph.tensors[i].bytes;
            if (end_i > max_end) max_end = end_i;
            unique_offsets.insert(graph.tensors[i].arena_offset);
            for (size_t j = i + 1; j < nt; ++j) {
                if (birth[i] <= death[j] && birth[j] <= death[i]) {
                    size_t start_j = static_cast<size_t>(graph.tensors[j].arena_offset);
                    size_t end_j = start_j + graph.tensors[j].bytes;
                    if (start_i < end_j && start_j < end_i) {
                        // Pre-assigned offsets collided; fall back to exact planner
                        needs_planning = true;
                        break;
                    }
                }
            }
            if (needs_planning) break;
        }
        if (!needs_planning) {
            size_t aligned_peak = align_up(max_end);
            if (graph.arena_bytes < aligned_peak) {
                graph.arena_bytes = aligned_peak;
            }
            graph.num_slots = static_cast<uint32_t>(unique_offsets.size());
            return true;
        }
    }

    // Exact greedy best-fit interval coloring (64-byte aligned offsets)
    // Order tensors by (aligned_bytes DESC, birth ASC, id ASC) to minimize fragmentation.
    Vec<size_t> order(nt);
    for (size_t i = 0; i < nt; ++i) order[i] = i;
    sort_range(order.begin(), order.end(), [&](size_t a, size_t b) {
        size_t sa = align_up(graph.tensors[a].bytes);
        size_t sb = align_up(graph.tensors[b].bytes);
        if (sa != sb) return sa > sb;
        if (birth[a] != birth[b]) return birth[a] < birth[b];
        return graph.tensors[a].id < graph.tensors[b].id;
    });

    struct Placed {
        size_t idx;
        size_t start;
        size_t end;
    };
    Vec<Placed> placed;
    placed.reserve(nt);

    Vec<Pair<size_t, size_t>> conflicts;
    conflicts.reserve(nt);

    size_t peak_bytes = 0;
    Set<int64_t> unique_offsets;

    for (size_t idx : order) {
        const size_t sz = align_up(graph.tensors[idx].bytes);
        if (sz == 0) {
            graph.tensors[idx].arena_offset = 0;
            continue;
        }

        const int64_t b_i = birth[idx];
        const int64_t d_i = death[idx];

        conflicts.clear();
        for (const auto& p : placed) {
            if (birth[p.idx] <= d_i && b_i <= death[p.idx]) {
                conflicts.emplace_back(p.start, p.end);
            }
        }
        sort_range(conflicts.begin(), conflicts.end());

        // Scan merged occupied byte intervals and pick the tightest gap >= sz
        size_t best_offset = max_size_t();
        size_t best_gap = max_size_t();
        size_t cursor = 0;

        for (const auto& iv : conflicts) {
            if (iv.first > cursor) {
                size_t gap = iv.first - cursor;
                if (gap >= sz && gap < best_gap) {
                    best_gap = gap;
                    best_offset = cursor;
                }
            }
            if (iv.second > cursor) {
                cursor = iv.second;
            }
        }

        size_t chosen = (best_offset != max_size_t()) ? best_offset : cursor;
        chosen = align_up(chosen);
        size_t end_off = chosen + sz;

        graph.tensors[idx].arena_offset = static_cast<int64_t>(chosen);
        placed.push_back(Placed{idx, chosen, end_off});
        unique_offsets.insert(static_cast<int64_t>(chosen));
        if (end_off > peak_bytes) peak_bytes = end_off;
    }

    graph.arena_bytes = align_up(peak_bytes);
    graph.num_slots = static_cast<uint32_t>(unique_offsets.size());
    return true;
}

// =========================================================================
// Graph IR JSON Parser
// =========================================================================

inline bool parse_tensor_desc(
    const json::Value& obj,
    const Map<Str, int64_t>& max_dims,
    TensorDesc& out,
    Str& err
) {
    if (!obj.is_object()) {
        err = "Expected tensor object";
        return false;
    }
    const json::Value* id_v = obj.find("id");
    if (!id_v || !id_v->is_number()) {
        err = "Tensor missing integer 'id'";
        return false;
    }
    out.id = static_cast<int32_t>(id_v->as_int());
    out.name = obj.get_string("name", "t" + to_str(out.id));

    Str dt_str = obj.get_string("dtype", "f32");
    if (!parse_dtype(dt_str, out.dtype)) {
        err = "Unsupported tensor dtype '" + dt_str + "' on tensor '" + out.name + "'";
        return false;
    }

    // Parse optional "sym_shape": ["B", "T", 1024]
    out.sym_shape.clear();
    if (const json::Value* sym_v = obj.find("sym_shape")) {
        if (!sym_v->is_array()) {
            err = "Tensor '" + out.name + "' 'sym_shape' must be an array";
            return false;
        }
        out.sym_shape.reserve(sym_v->arr_val.size());
        for (const auto& elem : sym_v->arr_val) {
            if (elem.is_string()) {
                out.sym_shape.push_back(elem.str_val);
            } else if (elem.is_number()) {
                out.sym_shape.emplace_back();
            } else {
                err = "Tensor '" + out.name + "' 'sym_shape' elements must be strings or integers";
                return false;
            }
        }
    }

    if (!obj.get_int_array("shape", out.shape)) {
        // Derive concrete max shape from sym_shape + max_dims if "shape" was omitted
        if (!out.sym_shape.empty()) {
            const json::Value* sym_v = obj.find("sym_shape");
            out.shape.clear();
            out.shape.reserve(out.sym_shape.size());
            for (size_t i = 0; i < out.sym_shape.size(); ++i) {
                if (out.sym_shape[i].empty()) {
                    out.shape.push_back(sym_v->arr_val[i].as_int());
                } else {
                    auto it = max_dims.find(out.sym_shape[i]);
                    if (it == max_dims.end()) {
                        err = "Tensor '" + out.name + "' symbolic dim '" + out.sym_shape[i] + "' not found in max_dims and no concrete 'shape' provided";
                        return false;
                    }
                    out.shape.push_back(it->second);
                }
            }
        } else {
            err = "Tensor '" + out.name + "' missing valid 'shape' array";
            return false;
        }
    }
    if (!out.sym_shape.empty() && out.sym_shape.size() != out.shape.size()) {
        err = "Tensor '" + out.name + "' 'sym_shape' rank does not match 'shape' rank";
        return false;
    }
    out.max_shape = out.shape;

    const json::Value* off_v = obj.find("arena_offset");
    out.arena_offset = (off_v && off_v->is_number()) ? off_v->as_int(-1) : -1;

    const json::Value* bytes_v = obj.find("bytes");
    out.bytes = (bytes_v && bytes_v->is_number() && bytes_v->as_int() >= 0)
        ? static_cast<size_t>(bytes_v->as_int())
        : 0;
    return true;
}

inline bool parse_graph_ir(StrView json_src, GraphIR& graph, Str& err) {
    json::Value root;
    if (!json::parse(json_src, root, err)) {
        err = "kiri_graph.json parse error: " + err;
        return false;
    }
    if (!root.is_object()) {
        err = "kiri_graph.json root must be a JSON object";
        return false;
    }

    if (const json::Value* fmt = root.find("format")) {
        if (!fmt->is_string() || fmt->str_val != "kiri_graph_ir") {
            err = "Unsupported graph format (expected 'kiri_graph_ir')";
            return false;
        }
        graph.format = fmt->str_val;
    }

    graph.version = static_cast<int>(root.get_int("version", 1));
    if (graph.version != 1) {
        err = "Unsupported kiri_graph_ir version: " + to_str(graph.version);
        return false;
    }

    graph.name = root.get_string("name", "kiri_model");
    int64_t ab = root.get_int("arena_bytes", 0);
    int64_t nb = root.get_int("naive_bytes", 0);
    graph.arena_bytes = ab > 0 ? static_cast<size_t>(ab) : 0;
    graph.naive_bytes = nb > 0 ? static_cast<size_t>(nb) : 0;

    graph.max_dims.clear();
    if (const json::Value* md_v = root.find("max_dims")) {
        if (!md_v->is_object()) {
            err = "'max_dims' must be a JSON object";
            return false;
        }
        for (const auto& kv : md_v->obj_val) {
            if (!kv.second.is_number() || kv.second.as_int() <= 0) {
                err = "'max_dims' entry '" + kv.first + "' must be a positive integer";
                return false;
            }
            graph.max_dims[kv.first] = kv.second.as_int();
        }
    }

    graph.tensors.clear();
    graph.id_to_index.clear();
    graph.input_ids.clear();
    graph.output_ids.clear();
    graph.ops.clear();

    auto register_tensor = [&](TensorDesc&& td) -> bool {
        auto it = graph.id_to_index.find(td.id);
        if (it != graph.id_to_index.end()) {
            // Merge name/shape/sym_shape if already present
            TensorDesc& existing = graph.tensors[it->second];
            if (existing.name.empty()) existing.name = td.name;
            if (existing.sym_shape.empty() && !td.sym_shape.empty()) existing.sym_shape = move_val(td.sym_shape);
            return true;
        }
        size_t idx = graph.tensors.size();
        graph.id_to_index[td.id] = idx;
        graph.tensors.push_back(move_val(td));
        return true;
    };

    // Parse "tensors"
    if (const json::Value* tensors_v = root.find("tensors")) {
        if (!tensors_v->is_array()) {
            err = "'tensors' must be an array";
            return false;
        }
        for (const auto& tv : tensors_v->arr_val) {
            TensorDesc td;
            if (!parse_tensor_desc(tv, graph.max_dims, td, err)) return false;
            register_tensor(move_val(td));
        }
    }

    // Parse "inputs"
    if (const json::Value* inputs_v = root.find("inputs")) {
        if (!inputs_v->is_array()) {
            err = "'inputs' must be an array";
            return false;
        }
        for (const auto& iv : inputs_v->arr_val) {
            if (iv.is_number()) {
                graph.input_ids.push_back(static_cast<int32_t>(iv.as_int()));
            } else {
                TensorDesc td;
                if (!parse_tensor_desc(iv, graph.max_dims, td, err)) return false;
                int32_t id = td.id;
                register_tensor(move_val(td));
                graph.input_ids.push_back(id);
            }
        }
    }

    // Parse "outputs"
    if (const json::Value* outputs_v = root.find("outputs")) {
        if (!outputs_v->is_array()) {
            err = "'outputs' must be an array";
            return false;
        }
        for (const auto& ov : outputs_v->arr_val) {
            if (ov.is_number()) {
                graph.output_ids.push_back(static_cast<int32_t>(ov.as_int()));
            } else {
                TensorDesc td;
                if (!parse_tensor_desc(ov, graph.max_dims, td, err)) return false;
                int32_t id = td.id;
                register_tensor(move_val(td));
                graph.output_ids.push_back(id);
            }
        }
    }

    // Parse "ops"
    const json::Value* ops_v = root.find("ops");
    if (!ops_v || !ops_v->is_array()) {
        err = "'ops' must be an array";
        return false;
    }
    graph.ops.reserve(ops_v->arr_val.size());
    for (size_t i = 0; i < ops_v->arr_val.size(); ++i) {
        const json::Value& ov = ops_v->arr_val[i];
        if (!ov.is_object()) {
            err = "Op #" + to_str(i) + " must be an object";
            return false;
        }
        OpDesc od;
        od.op = ov.get_string("op", "");
        if (od.op.empty()) {
            err = "Op #" + to_str(i) + " missing 'op' name";
            return false;
        }
        if (const json::Value* in_v = ov.find("inputs")) {
            if (!in_v->is_array()) {
                err = "Op #" + to_str(i) + " 'inputs' must be an array";
                return false;
            }
            for (const auto& x : in_v->arr_val) {
                if (!x.is_number()) {
                    err = "Op #" + to_str(i) + " input ID must be an integer";
                    return false;
                }
                od.inputs.push_back(static_cast<int32_t>(x.as_int()));
            }
        }
        if (const json::Value* out_v = ov.find("outputs")) {
            if (!out_v->is_array()) {
                err = "Op #" + to_str(i) + " 'outputs' must be an array";
                return false;
            }
            for (const auto& x : out_v->arr_val) {
                if (!x.is_number()) {
                    err = "Op #" + to_str(i) + " output ID must be an integer";
                    return false;
                }
                od.outputs.push_back(static_cast<int32_t>(x.as_int()));
            }
        }
        if (const json::Value* w_v = ov.find("weights")) {
            if (!w_v->is_object()) {
                err = "Op #" + to_str(i) + " 'weights' must be an object";
                return false;
            }
            for (const auto& kv : w_v->obj_val) {
                if (kv.second.is_string() && !kv.second.str_val.empty()) {
                    od.weights[kv.first] = kv.second.str_val;
                }
            }
        }
        if (const json::Value* a_v = ov.find("attrs")) {
            od.attrs = *a_v;
        } else {
            od.attrs.type = json::Value::Type::Object;
        }
        graph.ops.push_back(move_val(od));
    }

    // Validate all referenced tensor IDs exist
    for (int32_t id : graph.input_ids) {
        if (!graph.find_tensor(id)) {
            err = "Graph input references unknown tensor ID " + to_str(id);
            return false;
        }
    }
    for (int32_t id : graph.output_ids) {
        if (!graph.find_tensor(id)) {
            err = "Graph output references unknown tensor ID " + to_str(id);
            return false;
        }
    }
    for (size_t i = 0; i < graph.ops.size(); ++i) {
        for (int32_t id : graph.ops[i].inputs) {
            if (!graph.find_tensor(id)) {
                err = "Op #" + to_str(i) + " references unknown input tensor ID " + to_str(id);
                return false;
            }
        }
        for (int32_t id : graph.ops[i].outputs) {
            if (!graph.find_tensor(id)) {
                err = "Op #" + to_str(i) + " references unknown output tensor ID " + to_str(id);
                return false;
            }
        }
    }

    // Run exact static arena planner if any offset is missing or arena_bytes == 0
    if (!plan_static_arena(graph, false, &err)) {
        return false;
    }

    return true;
}

} // namespace kiri
