#include "neuralnet/tokenizer.h"

#include <algorithm>
#include <stdexcept>

namespace nn {

namespace {

// ---------------------------------------------------------------- UTF-8

std::vector<char32_t> decode_utf8(const std::string& s) {
    std::vector<char32_t> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        char32_t cp = 0xFFFD;
        size_t len = 1;
        if (c < 0x80) cp = c;
        else if ((c >> 5) == 0x6) len = 2, cp = c & 0x1F;
        else if ((c >> 4) == 0xE) len = 3, cp = c & 0x0F;
        else if ((c >> 3) == 0x1E) len = 4, cp = c & 0x07;
        else len = 1, cp = 0xFFFD;
        if (len > 1) {
            if (i + len > s.size()) { cp = 0xFFFD; len = 1; }
            else
                for (size_t k = 1; k < len; ++k) {
                    const unsigned char cc = static_cast<unsigned char>(s[i + k]);
                    if ((cc >> 6) != 0x2) { cp = 0xFFFD; len = k; break; }
                    cp = (cp << 6) | (cc & 0x3F);
                }
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

void append_utf8(std::string& out, char32_t cp) {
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

bool in(char32_t c, char32_t a, char32_t b) { return c >= a && c <= b; }

// ---------------------------------------------------------------- character classes (BERT's rules)

bool is_whitespace(char32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x00A0 || c == 0x1680 || in(c, 0x2000, 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

bool is_control(char32_t c) {   // Unicode "C*" categories, except tab/newline/return
    if (c == '\t' || c == '\n' || c == '\r') return false;
    return c < 0x20 || in(c, 0x7F, 0x9F) || c == 0x00AD || in(c, 0x0600, 0x0605) || c == 0x061C || c == 0x06DD ||
           c == 0x070F || c == 0x180E || in(c, 0x200B, 0x200F) || in(c, 0x202A, 0x202E) || in(c, 0x2060, 0x2064) ||
           in(c, 0x2066, 0x206F) || c == 0xFEFF || in(c, 0xFFF9, 0xFFFB) || in(c, 0xD800, 0xDFFF) || in(c, 0xE000, 0xF8FF) ||
           in(c, 0xF0000, 0x10FFFF) || in(c, 0xE0001, 0xE007F);
}

bool is_punctuation(char32_t c) {
    // BERT treats every ASCII non-letter, non-digit symbol as punctuation.
    if (in(c, 33, 47) || in(c, 58, 64) || in(c, 91, 96) || in(c, 123, 126)) return true;
    if (c < 0x80) return false;
    static const char32_t ranges[][2] = {
        {0x00A1, 0x00A1}, {0x00A7, 0x00A7}, {0x00AB, 0x00AB}, {0x00B6, 0x00B7}, {0x00BB, 0x00BB}, {0x00BF, 0x00BF},
        {0x037E, 0x037E}, {0x0387, 0x0387}, {0x055A, 0x055F}, {0x0589, 0x058A}, {0x05BE, 0x05BE}, {0x05C0, 0x05C0},
        {0x05C3, 0x05C3}, {0x05C6, 0x05C6}, {0x05F3, 0x05F4}, {0x0609, 0x060A}, {0x060C, 0x060D}, {0x061B, 0x061B},
        {0x061D, 0x061F}, {0x066A, 0x066D}, {0x06D4, 0x06D4}, {0x0964, 0x0965}, {0x0970, 0x0970}, {0x0E4F, 0x0E4F},
        {0x0E5A, 0x0E5B}, {0x2010, 0x2027}, {0x2030, 0x2043}, {0x2045, 0x2051}, {0x2053, 0x205E}, {0x207D, 0x207E},
        {0x208D, 0x208E}, {0x2308, 0x230B}, {0x2329, 0x232A}, {0x2768, 0x2775}, {0x27C5, 0x27C6}, {0x27E6, 0x27EF},
        {0x2983, 0x2998}, {0x29D8, 0x29DB}, {0x29FC, 0x29FD}, {0x2CF9, 0x2CFC}, {0x2CFE, 0x2CFF}, {0x2E00, 0x2E2E},
        {0x2E30, 0x2E4F}, {0x3001, 0x3003}, {0x3008, 0x3011}, {0x3014, 0x301F}, {0x3030, 0x3030}, {0x303D, 0x303D},
        {0x30A0, 0x30A0}, {0x30FB, 0x30FB}, {0xFE10, 0xFE19}, {0xFE30, 0xFE52}, {0xFE54, 0xFE61}, {0xFE63, 0xFE63},
        {0xFE68, 0xFE68}, {0xFE6A, 0xFE6B}, {0xFF01, 0xFF03}, {0xFF05, 0xFF0A}, {0xFF0C, 0xFF0F}, {0xFF1A, 0xFF1B},
        {0xFF1F, 0xFF20}, {0xFF3B, 0xFF3D}, {0xFF3F, 0xFF3F}, {0xFF5B, 0xFF5B}, {0xFF5D, 0xFF5D}, {0xFF5F, 0xFF65},
    };
    for (const auto& r : ranges) if (in(c, r[0], r[1])) return true;
    return false;
}

bool is_chinese(char32_t c) {
    return in(c, 0x4E00, 0x9FFF) || in(c, 0x3400, 0x4DBF) || in(c, 0x20000, 0x2A6DF) || in(c, 0x2A700, 0x2B73F) ||
           in(c, 0x2B740, 0x2B81F) || in(c, 0x2B820, 0x2CEAF) || in(c, 0xF900, 0xFAFF) || in(c, 0x2F800, 0x2FA1F);
}

bool is_combining_mark(char32_t c) {   // Unicode "Mn" (dropped when stripping accents)
    return in(c, 0x0300, 0x036F) || in(c, 0x0483, 0x0489) || in(c, 0x0591, 0x05BD) || c == 0x05BF || in(c, 0x05C1, 0x05C2) ||
           in(c, 0x05C4, 0x05C5) || c == 0x05C7 || in(c, 0x0610, 0x061A) || in(c, 0x064B, 0x065F) || c == 0x0670 ||
           in(c, 0x06D6, 0x06DC) || in(c, 0x06DF, 0x06E4) || in(c, 0x06E7, 0x06E8) || in(c, 0x06EA, 0x06ED) || c == 0x0E31 ||
           in(c, 0x0E34, 0x0E3A) || in(c, 0x0E47, 0x0E4E) || in(c, 0x1AB0, 0x1AFF) || in(c, 0x1DC0, 0x1DFF) ||
           in(c, 0x20D0, 0x20F0) || in(c, 0x3099, 0x309A) || in(c, 0x0900, 0x0902) || c == 0x093A || c == 0x093C || in(c, 0x0941, 0x0948) || c == 0x094D ||
           in(c, 0x0951, 0x0957) || in(c, 0x0962, 0x0963) ||
           in(c, 0xFE00, 0xFE0F) || in(c, 0xFE20, 0xFE2F);
}

// Base letter after Unicode decomposition (NFD) with the accent dropped, or 0 if c doesn't decompose.
char32_t strip_accent(char32_t c) {
    if (in(c, 0x00C0, 0x00FF)) {
        static const char latin1[] =
            "AAAAAA.CEEEEIIII.NOOOOO..UUUUY.."    // C0-DF
            "aaaaaa.ceeeeiiii.nooooo..uuuuy.y";   // E0-FF
        const char b = latin1[c - 0x00C0];
        return b == '.' ? 0 : static_cast<char32_t>(b);
    }
    if (in(c, 0x0100, 0x017F)) {
        static const char ext_a[] =
            "AaAaAaCcCcCcCcDd..EeEeEeEeEeGgGgGgGgHh..IiIiIiIiI...JjKk.LlLlLl."
            "...NnNnNn...OoOoOo..RrRrRrSsSsSsSsTtTt..UuUuUuUuUuUuWwYyYZzZzZz.";
        const char b = ext_a[c - 0x0100];
        return b == '.' ? 0 : static_cast<char32_t>(b);
    }
    switch (c) {
        case 0x01A0: return 'O'; case 0x01A1: return 'o'; case 0x01AF: return 'U'; case 0x01B0: return 'u';
        case 0x0386: return 0x0391; case 0x0388: return 0x0395; case 0x0389: return 0x0397; case 0x038A: return 0x0399;
        case 0x038C: return 0x039F; case 0x038E: return 0x03A5; case 0x038F: return 0x03A9;
        case 0x03AC: return 0x03B1; case 0x03AD: return 0x03B5; case 0x03AE: return 0x03B7; case 0x03AF: return 0x03B9;
        case 0x03CC: return 0x03BF; case 0x03CD: return 0x03C5; case 0x03CE: return 0x03C9;
        case 0x03CA: case 0x0390: return 0x03B9; case 0x03CB: case 0x03B0: return 0x03C5;
        case 0x03AA: return 0x0399; case 0x03AB: return 0x03A5;
        case 0x0419: return 0x0418; case 0x0439: return 0x0438; case 0x0401: return 0x0415; case 0x0451: return 0x0435;
        case 0x0407: return 0x0406; case 0x0457: return 0x0456; case 0x040E: return 0x0423; case 0x045E: return 0x0443;
        default: break;
    }
    if (in(c, 0x1E00, 0x1E95)) {   // Latin Extended Additional: base letter per pair (upper, lower)
        static const char pairs[] = "ABBBCDDDDDEEEEEFGHHHHHIIKKKLLLLMMMNNNNOOOOPPRRRRSSSSSTTTTUUUUUVVWWWWWXXYZZZ";
        const char b = pairs[(c - 0x1E00) / 2];
        return static_cast<char32_t>((c % 2) ? b + 32 : b);
    }
    switch (c) {
        case 0x1E96: return 'h'; case 0x1E97: return 't'; case 0x1E98: return 'w'; case 0x1E99: return 'y';
        case 0x01F0: return 'j';
        case 0x01E2: return 0x00C6; case 0x01E3: return 0x00E6; case 0x01FC: return 0x00C6; case 0x01FD: return 0x00E6;
        case 0x01FE: return 0x00D8; case 0x01FF: return 0x00F8;
        // Arabic letters with hamza / madda above or below
        case 0x0622: case 0x0623: case 0x0625: return 0x0627;
        case 0x0624: return 0x0648; case 0x0626: return 0x064A;
        case 0x06C0: return 0x06D5; case 0x06C2: return 0x06C1; case 0x06D3: return 0x06D2;
        // Japanese kana with (semi-)voiced marks
        case 0x3094: return 0x3046; case 0x309E: return 0x309D; case 0x30F4: return 0x30A6; case 0x30FE: return 0x30FD;
        case 0x30F7: case 0x30F8: case 0x30F9: case 0x30FA: return c - 8;
        default: break;
    }
    if (in(c, 0x01CD, 0x01DC)) {   // Ǎǎ Ǐǐ Ǒǒ Ǔǔ then Ǖǖ Ǘǘ Ǚǚ Ǜǜ
        static const char b[] = "AaIiOoUuUuUuUuUu";
        return static_cast<char32_t>(b[c - 0x01CD]);
    }
    if (in(c, 0x01DE, 0x01E1) || in(c, 0x01FA, 0x01FB)) return (c % 2) ? 'a' : 'A';
    if (in(c, 0x01E6, 0x01ED)) {
        static const char b[] = "GgKkOoOo";
        return static_cast<char32_t>(b[c - 0x01E6]);
    }
    if (c == 0x01F4 || c == 0x01F5) return c == 0x01F4 ? 'G' : 'g';
    if (c == 0x01F8 || c == 0x01F9) return c == 0x01F8 ? 'N' : 'n';
    if (in(c, 0x0200, 0x021B)) {   // Ȁȁ Ȃȃ Ȅȅ Ȇȇ Ȉȉ Ȋȋ Ȍȍ Ȏȏ Ȑȑ Ȓȓ Ȕȕ Ȗȗ Șș Țț
        static const char b[] = "AAEEIIOORRUUST";
        const char u = b[(c - 0x0200) / 2];
        return static_cast<char32_t>((c % 2) ? u + 32 : u);
    }
    if (c == 0x021E || c == 0x021F) return c == 0x021E ? 'H' : 'h';
    if (in(c, 0x0226, 0x0233)) {   // Ȧȧ Ȩȩ Ȫȫ Ȭȭ Ȯȯ Ȱȱ Ȳȳ
        static const char b[] = "AEOOOOY";
        const char u = b[(c - 0x0226) / 2];
        return static_cast<char32_t>((c % 2) ? u + 32 : u);
    }
    if (in(c, 0x304C, 0x3062) && c % 2 == 0) return c - 1;              // が..ぢ -> か..ち
    if (c == 0x3065 || c == 0x3067 || c == 0x3069) return c - 1;          // づ で ど
    if (in(c, 0x3070, 0x307D)) {                                          // ば ぱ .. ぼ ぽ
        const char32_t k = (c - 0x3070) % 3;
        if (k != 2) return c - 1 - k;
    }
    if (in(c, 0x30AC, 0x30C2) && c % 2 == 0) return c - 1;              // katakana, same layout
    if (c == 0x30C5 || c == 0x30C7 || c == 0x30C9) return c - 1;
    if (in(c, 0x30D0, 0x30DD)) {
        const char32_t k = (c - 0x30D0) % 3;
        if (k != 2) return c - 1 - k;
    }
    if (in(c, 0x1EA0, 0x1EF9)) {   // Vietnamese letters with two marks
        const bool upper = (c % 2) == 0;
        char b;
        if (c <= 0x1EB7) b = 'a';
        else if (c <= 0x1EC7) b = 'e';
        else if (c <= 0x1ECB) b = 'i';
        else if (c <= 0x1EE3) b = 'o';
        else if (c <= 0x1EF1) b = 'u';
        else b = 'y';
        return static_cast<char32_t>(upper ? b - 32 : b);
    }
    return 0;
}

char32_t to_lower(char32_t c) {
    if (in(c, 'A', 'Z')) return c + 32;
    if (c < 0x80) return c;
    if (in(c, 0x00C0, 0x00DE) && c != 0x00D7) return c + 32;
    if (in(c, 0x0100, 0x0137) || in(c, 0x014A, 0x0177)) return (c % 2 == 0 && c != 0x0130) ? c + 1 : (c == 0x0130 ? 'i' : c);
    if (in(c, 0x0139, 0x0148) || in(c, 0x0179, 0x017E)) return (c % 2 == 1) ? c + 1 : c;
    if (c == 0x0178) return 0x00FF;
    if (c == 0x01A0 || c == 0x01AF) return c + 1;
    if (in(c, 0x0391, 0x03A9) && c != 0x03A2) return c + 32;
    if (c == 0x0386) return 0x03AC;
    if (in(c, 0x0388, 0x038A)) return c + 37;
    if (c == 0x038C) return 0x03CC;
    if (c == 0x038E || c == 0x038F) return c + 63;
    if (c == 0x03AA || c == 0x03AB) return c + 32;
    if (in(c, 0x0410, 0x042F)) return c + 32;
    if (in(c, 0x0400, 0x040F)) return c + 80;
    if (in(c, 0x0460, 0x0481) || in(c, 0x048A, 0x04BF) || in(c, 0x04D0, 0x052F)) return c % 2 == 0 ? c + 1 : c;
    if (in(c, 0x1E00, 0x1E95) || in(c, 0x1EA0, 0x1EFF)) return c % 2 == 0 ? c + 1 : c;
    if (in(c, 0xFF21, 0xFF3A)) return c + 32;   // fullwidth A-Z
    return c;
}

}  // namespace

WordPieceTokenizer::WordPieceTokenizer(const json::Value& cfg) {
    if (cfg.get_string("type", "wordpiece") != "wordpiece") throw std::runtime_error("tokenizer: only \"wordpiece\" is supported");
    const json::Value& vocab = cfg.at("vocab");
    for (size_t i = 0; i < vocab.size(); ++i) vocab_.emplace(vocab[i].as_string(), static_cast<int64_t>(i));
    lowercase_ = cfg.get_bool("lowercase", true);
    const json::Value* sa = cfg.find("strip_accents");
    strip_accents_ = (sa == nullptr || sa->is_null()) ? lowercase_ : sa->as_bool();   // HF: follows lowercase when unset
    chinese_ = cfg.get_bool("tokenize_chinese_chars", true);
    max_length = static_cast<size_t>(cfg.get_number("max_length", 512));
    auto id_of = [&](const char* key, const char* fallback) {
        const std::string tok = cfg.get_string(key, fallback);
        auto it = vocab_.find(tok);
        if (it == vocab_.end()) throw std::runtime_error(std::string("tokenizer: ") + key + " \"" + tok + "\" is not in the vocabulary");
        return it->second;
    };
    unk_ = cfg.get_string("unk_token", "[UNK]");
    unk_id = id_of("unk_token", "[UNK]");
    cls_id = id_of("cls_token", "[CLS]");
    sep_id = id_of("sep_token", "[SEP]");
    pad_id = id_of("pad_token", "[PAD]");
    if (max_length < 2) throw std::runtime_error("tokenizer: max_length must be >= 2");
}

std::vector<std::string> WordPieceTokenizer::pieces(const std::string& word) const {
    const std::vector<char32_t> chars = decode_utf8(word);
    if (chars.size() > 100) return {unk_};   // HF's max_input_chars_per_word
    std::vector<std::string> out;
    size_t start = 0;
    while (start < chars.size()) {
        size_t end = chars.size();
        std::string found;
        while (start < end) {
            std::string sub = start > 0 ? "##" : "";
            for (size_t i = start; i < end; ++i) append_utf8(sub, chars[i]);
            if (vocab_.count(sub)) { found = std::move(sub); break; }
            --end;
        }
        if (found.empty()) return {unk_};   // a word that can't be built is one unknown token
        out.push_back(std::move(found));
        start = end;
    }
    return out;
}

std::vector<std::string> WordPieceTokenizer::tokenize(const std::string& text) const {
    // Normalise (same order as Hugging Face's BertNormalizer), splitting into words as we go.
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&] { if (!cur.empty()) { words.push_back(cur); cur.clear(); } };
    for (char32_t c : decode_utf8(text)) {
        if (c == 0 || c == 0xFFFD || is_control(c)) continue;
        if (is_whitespace(c)) { flush(); continue; }
        if (chinese_ && is_chinese(c)) { flush(); std::string w; append_utf8(w, c); words.push_back(w); continue; }
        if (strip_accents_) {
            if (is_combining_mark(c)) continue;
            if (in(c, 0xAC00, 0xD7A3)) {   // Hangul syllable -> its jamo (as Unicode NFD does)
                const char32_t i = c - 0xAC00;
                append_utf8(cur, 0x1100 + i / 588);
                append_utf8(cur, 0x1161 + (i % 588) / 28);
                if (i % 28) append_utf8(cur, 0x11A7 + i % 28);
                continue;
            }
            if (char32_t base = strip_accent(c)) c = base;
        }
        if (lowercase_) c = to_lower(c);
        if (is_punctuation(c)) { flush(); std::string w; append_utf8(w, c); words.push_back(w); continue; }
        append_utf8(cur, c);
    }
    flush();
    std::vector<std::string> out;
    for (const std::string& w : words)
        for (std::string& p : pieces(w)) out.push_back(std::move(p));
    return out;
}

std::vector<int64_t> WordPieceTokenizer::encode(const std::string& text) const {
    std::vector<int64_t> ids{cls_id};
    for (const std::string& p : tokenize(text)) {
        if (ids.size() + 1 >= max_length) break;   // keep room for [SEP]
        auto it = vocab_.find(p);
        ids.push_back(it == vocab_.end() ? unk_id : it->second);
    }
    ids.push_back(sep_id);
    return ids;
}

Tensor TextEncoder::encode_batch(const std::vector<std::string>& texts) const {
    std::vector<std::vector<int64_t>> all;
    size_t longest = min_length;
    for (const std::string& t : texts) {
        all.push_back(encode(t));
        longest = std::max(longest, all.back().size());
    }
    Tensor out({static_cast<int64_t>(texts.size()), static_cast<int64_t>(longest)}, static_cast<float>(pad_id));
    for (size_t i = 0; i < all.size(); ++i)
        for (size_t j = 0; j < all[i].size(); ++j) out[static_cast<int64_t>(i * longest + j)] = static_cast<float>(all[i][j]);
    return out;
}

ByteTokenizer::ByteTokenizer(const json::Value& cfg) {
    max_length = static_cast<size_t>(cfg.get_number("max_length", 256));
    min_length = static_cast<size_t>(cfg.get_number("min_length", 1));
    lowercase = cfg.get_bool("lowercase", false);
    pad_id = 0;
    if (max_length < 1) throw std::runtime_error("tokenizer: max_length must be >= 1");
}

std::vector<int64_t> ByteTokenizer::encode(const std::string& text) const {
    std::vector<int64_t> ids;
    ids.reserve(std::min(text.size(), max_length));
    for (char ch : text) {
        if (ids.size() >= max_length) break;
        unsigned char c = static_cast<unsigned char>(ch);
        if (lowercase && c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + 32);
        ids.push_back(static_cast<int64_t>(c) + 1);
    }
    return ids;
}

std::unique_ptr<TextEncoder> make_text_encoder(const json::Value& cfg) {
    const std::string type = cfg.get_string("type", "wordpiece");
    if (type == "wordpiece") return std::make_unique<WordPieceTokenizer>(cfg);
    if (type == "bytes") return std::make_unique<ByteTokenizer>(cfg);
    throw std::runtime_error("tokenizer: unknown type \"" + type + "\" (wordpiece, bytes)");
}

}  // namespace nn
