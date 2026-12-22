// WordPiece tokenizer (BERT, MiniLM, DistilBERT), matching Hugging Face's BertTokenizer for
// Latin, Greek, Cyrillic and CJK text: clean-up, CJK spacing, accent stripping and lower-casing
// (for uncased models), splitting on whitespace and punctuation, then greedy longest-match
// WordPiece with "##" continuations. Other scripts that need full Unicode decomposition
// (e.g. Korean Hangul) may split differently.
//
// The settings and vocabulary live in the model file's "tokenizer" section:
//   {"type": "wordpiece", "vocab": [...], "lowercase": true, "strip_accents": true,
//    "tokenize_chinese_chars": true, "unk_token": "[UNK]", "cls_token": "[CLS]",
//    "sep_token": "[SEP]", "pad_token": "[PAD]", "max_length": 512}
#pragma once

#include "neuralnet/json.h"
#include "neuralnet/tensor.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nn {

// Turns texts into the [batch, tokens] id tensor a text model takes. make_text_encoder() picks the
// implementation from the model file's "tokenizer" section ("type": "wordpiece" or "bytes").
class TextEncoder {
public:
    virtual ~TextEncoder() = default;
    virtual std::vector<int64_t> encode(const std::string& text) const = 0;
    // Several texts as one [batch, longest] tensor, padded with the pad id (what the models take).
    virtual Tensor encode_batch(const std::vector<std::string>& texts) const;
    int64_t pad_id = 0;
    size_t min_length = 1;   // pad batches to at least this many tokens
};

std::unique_ptr<TextEncoder> make_text_encoder(const json::Value& config);

// UTF-8 bytes as ids: id = byte + 1 (0 is padding), truncated to max_length. For small models
// trained from scratch on raw text (language detection, spam): no vocabulary needed.
//   {"type": "bytes", "max_length": 256, "min_length": 8, "lowercase": false}
class ByteTokenizer : public TextEncoder {
public:
    explicit ByteTokenizer(const json::Value& config);
    std::vector<int64_t> encode(const std::string& text) const override;
    size_t max_length = 256;
    bool lowercase = false;   // ASCII letters only
};

class WordPieceTokenizer : public TextEncoder {
public:
    explicit WordPieceTokenizer(const json::Value& config);

    // Word pieces of one text (no [CLS]/[SEP]).
    std::vector<std::string> tokenize(const std::string& text) const;
    // [CLS] pieces... [SEP] as ids, truncated to max_length.
    std::vector<int64_t> encode(const std::string& text) const override;

    int64_t cls_id = 0, sep_id = 0, unk_id = 0;
    size_t max_length = 512;
    size_t vocab_size() const { return vocab_.size(); }

private:
    std::unordered_map<std::string, int64_t> vocab_;
    std::vector<std::string> pieces(const std::string& word) const;
    bool lowercase_ = true, strip_accents_ = true, chinese_ = true;
    std::string unk_;
};

}  // namespace nn
