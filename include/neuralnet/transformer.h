// Transformer text encoders of the BERT family (BERT, MiniLM, DistilBERT), with PyTorch /
// Hugging Face maths. Input: token ids [batch, tokens] as floats (see tokenizer.h); padding
// positions are the tokenizer's pad id and are masked out of attention and mean pooling.
// Output: [batch, tokens, hidden] (pooling "none"), or [batch, hidden] (pooling "cls" = first
// token, "mean" = average over real tokens, as sentence-transformers does), optionally L2-normalised.
//
// Runs trained models only (export with export_pytorch.export_transformer).
#pragma once

#include "neuralnet/layer.h"

namespace nn {

struct BertConfig {
    int64_t vocab_size = 0, hidden = 0, layers = 0, heads = 0, intermediate = 0, max_positions = 512;
    int64_t type_vocab = 2;        // 0 for DistilBERT (no token-type embeddings)
    double eps = 1e-12;
    std::string activation = "gelu";   // "gelu", "gelu_tanh" or "relu"
    int64_t pad_id = 0;
    std::string pooling = "none";      // "none", "cls" or "mean"
    bool normalize = false;
};

class Bert : public Layer {
public:
    explicit Bert(BertConfig config);
    static BertConfig config_from_json(const json::Value& e);

    std::string type() const override { return "bert"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Bert>(*this); }
    bool supports_training() const override { return false; }

    BertConfig cfg;
    Tensor word_embeddings, position_embeddings, token_type_embeddings, emb_ln_weight, emb_ln_bias;
    struct Block {
        // Linear weights in PyTorch's [out, in] layout.
        Tensor q_weight, q_bias, k_weight, k_bias, v_weight, v_bias, o_weight, o_bias;
        Tensor ln1_weight, ln1_bias;               // after attention
        Tensor ffn1_weight, ffn1_bias, ffn2_weight, ffn2_bias;
        Tensor ln2_weight, ln2_bias;               // after the feed-forward part
    };
    std::vector<Block> blocks;
};

}  // namespace nn
