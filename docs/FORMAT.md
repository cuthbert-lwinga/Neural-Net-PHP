# .nnp file format (version 1)

One container for **models** and **test vectors**: a JSON header plus named float32 tensors.
Written by C++ (`include/neuralnet/format.h`) and by Python (`python/nnp_format.py`, standard library only).

## Bytes

| Offset | Size | Content |
|---|---|---|
| 0 | 4 | magic `NNPF` (files from before the rename start with `GLNN`; readers accept both) |
| 4 | 4 | format version, uint32 little-endian (currently 1) |
| 8 | 8 | header length in bytes, uint64 little-endian |
| 16 | header length | header, UTF-8 JSON object |
| … | | zero padding up to the next multiple of 64 → **blob start** |
| blob start | `blob_size` | tensor data, float32 little-endian, each tensor starting on a 64-byte boundary (relative to blob start) |

## Header keys written by the container

```json
"tensors": {
  "layer0.weight": {"dtype": "float32", "shape": [64, 128], "offset": 0, "nbytes": 32768}
},
"blob_size": 33280,
"blob_crc32": 1234567890
```

`blob_crc32` is the standard CRC-32 (`zlib.crc32`) of the whole blob. Readers check the magic,
version, header length, every tensor's bounds and the checksum before using anything.

## Model files (`"format": "nnp-model"`)

```json
{
  "format": "nnp-model",
  "producer": "neuralnet export_pytorch 0.4.0 (torch 2.x)",
  "input_shape": [-1, 64],
  "layers": [
    {"type": "dense", "name": "layer0", "in_features": 64, "out_features": 128,
     "weight": "layer0.weight", "bias": "layer0.bias"},
    {"type": "relu"},
    {"type": "dropout", "rate": 0.2},
    {"type": "dense", "name": "layer3", "in_features": 128, "out_features": 10,
     "weight": "layer3.weight", "bias": "layer3.bias"},
    {"type": "softmax"}
  ],
  "metadata": {"task": "anything you like"}
}
```

`input_shape` uses `-1` for the batch dimension. It is optional, but when present the loader checks
every layer accepts it.

### Layer types

Layouts follow PyTorch: images are `[batch, channels, height, width]`, 1-D signals
`[batch, channels, length]`, sequences `[batch, time, features]`. Window settings (`kernel_size`,
`stride`, `padding`, `dilation`) are lists of 2 numbers for 2-D layers and 1 for 1-D layers.

**Dense networks**

| type | settings | tensors | notes |
|---|---|---|---|
| `dense` | `in_features`, `out_features`, optional `weight_l1`, `weight_l2`, `bias_l1`, `bias_l2` | `weight` [in, out], `bias` [out] | y = x · W + b on the **last** dimension. **W is [in, out]**: PyTorch's [out, in] is transposed on export |
| `relu`, `relu6`, `sigmoid`, `tanh`, `silu`, `gelu`, `gelu_tanh`, `hardsigmoid`, `hardswish` | | | element-wise, PyTorch's formulas |
| `leaky_relu` | `negative_slope` (default 0.01) | | |
| `softmax` | | | over the last dimension |
| `linear` | | | identity (PyTorch `nn.Identity`) |
| `dropout` | `rate` | | only active while training |
| `flatten` | | | [batch, …] → [batch, product of the rest] |

**Convolutional networks** (run only; not trainable in C++ yet)

| type | settings | tensors | notes |
|---|---|---|---|
| `conv2d`, `conv1d` | `in_channels`, `out_channels`, `kernel_size`, `stride`, `padding`, `dilation`, `groups` | `weight` [out, in/groups, kh, kw] (1-D: [out, in/groups, k]), `bias` [out] | zero padding; same weight layout as PyTorch |
| `max_pool2d`, `max_pool1d` | `kernel_size`, `stride`, `padding`, `dilation`, `ceil_mode` | | padding is ignored, as in PyTorch |
| `avg_pool2d`, `avg_pool1d` | `kernel_size`, `stride`, `padding`, `ceil_mode`, `count_include_pad` | | PyTorch's divisor rules |
| `adaptive_avg_pool2d/1d`, `adaptive_max_pool2d/1d` | `output_size` | | output size 1 = global pooling |
| `batch_norm` | `channels` | `scale` [C], `shift` [C] | y = x · scale + shift over dimension 1. Usually folded into the convolution at export instead |
| `layer_norm` | `features`, `eps` | `weight` [F], `bias` [F] | over the last dimension |

**Sequence models** (run only; not trainable in C++ yet)

| type | settings | tensors | notes |
|---|---|---|---|
| `embedding` | `num_embeddings`, `embedding_dim` | `weight` [num, dim] | input holds token ids as whole numbers: [batch, …] → [batch, …, dim] |
| `lstm`, `gru`, `rnn` | `input_size`, `hidden_size`, `num_layers`, `bidirectional`; `rnn` also `nonlinearity` (`tanh`/`relu`) | per layer k: `weight_ih_lk`, `weight_hh_lk`, `bias_ih_lk`, `bias_hh_lk`, plus `…_reverse` when bidirectional | PyTorch's names, layouts and gate order (LSTM i,f,g,o; GRU r,z,n). [batch, time, in] → [batch, time, hidden × directions]; the state starts at zero |
| `last_step` | | | [batch, time, F] → [batch, F] |

**Graphs: shortcuts and branches** (run only)

By default each layer reads the previous layer's output. A layer may instead name its inputs:
`"inputs": [3, 7]` reads the outputs of layers 3 and 7 (`-1` = the model input). Inputs must be
earlier layers; the last layer's output is the model's output. Files without `inputs` are plain chains.

| type | settings | tensors | notes |
|---|---|---|---|
| `add`, `sub`, `mul`, `div` | | | element-wise with NumPy/PyTorch broadcasting; `add` takes 2 or more inputs |
| `affine` | `scale`, `shift` | | y = x · scale + shift (numbers in the model, e.g. `x * 0.5`, `1 - x`) |
| `concat` | `axis` | | joins its inputs along `axis` (not 0) |
| `slice` | `axis`, `start`, `end` (`null` = to the end), `step` | | Python slicing rules, negative indices allowed |
| `reshape` | `shape` | | non-batch sizes, one may be -1 |
| `permute` | `dims` | | `dims[0]` must be 0 (the batch stays first) |
| `flatten` | optional `start_dim` (1), `end_dim` (-1) | | merges dimensions `start_dim..end_dim` |
| `mean` | `dims`, `keepdim` | | average over the listed dimensions (not 0) |
| `exp` | | | element-wise |
| `upsample` | `mode` (`nearest`/`bilinear`), `scale_factor` [h, w] **or** `size` [h, w], `align_corners` | | PyTorch's `F.interpolate` coordinates for 2-D images |
| `pad` | `pads` ([before, after] per dimension from dimension 1), `value` | | constant padding (`F.pad`, mode constant) |
| `constant` | | `value` | ignores its input and outputs `value` (buffers such as anchor grids); broadcasts against batched tensors |

**Text encoders** (run only)

| type | settings | tensors | notes |
|---|---|---|---|
| `bert` | `vocab_size`, `hidden_size`, `num_layers`, `num_heads`, `intermediate_size`, `max_positions`, `type_vocab_size` (0 = none, as in DistilBERT), `layer_norm_eps`, `activation` (`gelu`/`gelu_tanh`/`relu`), `pad_id`, `pooling` (`none`/`cls`/`mean`), `normalize` | `word_embeddings`, `position_embeddings`, `token_type_embeddings`, `emb_ln_weight/bias`; per block k: `lk.q/k/v/o_weight/bias`, `lk.ln1_weight/bias`, `lk.ffn1/ffn2_weight/bias`, `lk.ln2_weight/bias` (linear weights in PyTorch's [out, in] layout) | BERT / MiniLM / DistilBERT encoder (post-LayerNorm). Input: token ids [batch, tokens]; positions holding `pad_id` are masked out of attention and mean pooling. Output [batch, tokens, hidden], or [batch, hidden] when pooled; `normalize` L2-normalises the pooled vector |

A text model's header also has a `"tokenizer"` object that C++ uses to turn text into ids:

```json
"tokenizer": {"type": "wordpiece", "vocab": ["[PAD]", "..."], "lowercase": true, "strip_accents": null,
              "tokenize_chinese_chars": true, "unk_token": "[UNK]", "cls_token": "[CLS]",
              "sep_token": "[SEP]", "pad_token": "[PAD]", "max_length": 256}
```

Small models trained from scratch on raw text use `{"type": "bytes", "max_length": 256, "min_length": 1,
"lowercase": false}` instead: each UTF-8 byte becomes id byte + 1, and 0 is padding.

`strip_accents: null` follows `lowercase`, as in Hugging Face. Texts become `[CLS] pieces… [SEP]`,
truncated to `max_length`, and a batch is padded with the pad id.

**Detectors** keep their settings in `metadata.detection`:

```json
"detection": {"preprocess": {"size": [416, 416], "resize": "letterbox", "pad_value": 114, "scale": 0.00392157,
                             "mean": [0, 0, 0], "std": [1, 1, 1], "channels": "rgb"},
              "labels": ["circle", "square"], "conf": 0.3, "iou": 0.5, "max_det": 300}
```

The model outputs `[batch, boxes, 5 + classes + 2 × keypoints]`: centre x, centre y, width, height in
input pixels, objectness, class probabilities, then keypoint x, y pairs when `"keypoints": K` is set
(name them with `"keypoint_names"`). The decode from grid cells/anchors happens inside the model. C++
scores each box as objectness × best class probability, drops those under `conf`, runs per-class
non-maximum suppression (torchvision's rule: drop when IoU > `iou`), and maps boxes back to the
original image. `letterbox` scales the image to fit, keeping its shape, at the top-left corner and
fills the rest with `pad_value`; `stretch` resizes to `size` exactly. Resizing is bilinear with
PyTorch's `F.interpolate(align_corners=False)` maths, or with `"filter": "area"` like
`F.interpolate(mode="area")` (averages the source pixels, better for big downscales), then
`(pixel · scale − mean) / std`.

**Image classifiers** keep the same `preprocess` settings in `metadata.classify`, with `labels`.

**Text-line readers (OCR)** keep their settings in `metadata.ocr`:
`{"height": 32, "charset": ["a", ...], "blank": 0, "mean": 0.5, "std": 0.5, "min_width": 32, "max_width": 2048}`.
The model takes `[1, 1, height, width]` (grey = 0.299 R + 0.587 G + 0.114 B, resized to `height`
keeping the shape, then `(pixel / 255 − mean) / std`) and outputs `[1, steps, 1 + characters]`;
class 0 is the CTC blank, class i is `charset[i − 1]`. Decoding takes the best class per step,
merges repeats and drops blanks.

**Networks trained in PHP** (`Network::save()`) keep how they were trained in `metadata.training`, so
`Network::load()` can keep training them:
`{"loss": "categorical_crossentropy", "optimizer": {"type": "adam", "learning_rate": 0.001, ...}, "accuracy": "categorical"}`
(the optimizer's running state isn't saved). `TextClassifier` files add
`{"kind": "text_classifier", "labels": [...], "embeddings": "minilm"}`.

Sizes in `input_shape` other than the batch may also be `-1` (any image size, any sequence length).

Unknown layer types are rejected with a clear error, so an older reader never silently runs a model
it doesn't understand. New layers add new types; the version number only changes if the byte
layout does.

## Test-vector files (`"format": "nnp-test"`)

```json
{"format": "nnp-test", "input": "input", "expected": "expected", "tolerance": 1e-5}
```

with tensors `input` and `expected`. `neuralnet check MODEL TEST` runs the model on `input` and passes if
every output is within `tolerance` of `expected`.

Other kinds, set by `"kind"`:

| kind | tensors / keys | what `neuralnet check` does |
|---|---|---|
| (text) | `"texts": [...]`, `expected_ids`, `expected` | tokenizes the texts in C++, checks the ids match exactly, then runs the model |
| `detections` | `input`, `expected_output`, `expected_detections` [K, 7 + 2 × keypoints] (image, x1, y1, x2, y2, score, class, keypoints); `conf`, `iou`, `max_det`, `keypoints`, `box_tolerance` | compares raw outputs, then the boxes left after scoring + NMS |
| `preprocess` | `"image": "file.png"` (next to the test file), `expected` | loads and prepares the image as the model's `detection` / `classify` preprocess says and compares the tensor |
| `ocr` | `"images": [...]`, `"expected_texts"`, `"expected_confidence"` | reads each image file with the model's OCR settings; the text must match exactly |
