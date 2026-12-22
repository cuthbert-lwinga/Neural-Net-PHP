# glnn: a small, fast neural-network library in C++

Train in Python (PyTorch, e.g. on Kaggle), export to a `.gnn` file, and run it from C++ with no
Python on the machine. Small dense networks can also be trained directly in C++.

Started from the *Neural Networks from Scratch* design (input → layer → layer → … → output) and rebuilt
for speed and correctness. It runs dense networks, convolutional networks (CNNs) and recurrent networks
(LSTM, GRU, RNN) trained in PyTorch; dense networks can also be trained in C++.

## Pretrained models

`models/README.md` lists the model zoo: ten ready-to-run models, all under clearly permissive
licenses (Apache-2.0 / MIT, or trained by us on CC BY / public-domain / synthetic data):

| | |
|---|---|
| text | `minilm_l6`, `bge_small_en` (sentence embeddings), `toxicity` (Detoxify), `lang_id` (32 languages), `spam` |
| images | `blazeface` (faces + landmarks), `ocr_line` (printed text), `photo_quality` (blurry/dark/overexposed), `doodle` (40 sketches) |
| sensors | `har` (walking / stairs / sitting / standing / lying from phone accelerometer + gyroscope) |

```sh
python3 python/glnn_zoo.py list
python3 python/glnn_zoo.py download toxicity          # checks SHA-256, fetches its test files too
printf 'you are an idiot\nhave a nice day\n' | build/release/glnn text models/toxicity.gnn
build/release/glnn check models/toxicity.gnn models/toxicity_test.gnn   # same answers as PyTorch
```

`kaggle/model_zoo.py` builds every model from scratch on Kaggle (`python3 kaggle/build_kernel.py zoo`).

## Build and test

```sh
git submodule update --init      # Eigen 3.4 (header-only, MPL2), in third_party/eigen
make -j                          # build/release/{libglnn.a, glnn, spiral, tests}
make test                        # C++ tests + Python<->C++ interop tests
make BUILD=debug test            # same, under address/undefined-behaviour sanitizers
```

Needs a C++17 compiler (GCC 9+ / Clang 10+) and `make`. `make NATIVE=0` builds a portable binary.

## Use a PyTorch model

```python
# on Kaggle (or anywhere with torch), next to python/glnn_format.py and python/export_pytorch.py
from export_pytorch import export_model, export_test_vectors
deploy = torch.nn.Sequential(*trained_net, torch.nn.Softmax(dim=-1))   # outputs probabilities
export_model(deploy, "model.gnn", input_shape=[-1, 64], metadata={"task": "digits"})
export_test_vectors(deploy, "model_test.gnn", X_test[:256])
```

```sh
build/release/glnn info  model.gnn                   # layers, shapes, parameters, metadata
build/release/glnn check model.gnn model_test.gnn    # C++ output must match PyTorch
echo "0.1,0.5,..." | build/release/glnn predict model.gnn
build/release/glnn bench model.gnn --batch 64
```

```cpp
#include "glnn/glnn.h"
glnn::Model model = glnn::Model::load("model.gnn");
glnn::Tensor x({1, 64}, features);              // [batch, features]
glnn::Tensor probs = model.predict(x);
```

`export_model` reads the model with torch.fx, so ordinary `nn.Module` classes with shortcuts and
branches work, as well as `nn.Sequential`: ResNet, MobileNetV2/V3 and EfficientNet from torchvision
export unchanged (`export_model(torchvision.models.resnet18(weights="DEFAULT"), "r18.gnn", [-1, 3, -1, -1])`).

Supported PyTorch modules:

| | |
|---|---|
| dense | `Linear`, `Dropout`, `Flatten`, `Identity` |
| activations | `ReLU`, `ReLU6`, `LeakyReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Hardswish`, `Hardsigmoid`, `Softmax` |
| CNN | `Conv1d`, `Conv2d` (stride, padding, dilation, groups, depthwise), `MaxPool1d/2d`, `AvgPool1d/2d`, `AdaptiveAvgPool1d/2d`, `AdaptiveMaxPool1d/2d`, `BatchNorm1d/2d` (folded into the conv) |
| sequences | `Embedding`, `LSTM`, `GRU`, `RNN` (any layers, bidirectional), `LayerNorm`, `LastStep` |
| in `forward` | `+ - * /` (broadcasting, or with numbers), `torch.cat`, `chunk`, `split`, slicing (`x[:, :4]`, `x[..., 2:]`, `x[:, -1]`), `flatten`, `view`/`reshape`, `permute`, `transpose`, `unsqueeze`/`squeeze`, `mean(dims)`, `exp`, `F.interpolate`, `nn.Upsample`, `F.adaptive_*_pool`, `F.relu` & co., buffers and parameters as constants |

`view`/`reshape` sizes other than the batch are fixed at export, so export such models at the input
size they will run at.

### Text: BERT, MiniLM, DistilBERT

```python
from transformers import AutoModel, AutoTokenizer
from export_pytorch import export_transformer, export_text_test_vectors
name = "sentence-transformers/all-MiniLM-L6-v2"
tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name)
export_transformer(model, tok, "minilm.gnn", pooling="mean", normalize=True, max_length=256)
```

The vocabulary goes into the file and C++ tokenizes (WordPiece, matching Hugging Face):

```sh
printf 'grilled chicken\nbanana bread\n' | build/release/glnn text minilm.gnn   # one embedding per line
```
```cpp
glnn::Model m = glnn::Model::load("minilm.gnn");
glnn::WordPieceTokenizer tok(m.tokenizer_config);
glnn::Tensor emb = m.predict(tok.encode_batch({"grilled chicken", "banana bread"}));   // [2, 384]
```

`*ForSequenceClassification` models export with their classification head (outputs logits).

### Detection

Detectors output decoded boxes `[batch, boxes, 5 + classes]` (see docs/FORMAT.md); C++ does the image
loading (JPEG/PNG/BMP via stb_image), letterboxing, scoring, NMS and mapping back to the image:

```sh
build/release/glnn detect shapes_det.gnn photo.jpg --conf 0.3 --iou 0.5   # one JSON line per box
```
```cpp
glnn::Detector det(glnn::Model::load("shapes_det.gnn"));
for (const glnn::Detection& d : det.detect(glnn::load_image("photo.jpg")))
    std::printf("%s %.2f %.0f,%.0f,%.0f,%.0f\n", det.labels[d.cls].c_str(), d.score, d.x1, d.y1, d.x2, d.y2);
```

Face/landmark models add keypoint columns (see docs/FORMAT.md); `glnn detect` prints them by name.

### Image classifiers and OCR

```sh
build/release/glnn classify photo_quality.gnn photo.jpg --top 3    # metadata.classify: preprocess + labels
build/release/glnn ocr ocr_line.gnn price_tag.png                  # one cropped line of printed text
```
```cpp
glnn::ImageClassifier clf(glnn::Model::load("doodle.gnn"));
auto top = clf.classify(glnn::load_image("drawing.png"), 3);       // labels: clf.labels[top[0].cls]
glnn::TextLineReader ocr(glnn::Model::load("ocr_line.gnn"));
std::string text = ocr.read(glnn::load_image("line.png")).text;
```

Small text models trained from raw bytes (`lang_id`, `spam`) use a byte tokenizer, so `glnn text` and
`glnn::make_text_encoder(model.tokenizer_config)` work the same way for them as for BERT models.

`kaggle/parity_check.py` has a complete small YOLOX-style detector (CSP blocks, SPPF, PAN neck,
decoupled heads) trained from scratch, a starting point for real detectors. Use Apache/MIT-licensed
detector designs (YOLOX, SSD, your own); Ultralytics YOLO code and weights are AGPL.

PyTorch's LSTM/GRU/RNN return `(output, state)`, which `nn.Sequential` can't pass along, so build
with the drop-in versions in `export_pytorch` (normal PyTorch modules, `batch_first=True`):

```python
from export_pytorch import LSTM, GRU, LastStep
model = nn.Sequential(nn.Embedding(1000, 64), LSTM(64, 128, num_layers=2), LastStep(), nn.Linear(128, 5))
# ...train as usual...
export_model(nn.Sequential(*model, nn.Softmax(dim=-1)), "text.gnn", input_shape=[-1, -1])  # any length
```

The exporter refuses anything else rather than writing a file that would run wrongly. CNN,
sequence, graph and transformer layers run trained models only; training them in C++ isn't
supported (train in PyTorch). Dense chains can still be trained in C++.

`kaggle/` holds the parity check that trains real models on Kaggle and exports them, to prove C++ and
PyTorch agree: `python3 kaggle/build_kernel.py && kaggle kernels push -p kaggle/kernel`, then
`kaggle kernels output cuthbertlwinga/glnn-parity-check -p build/kaggle` and `python3 kaggle/verify.py build/kaggle`.

## Train in C++

```cpp
using namespace glnn;
auto [X, y] = data::spiral(12000, 3);
Model m;
m.add<Dense>(2, 128, DenseRegularization{0, 5e-4, 0, 5e-4});
m.add<ReLU>();
m.add<Dropout>(0.1f);
m.add<Dense>(128, 3);
m.add<Softmax>();
m.set(std::make_unique<CategoricalCrossentropy>(), std::make_unique<Adam>(0.005, 1e-4),
      std::make_unique<CategoricalAccuracy>());
TrainOptions o; o.epochs = 30; o.batch_size = 128;
m.train(X, y, o);
m.save("spiral.gnn");
```

Trainable layers: `Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Linear`, `Dropout`,
`Flatten`, and `Activation` (ReLU6, SiLU, GELU, Hardswish, Hardsigmoid).
Losses: categorical and binary cross-entropy, mean squared and mean absolute error.
Optimizers: SGD (with momentum), Adagrad, RMSprop, Adam, all with learning-rate decay.
Metrics: categorical, binary and regression accuracy.

## Layout

```
include/glnn/   public headers (glnn.h includes everything; conv.h = CNN, recurrent.h = RNN,
                graph.h = shortcuts/branches, transformer.h + tokenizer.h = text, detect.h = images, detection,
                classification, ocr.h = text-line reading)
third_party/    eigen (submodule), stb/stb_image.h (public domain image loader)
src/            library
tools/glnn.cpp  command-line tool
examples/       spiral demo
tests/          C++ tests (tests.cpp) and Python interop tests (interop.py)
python/         glnn_format.py (stdlib reader/writer), export_pytorch.py, glnn_zoo.py (model downloads)
models/         zoo.json (catalogue: URLs, SHA-256, licenses) and README.md (model cards)
kaggle/         PyTorch parity check (parity_check.py), model zoo builder (model_zoo.py), verifier (verify.py),
                release catalogue maker (make_zoo_release.py)
docs/FORMAT.md  .gnn file format
```

## Threads

One pool of worker threads starts once and is shared. Matrix multiplies are split across it when
they are big enough to gain from it; small ones stay on one thread. Set `GLNN_THREADS=N` to choose
the count (default: all hardware threads). A `Model` keeps working buffers, so use one copy per
thread when serving requests in parallel.

## Roadmap

1. ~~Clean-up, fixes, tests~~ · ~~tensors, threading, model files, PyTorch export~~ (Phase 0-1)
2. ~~CNN: convolution, pooling, batch-norm folded at export~~ (Phase 2)
3. ~~RNN: embedding, LSTM, GRU~~ (Phase 3)
4. ~~Graphs (ResNet, MobileNet, EfficientNet), detection, BERT-family transformers + tokenizer~~
5. ~~Model zoo: 10 permissively licensed pretrained models, OCR, classifiers, face landmarks~~
6. Text detection (find lines for OCR), YOLOX trained on permissive data, RoBERTa/BPE tokenizer
7. Serving: long-running local service with models loaded once
8. Training CNN/RNN layers in C++ (backward passes)

## License

Apache-2.0 (see LICENSE). Third-party code and model attributions are in NOTICE; each zoo model's
license is in models/README.md.
