# neuralnet 🧠⚡ yet again another ML library?? what is even this? lol

![Build](https://img.shields.io/badge/build-passing-brightgreen) ![C++17](https://img.shields.io/badge/C%2B%2B-17-blue) ![License](https://img.shields.io/badge/license-Apache--2.0-orange) ![Python at runtime](https://img.shields.io/badge/python%20at%20runtime-none-lightgrey)

![Neural Network GIF](docs/neural-network.gif)

**neuralnet** is a small, fast [neural-network](#glossary-) library in C++. Train in [PyTorch](#glossary-)
(your laptop, [Kaggle](#glossary-), wherever the GPUs are free), export to a single `.nnp` file, and
run it from C++ on a plain CPU. No Python, no GPU, no cloud bill, no 2 GB of dependencies. Small
dense networks can even train right here in C++, for the brave. 🦾

What it runs:

- 🥞 **Dense networks**: the classic "layer, layer, layer, answer".
- 🖼️ **[CNNs](#glossary-)**: ResNet, MobileNet, EfficientNet and your own image models, shortcuts and all.
- 🔁 **[RNNs](#glossary-)**: [LSTM](#glossary-), [GRU](#glossary-), RNN for text, time series and sensors.
- 📚 **[Transformers](#glossary-)**: BERT, MiniLM and DistilBERT from Hugging Face, with the [tokenizer](#glossary-) built in.
- 🎯 **[Detectors](#glossary-)**: YOLOX-style boxes, plus face landmarks.
- 🔤 **[OCR](#glossary-)**: it reads printed text lines.

Every one of these is checked against PyTorch. If C++ disagrees with PyTorch past the fifth decimal
place, a test fails and someone (me) gets sad. 😤

> **Coming from Neural-Net-PHP? 👋** Hi! This repository grew up. The PHP library got so jealous of
> its own C++ speed-up that it became C++ entirely. The original PHP library (MIT) lives on in the
> [`php-legacy`](https://github.com/cuthbert-lwinga/Neural-Net-PHP/tree/php-legacy) branch and the `v1.0.0` tag, and it is not offended.

## Table of contents 📚

- [Thirty-second tour 🏃](#thirty-second-tour-)
- [Pretrained models 🎁](#pretrained-models-)
- [Build and test 🛠️](#build-and-test-%EF%B8%8F)
- [Use a PyTorch model 🔥](#use-a-pytorch-model-)
  - [Text: BERT, MiniLM, DistilBERT 📚](#text-bert-minilm-distilbert-)
  - [Detection 🎯](#detection-)
  - [Image classifiers and OCR 🔤](#image-classifiers-and-ocr-)
  - [RNNs 🔁](#rnns-)
- [Train in C++ 🏋️](#train-in-c-%EF%B8%8F)
- [How fast? ⏱️](#how-fast-%EF%B8%8F)
- [Layout 🗂️](#layout-%EF%B8%8F)
- [Threads 🧵](#threads-)
- [Roadmap 🗺️](#roadmap-%EF%B8%8F)
- [Glossary 📖](#glossary-)
- [Acknowledgements 🙏🏿](#acknowledgements-)
- [License 📝](#license-)

## Thirty-second tour 🏃

```python
# 1. Train in PyTorch (anywhere), then:
export_model(my_model, "model.nnp", input_shape=[-1, 3, 224, 224])
```
```sh
# 2. Run it in C++. That's the whole trick.
neuralnet classify model.nnp cat.jpg
```

## Pretrained models 🎁

Ten ready-to-run models, all under clearly permissive licenses ([Apache-2.0 / MIT](#glossary-), or
trained by us on [CC BY](#glossary-) / public-domain / synthetic data), so you can use them in
commercial apps without calling a lawyer 👩‍⚖️. Every one is checked in C++ against PyTorch.
[`models/README.md`](models/README.md) has a card for each: what it's for, its license and credits,
and how well it does.

| model | what it does | how good |
|---|---|---|
| 💬 `minilm_l6` | [sentence embeddings](#glossary-) for search and "find similar" | same numbers as sentence-transformers |
| 💬 `bge_small_en` | stronger embeddings for search | same numbers as Hugging Face |
| 💬 `toxicity` | catches insults, threats, obscenity (Detoxify) | identical to the Detoxify library |
| 💬 `lang_id` | which of 32 languages is this? | 98.7% (97.3% on texts of 20 characters or fewer) |
| 💬 `spam` | spam or not, for short messages | 98.7% accuracy, 97.8% spam precision |
| 📷 `blazeface` | faces + eyes, nose, mouth, ears | Google MediaPipe's model, ~20 ms |
| 📷 `ocr_line` | reads a line of printed text | 97.3% of lines exactly right on a font it never saw |
| 📷 `photo_quality` | is this photo blurry, too dark or overexposed? | 99.7% on synthetic tests (fine-tune on real photos) |
| 📷 `doodle` | guesses your sketch out of 40 things | 94.2% first guess, 98.0% in the top 3 |
| 📱 `har` | walking / stairs / sitting / standing / lying, from phone sensors | 93.4% |

> 📦 The weights live in the [models-v1 release](https://github.com/cuthbert-lwinga/Neural-Net-PHP/releases/tag/models-v1)
> (700 MB in all, mostly the BERT-sized toxicity model; the small ones are under 15 MB). The download
> script fetches one model at a time and checks its SHA-256.

```sh
python3 python/nnp_zoo.py list
python3 python/nnp_zoo.py download toxicity          # checks SHA-256, fetches its test files too
printf 'you are an idiot\nhave a nice day\n' | build/release/neuralnet text models/toxicity.nnp
build/release/neuralnet check models/toxicity.nnp models/toxicity_test.nnp   # same answers as PyTorch
```

![neuralnet reading comments with the toxicity model](docs/gifs/toxicity.gif)

Real output, not a mock-up: "you are a complete idiot" scores 0.96 for *insult*, and "this burger
is killer" gets a clean bill of health. The burger is safe. 🍔

`kaggle/model_zoo.py` rebuilds every model from scratch on Kaggle (`python3 kaggle/build_kernel.py zoo`).

## Build and test 🛠️

```sh
git submodule update --init      # Eigen 3.4 (header-only, MPL2), in third_party/eigen
make -j                          # build/release/{libneuralnet.a, neuralnet, spiral, tests}
make test                        # C++ tests + Python<->C++ interop tests
make BUILD=debug test            # same, under address/undefined-behaviour sanitizers 🧯
```

Needs a C++17 compiler (GCC 9+ / Clang 10+) and `make`. `make NATIVE=0` builds a portable binary.
The [sanitizer](#glossary-) build exists because memory bugs are like cockroaches: you never see
just one. 🪳

## Use a PyTorch model 🔥

```python
# on Kaggle (or anywhere with torch), next to python/nnp_format.py and python/export_pytorch.py
from export_pytorch import export_model, export_test_vectors
deploy = torch.nn.Sequential(*trained_net, torch.nn.Softmax(dim=-1))   # outputs probabilities
export_model(deploy, "model.nnp", input_shape=[-1, 64], metadata={"task": "digits"})
export_test_vectors(deploy, "model_test.nnp", X_test[:256])
```

```sh
build/release/neuralnet info  model.nnp                   # layers, shapes, parameters, metadata
build/release/neuralnet check model.nnp model_test.nnp    # C++ output must match PyTorch ✅
echo "0.1,0.5,..." | build/release/neuralnet predict model.nnp
build/release/neuralnet bench model.nnp --batch 64
```

```cpp
#include "neuralnet/neuralnet.h"
nn::Model model = nn::Model::load("model.nnp");
nn::Tensor x({1, 64}, features);              // [batch, features]
nn::Tensor probs = model.predict(x);
```

`export_model` reads your model with [torch.fx](#glossary-), so ordinary `nn.Module` classes with
[shortcuts](#glossary-) and branches work, not just `nn.Sequential`. ResNet, MobileNetV2/V3 and
EfficientNet from torchvision export unchanged:
`export_model(torchvision.models.resnet18(weights="DEFAULT"), "r18.nnp", [-1, 3, -1, -1])`.

Supported PyTorch modules:

| | |
|---|---|
| dense | `Linear`, `Dropout`, `Flatten`, `Identity` |
| [activations](#glossary-) | `ReLU`, `ReLU6`, `LeakyReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Hardswish`, `Hardsigmoid`, `Softmax` |
| CNN | `Conv1d`, `Conv2d` (stride, padding, dilation, groups, depthwise), `MaxPool1d/2d`, `AvgPool1d/2d`, `AdaptiveAvgPool1d/2d`, `AdaptiveMaxPool1d/2d`, `BatchNorm1d/2d` ([folded](#glossary-) into the conv) |
| sequences | `Embedding`, `LSTM`, `GRU`, `RNN` (any layers, bidirectional), `LayerNorm`, `LastStep` |
| in `forward` | `+ - * /` (broadcasting, or with numbers), `torch.cat`, `chunk`, `split`, slicing (`x[:, :4]`, `x[..., 2:]`, `x[:, -1]`), `flatten`, `view`/`reshape`, `permute`, `transpose`, `unsqueeze`/`squeeze`, `mean(dims)`, `exp`, `F.pad`, `F.interpolate`, `nn.Upsample`, `F.adaptive_*_pool`, `F.relu` & co., buffers and parameters as constants |

`view`/`reshape` sizes other than the batch are fixed at export, so export such models at the input
size they will run at.

The exporter refuses anything it doesn't understand rather than writing a file that would quietly
give wrong answers. It's picky because it cares. 💅

### Text: BERT, MiniLM, DistilBERT 📚

```python
from transformers import AutoModel, AutoTokenizer
from export_pytorch import export_transformer, export_text_test_vectors
name = "sentence-transformers/all-MiniLM-L6-v2"
tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name)
export_transformer(model, tok, "minilm.nnp", pooling="mean", normalize=True, max_length=256)
```

The vocabulary goes into the file and C++ does the tokenizing ([WordPiece](#glossary-), matching
Hugging Face down to accents, Chinese characters and Korean):

```sh
printf 'grilled chicken\nbanana bread\n' | build/release/neuralnet text minilm.nnp   # one embedding per line
```
```cpp
nn::Model m = nn::Model::load("minilm.nnp");
nn::WordPieceTokenizer tok(m.tokenizer_config);
nn::Tensor emb = m.predict(tok.encode_batch({"grilled chicken", "banana bread"}));   // [2, 384]
```

Real result: "grilled chicken breast" vs "chicken breast grilled" has a [cosine
similarity](#glossary-) of 0.98. Against "chocolate cake" it's 0.31. The model knows dessert when it
sees it. 🍰

`*ForSequenceClassification` models export with their classification head (outputs logits). Small
text models trained from raw bytes (`lang_id`, `spam`) use a byte tokenizer, so `neuralnet text` and
`nn::make_text_encoder(model.tokenizer_config)` work the same way for them.

### Detection 🎯

Detectors output decoded boxes `[batch, boxes, 5 + classes]` (see docs/FORMAT.md). C++ handles
everything around them: image loading (JPEG/PNG/BMP via stb_image), [letterboxing](#glossary-),
scoring, [NMS](#glossary-) and mapping boxes back onto your photo:

```sh
build/release/neuralnet detect shapes_det.nnp photo.jpg --conf 0.3 --iou 0.5   # one JSON line per box
```
```cpp
nn::Detector det(nn::Model::load("shapes_det.nnp"));
for (const nn::Detection& d : det.detect(nn::load_image("photo.jpg")))
    std::printf("%s %.2f %.0f,%.0f,%.0f,%.0f\n", det.labels[d.cls].c_str(), d.score, d.x1, d.y1, d.x2, d.y2);
```

Face/landmark models add keypoint columns, and `neuralnet detect` prints them by name ("left_eye", ...):

![neuralnet finding a face and six landmarks with BlazeFace](docs/gifs/faces.gif)

That's Google's BlazeFace running in neuralnet, on NASA's public-domain astronaut photo. It finds the face
and six landmarks in about 20 ms on a CPU. Handy for blurring faces 🫥, cropping avatars or "please look
at the camera" checks.

![neuralnet running a YOLOX-style detector on every frame](docs/gifs/yolo.gif)

That's a small [YOLOX](#glossary-)-style detector (CSP blocks, SPPF, PAN neck, decoupled heads) trained
from scratch in `kaggle/parity_check.py`, running in neuralnet on every frame. It only knows circles,
squares and triangles because that's all we taught it. Your own labels (cats 🐈, parts, potholes,
pizzas 🍕) are a dataset and a Kaggle notebook away. Fun fact: it learned that backgrounds are always a
bit grainy, so on smooth backgrounds it starts seeing squares everywhere. Training data matters! Use Apache/MIT
detector designs (YOLOX, SSD, your own). Ultralytics YOLO code and weights are AGPL, and AGPL does
not do casual relationships. 💍

### Image classifiers and OCR 🔤

```sh
build/release/neuralnet classify photo_quality.nnp photo.jpg --top 3    # metadata.classify: preprocess + labels
build/release/neuralnet ocr ocr_line.nnp price_tag.png                  # one cropped line of printed text
```
![neuralnet guessing a doodle](docs/gifs/doodle.gif)

```cpp
nn::ImageClassifier clf(nn::Model::load("doodle.nnp"));
auto top = clf.classify(nn::load_image("drawing.png"), 3);       // labels: clf.labels[top[0].cls]
nn::TextLineReader ocr(nn::Model::load("ocr_line.nnp"));
std::string text = ocr.read(nn::load_image("line.png")).text;
```

![neuralnet reading printed text lines](docs/gifs/ocr.gif)

None of those lines were in training, and the font wasn't either. The OCR model is a [CRNN with CTC](#glossary-): a CNN reads the pixels, an LSTM reads left to right,
and CTC works out where each letter goes. It reads one cropped line; finding the lines in a full
photo is on the [roadmap](#roadmap-%EF%B8%8F).

### RNNs 🔁

PyTorch's LSTM/GRU/RNN return `(output, state)`, which `nn.Sequential` can't pass along, so build
with the drop-in versions in `export_pytorch` (normal PyTorch modules, `batch_first=True`):

```python
from export_pytorch import LSTM, GRU, LastStep
model = nn.Sequential(nn.Embedding(1000, 64), LSTM(64, 128, num_layers=2), LastStep(), nn.Linear(128, 5))
# ...train as usual...
export_model(nn.Sequential(*model, nn.Softmax(dim=-1)), "text.nnp", input_shape=[-1, -1])  # any length
```

CNN, sequence, graph and transformer layers run trained models only ([inference](#glossary-)), so
train those in PyTorch. Dense chains can still train in C++. 👇

`kaggle/` holds the parity check that trains real models on Kaggle and exports them, to prove C++ and
PyTorch agree: `python3 kaggle/build_kernel.py && kaggle kernels push -p kaggle/kernel`, then
`kaggle kernels output cuthbertlwinga/glnn-parity-check -p build/kaggle` and `python3 kaggle/verify.py build/kaggle`.

## Train in C++ 🏋️

The old-school way, straight out of *Neural Networks from Scratch*: 🌀

```cpp
using namespace nn;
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
m.save("spiral.nnp");
```

- **Trainable layers:** `Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Linear`,
  `Dropout`, `Flatten`, and `Activation` (ReLU6, SiLU, GELU, Hardswish, Hardsigmoid).
- **[Losses](#glossary-):** categorical and binary cross-entropy, mean squared and mean absolute error.
- **[Optimizers](#glossary-):** SGD (with momentum), Adagrad, RMSprop, Adam, all with learning-rate decay.
- **Metrics:** categorical, binary and regression accuracy.

## How fast? ⏱️

One image or sentence at a time (batch 1), 4 CPU threads, no GPU:

| model | time |
|---|---|
| MobileNetV3-small | 8.4 ms |
| MiniLM, 16 tokens | 8.4 ms |
| MobileNetV3-large | 21.1 ms |
| ResNet-18 | 26.9 ms |
| MobileNetV2 | 32.3 ms |
| DistilBERT, 32 tokens | 36.7 ms |
| EfficientNet-B0 | 43.1 ms |
| ResNet-50 | 62.4 ms |

The PHP version took a little longer. We don't talk about it. 🤐

## Layout 🗂️

```
include/neuralnet/   public headers (neuralnet.h includes everything; conv.h = CNN, recurrent.h = RNN,
                graph.h = shortcuts/branches, transformer.h + tokenizer.h = text, detect.h = images, detection,
                classification, ocr.h = text-line reading)
third_party/    eigen (submodule), stb/stb_image.h (public domain image loader)
src/            library
tools/neuralnet.cpp  command-line tool
examples/       spiral demo
tests/          C++ tests (tests.cpp) and Python interop tests (interop.py)
python/         nnp_format.py (stdlib reader/writer), export_pytorch.py, nnp_zoo.py (model downloads)
models/         zoo.json (catalogue: URLs, SHA-256, licenses) and README.md (model cards)
kaggle/         PyTorch parity check (parity_check.py), model zoo builder (model_zoo.py), verifier (verify.py),
                release catalogue maker (make_zoo_release.py)
docs/FORMAT.md  .nnp file format
```

## Threads 🧵

One [pool of worker threads](#glossary-) starts once and is shared. Big matrix multiplies are split
across it; small ones stay on one thread, because spinning up threads for a tiny job is like booking
a moving truck for one sock. 🧦 Set `NEURALNET_THREADS=N` to choose the count (default: all hardware
threads). A `Model` keeps working buffers, so use one copy per thread when serving requests in parallel.

## Roadmap 🗺️

1. ~~Clean-up, fixes, tests~~ · ~~tensors, threading, model files, PyTorch export~~ (Phase 0-1) ✅
2. ~~CNN: convolution, pooling, batch-norm folded at export~~ (Phase 2) ✅
3. ~~RNN: embedding, LSTM, GRU~~ (Phase 3) ✅
4. ~~Graphs (ResNet, MobileNet, EfficientNet), detection, BERT-family transformers + tokenizer~~ ✅
5. ~~Model zoo: 10 permissively licensed pretrained models, OCR, classifiers, face landmarks~~ ✅
6. Text detection (find the lines for OCR), YOLOX trained on permissive data, RoBERTa/BPE tokenizer
7. Serving: a long-running local service with models loaded once
8. Training CNN/RNN layers in C++ (backward passes), for when we're feeling brave

## Glossary 📖

This README is dense, sorry. Here's every buzzword in one place, with somewhere to read more.

| term | what it means here |
|---|---|
| **[Activation function](https://en.wikipedia.org/wiki/Activation_function)** | The bend after each layer (ReLU, GELU, sigmoid, ...). Without it, a deep network is just one big straight line. |
| **[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) / [MIT](https://opensource.org/license/mit)** | Permissive licenses: use, change and sell freely, keep the notice. |
| **[Batch-norm folding](https://en.wikipedia.org/wiki/Batch_normalization)** | Batch normalization rescales a layer's outputs. After training it's just a multiply and an add, so neuralnet folds it into the convolution before it, for free speed. |
| **[BERT](https://en.wikipedia.org/wiki/BERT_(language_model))** | A text transformer from Google. MiniLM and DistilBERT are its smaller, faster cousins. |
| **[CC BY](https://creativecommons.org/licenses/by/4.0/)** | A data license: use it for anything, as long as you credit the source. |
| **[CNN](https://en.wikipedia.org/wiki/Convolutional_neural_network)** | Convolutional neural network: slides small filters over an image (or signal) to find patterns. The go-to for pictures. |
| **[Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity)** | How much two vectors point the same way: 1 = same meaning, 0 = unrelated. |
| **[CRNN](https://arxiv.org/abs/1507.05717) + [CTC](https://en.wikipedia.org/wiki/Connectionist_temporal_classification)** | The classic OCR recipe: a CNN plus an RNN reads a text line, and CTC lines up the predictions with letters without anyone marking where each letter is. |
| **[Dropout](https://en.wikipedia.org/wiki/Dilution_(neural_networks))** | Randomly switches off neurons during training so the network can't just memorise. Does nothing at run time. |
| **[Eigen](https://eigen.tuxfamily.org)** | The C++ maths library neuralnet uses for fast matrix work. |
| **[Embedding](https://en.wikipedia.org/wiki/Sentence_embedding)** | A list of numbers that captures meaning. Similar sentences get similar lists, which is how semantic search works. |
| **[GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit) / [LSTM](https://en.wikipedia.org/wiki/Long_short-term_memory)** | RNN types with gates that decide what to remember and what to forget, so they handle long sequences. |
| **[Inference](https://en.wikipedia.org/wiki/Statistical_inference)** | Running a trained model to get answers (as opposed to training it). |
| **[IoU](https://en.wikipedia.org/wiki/Jaccard_index)** | Intersection over union: how much two boxes overlap, from 0 (not at all) to 1 (same box). |
| **[Kaggle](https://www.kaggle.com)** | A site with free GPU notebooks. neuralnet's models are trained and checked there. |
| **[Letterboxing](https://en.wikipedia.org/wiki/Letterboxing_(filming))** | Shrinking an image to fit a square without stretching it, padding the gaps. Like black bars on a movie. 🎬 |
| **[Loss function](https://en.wikipedia.org/wiki/Loss_function)** | The "how wrong was that?" score that training tries to shrink. |
| **[Neural network](https://en.wikipedia.org/wiki/Neural_network_(machine_learning))** | Layers of simple maths units that learn patterns from examples. The thing in the GIF. |
| **[NMS](https://pytorch.org/vision/stable/generated/torchvision.ops.nms.html)** | Non-maximum suppression: when a detector draws five boxes around the same face, keep the best one and drop the rest. |
| **[OCR](https://en.wikipedia.org/wiki/Optical_character_recognition)** | Optical character recognition: turning pictures of text into text. |
| **[Optimizer](https://en.wikipedia.org/wiki/Stochastic_gradient_descent)** | The rule for nudging the weights during training (SGD, [Adam](https://arxiv.org/abs/1412.6980), ...). |
| **Parity check** | neuralnet's habit of running the same inputs through PyTorch and C++ and making sure the answers match. |
| **[PyTorch](https://pytorch.org)** | The Python library most people train neural networks with. |
| **[RNN](https://en.wikipedia.org/wiki/Recurrent_neural_network)** | Recurrent neural network: reads a sequence one step at a time, carrying a memory along. |
| **[Sanitizers](https://github.com/google/sanitizers/wiki/AddressSanitizer)** | Compiler tools that catch memory bugs and undefined behaviour while the tests run. |
| **[Shortcut (residual) connection](https://en.wikipedia.org/wiki/Residual_neural_network)** | Adding a layer's input back onto its output. It's what lets ResNet go 50+ layers deep without falling apart. |
| **[Softmax](https://en.wikipedia.org/wiki/Softmax_function) / [sigmoid](https://en.wikipedia.org/wiki/Sigmoid_function)** | Turn raw scores into probabilities: softmax for "pick one", sigmoid for "each label yes/no". |
| **[Tensor](https://pytorch.org/docs/stable/tensors.html)** | A multi-dimensional array of numbers: a batch of images is `[batch, channels, height, width]`. |
| **[Thread pool](https://en.wikipedia.org/wiki/Thread_pool)** | A team of worker threads that stays ready, so work can be shared across CPU cores. |
| **[Tokenizer](https://huggingface.co/learn/nlp-course/chapter2/4) / [WordPiece](https://huggingface.co/learn/nlp-course/chapter6/6)** | Chops text into pieces the model knows ("grilled" → "grill", "##ed") and turns them into numbers. |
| **[torch.fx](https://pytorch.org/docs/stable/fx.html)** | A PyTorch tool that records what a model's `forward` does, which is how neuralnet's exporter reads your model. |
| **[Transformer](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture))** | The architecture behind modern language models: every word looks at every other word ("attention"). |
| **[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)** | An Apache-licensed object detector design: one pass over the image finds all the boxes. |

## Acknowledgements 🙏🏿

- **Harrison Kinsley & Daniel Kukieła 📚**, authors of [*Neural Networks from Scratch in Python*](https://nnfs.io/). Their book
  is where this all started, back in the PHP days, and the "layer, layer, layer, answer" design is still theirs.
- **The PyTorch, Hugging Face, Eigen and stb teams 🛠️**: neuralnet stands on very tall shoulders.
- **The people who share models and data openly 🌍**: sentence-transformers, BAAI, Unitary (Detoxify), Google MediaPipe,
  Tatoeba, the UCI Machine Learning Repository and Quick, Draw!. The model zoo exists because of you.

## License 📝

Apache-2.0 (see LICENSE). Bundled third-party code and every zoo model's credits are in NOTICE; each
model's license is on its card in models/README.md.
