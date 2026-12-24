# Neural-Net-PHP 🐘🧠⚡

![Tests](https://github.com/cuthbert-lwinga/Neural-Net-PHP/actions/workflows/turbo.yml/badge.svg) ![PHP 8.1+](https://img.shields.io/badge/PHP-8.1%2B-777bb4) ![License](https://img.shields.io/badge/license-Apache--2.0-orange) ![Python at runtime](https://img.shields.io/badge/python%20at%20runtime-none-lightgrey)

![Three networks training in PHP: sorting 3 classes, a yes/no split with dropout, and fitting a curve](docs/training.gif)

**Neural networks for PHP: define them, train them, run them.** Build a network in a few lines, train
it on your own data, save it, and use it anywhere PHP runs. Pretrained models come as a bonus: catch
toxic comments, block spam, find a text's language, run semantic search, find faces, read text in
images. Nothing to install but the package, and nothing leaves your server. 🐘

```php
use NeuralNetPHP\{Layer, Network, Optimizer};

$net = Network::sequential([
    Layer::dense(64, 'relu'),
    Layer::dense(3, 'softmax'),
]);
$net->compile('categorical_crossentropy', Optimizer::adam(0.01));
$net->train($X, $y, epochs: 50, validation: [$Xval, $yval]);
$net->predict([0.2, -0.5]);        // [0.01, 0.98, 0.01]
$net->save('mine.nnp');
```

```php
use NeuralNetPHP\NeuralNet;

NeuralNet::toxicity()->isToxic('you are a complete idiot');     // true
NeuralNet::language()->detect('Wo ist der Bahnhof?');           // 'German'
NeuralNet::embeddings()->similarity('grilled chicken', 'chicken, grilled');   // 0.92
NeuralNet::faces()->detect('selfie.jpg')[0]->landmarks['left_eye'];         // [244.6, 108.6]
```

Two engines, same answers (for training too):

- 🐘 **Pure PHP** (default, always works): runs anywhere PHP 8.1 runs. No extension, no compiler,
  no Python. Shared hosting? Fine. The official Docker image with zero extensions? Also fine.
- ⚡ **C++ turbo** (optional, 10 to 200 times faster): the same models through a prebuilt C++ library that
  PHP calls through its built-in [FFI](#glossary-). No PHP extension to compile. One command to
  install it; if it's missing or can't load, everything quietly runs on pure PHP instead.

Every model is checked against PyTorch on **both** engines, and so is training: the same network
trained in PHP, in C++ and in PyTorch ends with the same weights. If they disagree past the fourth
decimal place, a test fails and someone (me) gets sad. 😤

> **Coming from Neural-Net-PHP v1? 👋** Hi! Training in PHP is back, rebuilt on the new engines (and
> about 30 times faster on the turbo). Your old scripts can keep their class names: `require
> 'php/legacy.php'` and `new Model()`, `Layer_Dense`, `Optimizer_Adam` and friends work as before
> ([details](#coming-from-v1-)). The original code lives on in the
> [`php-legacy`](https://github.com/cuthbert-lwinga/Neural-Net-PHP/tree/php-legacy) branch.

## Table of contents 📚

- [Install 📦](#install-)
- [Train your own network 🏋️](#train-your-own-network-%EF%B8%8F)
  - [Your own text categories (transfer learning)](#your-own-text-categories-transfer-learning-)
  - [Coming from v1](#coming-from-v1-)
- [Pretrained models: what can they do? 🎁](#pretrained-models-what-can-they-do-)
- [The C++ turbo ⚡](#the-c-turbo-)
- [How fast? ⏱️](#how-fast-%EF%B8%8F)
- [Your own models (from PyTorch) 🔥](#your-own-models-)
- [LightGBM models 🌳](#lightgbm-models-)
- [Settings and deploys 🚀](#settings-and-deploys-)
- [The C++ library 🛠️](#the-c-library-%EF%B8%8F)
  - [Build and test](#build-and-test-%EF%B8%8F)
  - [Use a PyTorch model](#use-a-pytorch-model-)
  - [Train in C++](#train-in-c-%EF%B8%8F)
- [Layout 🗂️](#layout-%EF%B8%8F)
- [Roadmap 🗺️](#roadmap-%EF%B8%8F)
- [Glossary 📖](#glossary-)
- [Acknowledgements 🙏🏿](#acknowledgements-)
- [License 📝](#license-)

## Install 📦

```sh
composer require cuthbert-lwinga/neural-net-php
vendor/bin/neuralnet turbo      # optional: the C++ turbo for this machine (Windows, macOS, Linux, Alpine)
```

That's it. Models download the first time you use them (checked with SHA-256) into
`~/.cache/neural-net-php`, and each one loads once per PHP process. No Composer? `require
'path/to/php/autoload.php';` works too.

**Turn on PHP's JIT** if you use the pure-PHP engine. It's built in and makes it about 5 times faster:

```ini
; php.ini
opcache.enable=1
opcache.enable_cli=1
opcache.jit=tracing
opcache.jit_buffer_size=128M
```

## Train your own network 🏋️

![The networks you can train in PHP: perceptron, deep feed-forward, dropout, regression, autoencoder, transfer learning](docs/networks.gif)

Describe the layers, pick a loss and an optimizer, train. Sizes coming into each layer are worked out
from your data, so a dense layer only needs its number of outputs.

```php
use NeuralNetPHP\{Layer, Network, Optimizer};

// X: rows of numbers, y: a class id per row (0, 1, 2...)
$net = Network::sequential([
    Layer::dense(64, 'relu'),
    Layer::dropout(0.1),               // fights overfitting while training; does nothing afterwards
    Layer::dense(64, 'relu'),
    Layer::dense(3, 'softmax'),        // one output per class
], seed: 42);                          // optional: the same seed gives the same run, on both engines

$net->compile('categorical_crossentropy', Optimizer::adam(0.01));
$history = $net->train($X, $y,
    epochs: 100,
    batchSize: 32,
    validation: [$Xval, $yval],        // scored after every epoch
    patience: 10,                      // stop when validation stops improving, keep the best weights
);
// epoch 1/100  loss 1.0931  acc 0.383  | val loss 1.0712  acc 0.420  | 0.01s
// ...

$net->predict([0.2, -0.5]);            // [0.01, 0.98, 0.01]
$net->predictClass([[0.2, -0.5]]);     // [1]
$net->evaluate($Xtest, $ytest);        // ['loss' => 0.14, 'accuracy' => 0.96, ...]
echo $net->summary();

$net->save('spiral.nnp');
Network::load('spiral.nnp')->train($moreX, $moreY, epochs: 10);   // keep training later
NeuralNetPHP\Model::load('spiral.nnp')->predict([[0.2, -0.5]]);    // or just use it
```

What you can pick:

| | |
|---|---|
| **Layers** | `dense(units, activation)`, `relu()`, `leakyRelu()`, `sigmoid()`, `tanh()`, `softmax()`, `linear()`, `dropout(rate)`, `flatten()` |
| **Losses** | `categorical_crossentropy` (classes, with softmax; targets are class ids or one-hot rows), `binary_crossentropy` (yes/no, with sigmoid), `mse` and `mae` (numbers) |
| **Optimizers** | `Optimizer::adam()`, `adamw()`, `sgd(lr, momentum)`, `rmsprop()`, `adagrad()`, all with optional learning-rate decay |
| **Penalties** | `Layer::dense(64, 'relu', l1: 1e-5, l2: 1e-4)` keeps weights small |
| **Extras** | validation every epoch, early stopping (`patience`), `onEpoch` callback (return `false` to stop), seeds, training history, `setMetadata()` saved in the file |

A trained network is a plain `.nnp` file: `Model::load()` runs it on either engine, the [C++
library](#the-c-library-%EF%B8%8F) and Python read it too, and `Network::load()` picks training back up
with the same loss and optimizer.

**Which engine trains?** The turbo when it's installed, plain PHP otherwise, with the same results
(checked against each other and against PyTorch in the tests). Plain PHP is fine for small data like
a few thousand rows; on the turbo the spiral above trains in 0.03 s instead of 0.9 s. Force one with
`Network::sequential([...], engine: 'php')`.

Training works on dense networks today (the layers in the table). CNN and LSTM layers already *run*
here, trained in PyTorch; training them in PHP is next on the [roadmap](#roadmap-%EF%B8%8F).

### Your own text categories (transfer learning) 🧲

The pretrained embedding model already knows what text means. Train a small network on top of it,
and a few examples per category are enough:

```php
use NeuralNetPHP\TextClassifier;

$clf = TextClassifier::train(
    ['I was charged twice', 'refund please', 'the app crashes', 'login button does nothing', /* ... */],
    ['billing',             'billing',       'bug',             'bug',                       /* ... */],
);
$clf->label('why did you take my money twice?');      // 'billing'
$clf->classify('it shows a white screen and closes'); // ['bug' => 0.97, 'billing' => 0.02, ...]
$clf->save('tickets.nnp');                            // TextClassifier::load('tickets.nnp')
```

Around 10 examples per category works; more is better. With no examples at all, use the
[tagger](#tag-anything-no-training-%EF%B8%8F). Same idea for anything else: turn your data into numbers with
a pretrained model (`NeuralNet::embeddings()->embed($texts)`), then train a `Network` on those numbers.
See [examples/train_text_classifier.php](examples/train_text_classifier.php).

### Coming from v1 👋

The 2024 class names still work, on top of the new engines:

```php
require 'vendor/cuthbert-lwinga/neural-net-php/php/legacy.php';

$model = new Model();
$model->add(new Layer_Dense(2, 64));
$model->add(new Activation_Relu());
$model->add(new Layer_Dense(64, 3));
$model->add(new Activation_Softmax());
$model->set(new Loss_CategoricalCrossentropy(), new Optimizer_Adam(0.005, 1e-3), new Accuracy_Categorical());
$model->finalize();
$model->train($X, $y, epochs: 100, batch_size: 64, validation_data: [$Xval, $yval]);
$model->save('spiral.nnp');
```

It's opt-in because it defines global classes (like v1 did). Models are now saved as `.nnp` files.
Files saved by v1 (made with PHP's `serialize()`, which isn't safe to load) can't be opened: train
again and save, which is quick now.

## Pretrained models: what can they do? 🎁

Ten ready-to-run models, all under clearly permissive licenses ([Apache-2.0 / MIT](#glossary-), or
trained by us on [CC BY](#glossary-) / public-domain / synthetic data), so you can use them in
commercial apps without calling a lawyer 👩‍⚖️. [`models/README.md`](models/README.md) has a card for
each: what it's for, its license and credits, and how well it does.

| | call | what it does | how good |
|---|---|---|---|
| 💬 | `NeuralNet::toxicity()` | catches insults, threats, obscenity ([Detoxify](https://github.com/unitaryai/detoxify)) | identical to the Detoxify library |
| 💬 | `NeuralNet::spam()` | spam or not, for short messages | 98.7% accuracy, 97.8% spam precision |
| 💬 | `NeuralNet::language()` | which of 32 languages is this? | 98.7% (97.3% on texts of 20 characters or fewer) |
| 💬 | `NeuralNet::embeddings()` | [sentence embeddings](#glossary-) for search and "find similar" (MiniLM) | same numbers as sentence-transformers |
| 💬 | `NeuralNet::embeddings('bge')` | stronger embeddings for search (BGE small) | same numbers as Hugging Face |
| 📷 | `NeuralNet::faces()` | faces + eyes, nose, mouth, ears | Google MediaPipe's BlazeFace |
| 📷 | `NeuralNet::ocr()` | reads printed text: one line, or a whole page / receipt / screenshot | 97.3% of lines exactly right on a font it never saw; finds 96% of lines (F1 0.97) |
| 🛂 | `NeuralNet::mrz()` | reads passports and ID cards (the `<<<` lines): names, number, dates, all check digits verified | ICAO 9303 passports, ID cards and visas |
| 📷 | `NeuralNet::photoQuality()` | is this photo blurry, too dark or overexposed? | 99.7% on synthetic tests (fine-tune on real photos) |
| 📷 | `NeuralNet::doodle()` | guesses your sketch out of 40 things | 94.2% first guess, 98.0% in the top 3 |
| 📱 | `NeuralNet::activity()` | walking / stairs / sitting / standing / lying, from phone sensors | 93.4% |

### Text 💬

```php
use NeuralNetPHP\NeuralNet;

$tox = NeuralNet::toxicity();
$tox->isToxic('this burger is killer');      // false. The burger is safe. 🍔
$tox->check('you are a complete idiot');
// ['toxicity' => 0.9854, 'severe_toxicity' => 0.0424, 'obscene' => 0.7468,
//  'threat' => 0.0013, 'insult' => 0.9569, 'identity_attack' => 0.0141]

NeuralNet::spam()->isSpam('WINNER! You have won a 1000 cash prize. Call 09061701461 to claim now');  // true
NeuralNet::spam()->score('see you at lunch');                    // 0.0

$lang = NeuralNet::language();
$lang->detect('Je voudrais un café');          // 'French'
$lang->code('¿Dónde está la estación?');       // 'spa' (ISO 639-3)
$lang->scores('Wo ist der Bahnhof?', 3);       // ['German' => 1.0, 'English' => 0.0, 'Spanish' => 0.0]
```

The spam model learned from English SMS, so it knows "call this number to claim your prize" spam
best. A three-word "WINNER!!" with no number or prize in it looks like a friend shouting, and it
lets that through.

### Semantic search 🔎

![semantic search: each query finds the right help article by meaning](docs/gifs/search.gif)

```php
$e = NeuralNet::embeddings();                  // or NeuralNet::embeddings('bge') for better search

$e->similarity('grilled chicken', 'chicken, grilled');     // 0.9183
$e->search('high protein breakfast', ['greek yogurt with nuts', 'chocolate cake', 'scrambled eggs', 'orange soda'], 2);
// ['scrambled eggs' => 0.4957, 'greek yogurt with nuts' => 0.3529]

$vector = $e->embed('grilled chicken');        // 384 floats, unit length: store it, compare with a dot product

// Find repeated questions, copy-paste spam, duplicate listings (compares every pair: a few thousand texts per call)
$e->duplicates(['a' => 'How do I reset my password?', 'b' => 'how can I reset my password', 'c' => 'What time is it?']);
// [['a', 'b', 0.985]]
```

Embeddings are best at **meaning** ("protein breakfast" finds eggs) and weaker at exact details:
brands, "diet / no sugar", numbers. For product search, find candidates by keyword first, then
re-rank them by meaning.

**A small search index**, saved to one file, for FAQs, help articles or product descriptions:

```php
$index = NeuralNet::embeddings()->index();
$index->addMany(['faq-1' => 'How do I reset my password?', 'faq-2' => 'Where can I download my invoice?']);
$index->add('faq-3', 'Can I change my email address?', ['url' => '/help/email']);   // optional payload
$index->save('faq.idx');

$index = NeuralNetPHP\VectorIndex::open('faq.idx', NeuralNet::embeddings());
$index->search('forgot my login', 3);                  // ['faq-1' => 0.62, ...]
$index->searchWithPayload('update my e-mail', 1);      // [['id' => 'faq-3', 'score' => 0.62, 'payload' => ['url' => '/help/email']]]
```

It compares every item, which is instant up to tens of thousands of items with the turbo. For
millions, use a real vector database.

### Tag anything, no training 🏷️

![tagging support messages by meaning, and flagging 'hello' as unsure](docs/gifs/tagger.gif)

Describe your tags in a few words, and each text gets the closest one by meaning:

```php
$tagger = NeuralNet::tagger([
    'billing' => 'a question about payment, charges, invoices or my credit card',
    'bug'     => 'the app is broken, crashes, shows an error or does not work',
    'refund'  => 'I want my money back or to cancel and get a refund',
    'account' => 'trouble logging in, password reset or changing my email',
]);

$tagger->tag('app keeps closing when I open the camera');
// ['tag' => 'bug', 'score' => 0.4784, 'runner_up' => 'account', 'margin' => 0.3493, 'unsure' => false]
$tagger->tag('hello');                       // ['tag' => 'account', ..., 'unsure' => true]
$tagger->tagMany($tickets);                  // faster for many texts
```

"app keeps closing" shares no words with "crashes, broken, error", yet it lands on **bug**. Scores
are similarities, not probabilities: `unsure` is true when the top two are close or nothing fits
well, so send those to a human. The descriptions matter: "payment, charges, invoices" works better
than just "billing". With hundreds of labelled examples, a trained classifier will beat this; the
tagger is what works today with zero data. `NeuralNet::tagger($labels, 'bge')` uses the bigger model.

### Images 📷

Images can be a file path, the image's bytes (an upload, a download) or a GD image. PNG works
everywhere; JPEG, WebP and GIF need the GD extension (or the turbo).

```php
foreach (NeuralNet::faces()->detect('selfie.jpg') as $face) {
    $face->score;                    // 0.9872
    $face->box;                      // [x1, y1, x2, y2] in the image's pixels: [174.7, 78.3, 276.7, 180.3]
    $face->landmarks['left_eye'];    // [244.6, 108.6]; also right_eye, nose, mouth, right_ear, left_ear
}

NeuralNet::ocr()->read('label.png');                       // one line: 'Protein 12.5g'
NeuralNet::ocr()->readWithConfidence('label.png');         // ['text' => 'Protein 12.5g', 'confidence' => 0.9804]
NeuralNet::ocr()->text('receipt.jpg');                     // the whole page: "TOTAL 43.99\nVISA ****1234\n..."
NeuralNet::ocr()->readPage('receipt.jpg');                 // [['text' => 'TOTAL', 'confidence' => 0.99, 'box' => [x1, y1, x2, y2]], ...]
NeuralNet::photoQuality()->check($_FILES['photo']['tmp_name']);   // 'good', 'blurry', 'too_dark' or 'overexposed'
NeuralNet::doodle()->guess('drawing.png');                 // ['apple' => 0.9013, 'eye' => 0.0085, 'cake' => 0.008]
```

![finding every line on a receipt and reading the whole page](docs/gifs/page.gif)

**Blur faces for privacy, crop thumbnails around faces** (these two need GD):

![blurring and pixelating a face, then a thumbnail framed on the face](docs/gifs/blur.gif)

```php
imagejpeg(NeuralNet::faces()->blur('selfie.jpg'), 'anonymous.jpg');               // or blur($img, 'pixelate')
imagejpeg(NeuralNet::faces()->smartCrop('profile.jpg', 200, 200), 'thumb.jpg');   // centred on the faces, not the middle
```

BlazeFace is made for selfie distance (the front camera); faces far away in a group photo need a
different detector.

**Passports and ID cards** (the machine-readable zone, the two or three `<<<` lines at the bottom):

![reading the machine-readable zone of a specimen passport and checking every check digit](docs/gifs/passport.gif)

```php
$id = NeuralNet::mrz()->read('passport.jpg');
$id['surname'];          // 'ERIKSSON'
$id['given_names'];      // 'ANNA MARIA'
$id['document_number'];  // 'L898902C3'
$id['birth_date'];       // '1974-08-12'
$id['expiry_date'];      // '2012-04-15'
$id['valid'];            // true only if every check digit agrees
```

It fixes what OCR mixes up (O and 0, I and 1, a dropped `<`) using the field types and check digits,
and `Mrz::parse([$line1, $line2])` parses lines you already have. It reads what's printed; it
doesn't prove the document is real. Reading a whole page takes ~0.4 s with the turbo, ~30 s in
plain PHP, so turn the turbo on for this one. The text finder was trained on synthetic pages:
screenshots, labels and documents work well; hard phone photos (curved, dark, tilted a lot) may not.

### Phone sensors 📱

```php
// 2.56 s at 50 Hz: 9 channels (body_acc x/y/z, body_gyro x/y/z, total_acc x/y/z) x 128 samples,
// or 128 rows of 9 numbers. Phone on the waist, like the UCI HAR dataset it learned from.
NeuralNet::activity()->predict($window);       // 'walking', 'walking_upstairs', 'walking_downstairs', 'sitting', 'standing' or 'laying'
NeuralNet::activity()->scores($window);        // activity => probability, most likely first
```

![neuralnet reading comments with the toxicity model](docs/gifs/toxicity.gif)

## The C++ turbo ⚡

```sh
vendor/bin/neuralnet turbo       # downloads the right build for this machine, checks its SHA-256
vendor/bin/neuralnet engine      # what runs, and why
```

```php
NeuralNet::engine();             // 'cpp' with the turbo, 'php' without
NeuralNet::engineInfo();         // ['engine' => 'cpp', 'library' => '...', 'platform' => 'linux-x64', 'reason' => '', 'jit' => true]
NeuralNet::useEngine('php');     // force pure PHP ('cpp' = turbo or an exception, 'auto' = the default)
```

The turbo is the same C++ library as below, built for Windows x64, macOS (Intel and Apple silicon),
Linux x64 and arm64 (glibc 2.28+), and Alpine. On x64 CPUs with AVX2 it picks a faster AVX2 build.
It needs PHP's FFI extension, which ships with PHP and is on in most builds. When it can't be used
(FFI off, no build for the platform, wrong version), the reason is in `engineInfo()['reason']` and
everything runs on pure PHP.

**Web servers (PHP-FPM, Apache):** by default PHP only allows FFI on the command line
(`ffi.enable=preload`). To use the turbo in web requests, preload it once at server start:

```ini
; php.ini
opcache.preload=/path/to/vendor/cuthbert-lwinga/neural-net-php/php/preload.php
opcache.preload_user=www-data
```

or set `ffi.enable=1`. Without either, web requests use pure PHP. They still work, just slower.

**Building it yourself:** `git submodule update --init && make php-turbo` builds the library for
your exact CPU and puts it where the package looks (`php/lib/<platform>/`). Or point
`NEURALNET_LIB` (or `NeuralNet::setLibrary()`) at any build.

## How fast? ⏱️

One call (one text or image), after the model is loaded. 8-thread laptop CPU, PHP 8.3:

| model | C++ turbo | pure PHP + JIT | pure PHP memory |
|---|---|---|---|
| `spam` | 0.3 ms | 43 ms | small |
| `language` | 0.2 ms | 29 ms | small |
| `activity` | 0.8 ms | 32 ms | small |
| `faces` | 14 ms | 0.24 s | ~20 MB |
| `photoQuality` | 21 ms | 0.37 s | ~40 MB |
| `doodle` | 6 ms | 0.83 s | ~45 MB |
| `ocr` | 19 ms | 1.9 s | ~85 MB |
| `ocr()->findLines` (one page) | 64 ms | 3.3 s | ~245 MB |
| `embeddings()` (MiniLM) | 6 ms | 0.77 s | ~75 MB |
| `embeddings('bge')` | 10 ms | 1.5 s | ~130 MB |
| `toxicity` | 29 ms | 5.4 s | ~450 MB |

Without the JIT, pure PHP takes about 5 times as long. The first call also loads the model (from
milliseconds up to about 2 s for toxicity). Pure PHP is fine for background jobs and the small
models. For toxicity or embeddings on every request, use the turbo.

## Your own models 🔥

Dense networks [train right here in PHP](#train-your-own-network-%EF%B8%8F). For the bigger kinds (CNNs,
LSTMs, transformers), train in PyTorch anywhere (your laptop, [Kaggle](#glossary-), wherever the GPUs are
free), export to one `.nnp` file, and run it from PHP:

```python
# next to python/nnp_format.py and python/export_pytorch.py
from export_pytorch import export_model
export_model(my_model, "my_model.nnp", input_shape=[-1, 20])
```

```php
use NeuralNetPHP\Model;

$m = Model::load('my_model.nnp');
$m->predict([[0.1, 0.2, /* ... 20 features */], [/* another row */]]);   // nested arrays in, nested arrays out
$m->predictFlat($flat, [2, 20]);           // faster for big inputs: flat values + shape
$m->text(['some text', 'more text']);      // text models (the tokenizer is inside the file)
$m->detect('photo.jpg');                   // detectors, classify(), readText(): see below
```

It runs dense networks, [CNNs](#glossary-) (ResNet, MobileNet, EfficientNet and your own),
[RNNs](#glossary-) ([LSTM](#glossary-), [GRU](#glossary-)), BERT-family [transformers](#glossary-) with their
[tokenizer](#glossary-), [detectors](#glossary-) and [OCR](#glossary-). [Use a PyTorch model](#use-a-pytorch-model-)
below has the details per kind; the PHP side is the same file.

### LightGBM models 🌳

Most companies train **gradient-boosted trees** for table data (prices, fraud, churn, ranking), not
neural networks. Load a LightGBM model in plain PHP. No turbo, no Python service:

```php
use NeuralNetPHP\Trees\LightGbm;

$m = LightGbm::load('model.txt');                  // booster.save_model('model.txt') in Python
$m->predict(['age' => 41, 'income' => 52000, 'visits' => 3]);   // features by name (or a list in training order)
$m->predictMany($rows);
```

It gives exactly LightGBM's numbers (the tests compare against LightGBM's own `predict()`): regression,
binary (probability), multiclass (probabilities), ranking (lambdarank) and random-forest models,
numerical and categorical splits, and missing values (`null`). A 357-tree ranking model takes about
0.08 ms per row with the JIT. XGBoost is next.

## Settings and deploys 🚀

```php
NeuralNet::setModelDir('/var/models');    // or the NEURALNET_MODELS environment variable
NeuralNet::download('toxicity', 'spam');  // fetch now, e.g. in a deploy script
NeuralNet::autoDownload(false);           // never download during a request; a missing model throws
NeuralNet::about('toxicity');             // title, license, credits, size, SHA-256
```

```sh
vendor/bin/neuralnet models              # list them, and which are downloaded
vendor/bin/neuralnet download spam lang_id
```

Errors are `NeuralNetPHP\NeuralNetException`. Each PHP-FPM worker keeps its own copy of the models
it has loaded, so budget memory per worker (see the table above).

> 📦 The weights live in the [models-v2 release](https://github.com/cuthbert-lwinga/Neural-Net-PHP/releases/tag/models-v2)
> (700 MB in all, mostly the BERT-sized toxicity model; the small ones are under 15 MB).

## The C++ library 🛠️

Under the PHP package sits **neuralnet**, a small, fast C++17 library, and it's what the turbo is.
You can use it straight from C++ too: train in PyTorch, export one `.nnp` file, run it on a plain
CPU. Small dense networks can even train right here in C++, for the brave. 🦾

```sh
neuralnet text models/toxicity.nnp <<< 'you are an idiot'
neuralnet check models/toxicity.nnp models/toxicity_test.nnp   # same answers as PyTorch
python3 python/nnp_zoo.py download toxicity                    # the zoo, without PHP
```

`kaggle/model_zoo.py` rebuilds every model from scratch on Kaggle (`python3 kaggle/build_kernel.py zoo`).

### Build and test 🛠️

```sh
git submodule update --init      # Eigen 3.4 (header-only, MPL2), in third_party/eigen
make -j                          # build/release/{libneuralnet.a, neuralnet, spiral, tests}
make test                        # C++ tests + Python<->C++ interop tests
make BUILD=debug test            # same, under address/undefined-behaviour sanitizers 🧯
```

Needs a C++17 compiler (GCC 9+ / Clang 10+) and `make`. `make NATIVE=0` builds a portable binary.
The [sanitizer](#glossary-) build exists because memory bugs are like cockroaches: you never see
just one. 🪳

### Use a PyTorch model 🔥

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

#### Text: BERT, MiniLM, DistilBERT 📚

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

#### Detection 🎯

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

#### Image classifiers and OCR 🔤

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

#### RNNs 🔁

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

### Train in C++ 🏋️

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

### How fast is the C++ on bigger models? 🏎️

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

### Threads 🧵

One [pool of worker threads](#glossary-) starts once and is shared. Big matrix multiplies are split
across it; small ones stay on one thread, because spinning up threads for a tiny job is like booking
a moving truck for one sock. 🧦 Set `NEURALNET_THREADS=N` to choose the count (default: all hardware
threads). A `Model` keeps working buffers, so use one copy per thread when serving requests in parallel.

## Layout 🗂️

```
php/            the PHP package: src/ (Network + Layer + Optimizer = training, NeuralNet, Model, Turbo, Zoo,
                Tasks/, Php/ = pure-PHP engine, Train/ = training engines), bin/neuralnet (CLI),
                preload.php (FFI for web servers), legacy.php (v1 class names), tests/run.php + train.php, turbo.json
include/neuralnet/   public headers (neuralnet.h includes everything; conv.h = CNN, recurrent.h = RNN,
                graph.h = shortcuts/branches, transformer.h + tokenizer.h = text, detect.h = images, detection,
                classification, ocr.h = text-line reading)
third_party/    eigen (submodule), stb/stb_image.h (public domain image loader)
src/            library
tools/neuralnet.cpp  command-line tool; make_training_fixture.py (the PyTorch training reference for the tests),
                make_training_gif.py + train_gif_data.php (docs/training.gif), make_networks_gif.py +
                networks_gif_data.php (docs/networks.gif): both drawn from real training runs
examples/       spiral demo (C++), training in PHP (train_spiral.php, train_text_classifier.php)
tests/          C++ tests (tests.cpp) and Python interop tests (interop.py)
python/         nnp_format.py (stdlib reader/writer), export_pytorch.py, nnp_zoo.py (model downloads)
models/         zoo.json (catalogue: URLs, SHA-256, licenses) and README.md (model cards)
kaggle/         PyTorch parity check (parity_check.py), model zoo builder (model_zoo.py), verifier (verify.py),
                release catalogue maker (make_zoo_release.py)
docs/FORMAT.md  .nnp file format
```

## Roadmap 🗺️

1. ~~Clean-up, fixes, tests~~ · ~~tensors, threading, model files, PyTorch export~~ (Phase 0-1) ✅
2. ~~CNN: convolution, pooling, batch-norm folded at export~~ (Phase 2) ✅
3. ~~RNN: embedding, LSTM, GRU~~ (Phase 3) ✅
4. ~~Graphs (ResNet, MobileNet, EfficientNet), detection, BERT-family transformers + tokenizer~~ ✅
5. ~~Model zoo: 10 permissively licensed pretrained models, OCR, classifiers, face landmarks~~ ✅
6. ~~PHP gang again: pure-PHP engine + C++ turbo through FFI, Composer package~~ ✅ 🐘
7. ~~Tagger, duplicates, vector index, face blur / smart crop, LightGBM in PHP~~ ✅ · XGBoost next
8. ~~Text detection (find the lines for OCR), whole-page OCR, passport / ID card MRZ~~ ✅ · YOLOX trained on permissive data, RoBERTa/BPE tokenizer
9. ~~Training is back in PHP: define, train, save, both engines matching PyTorch, transfer learning, v1 names~~ ✅ 🏋️
10. Training CNN layers (convolution, pooling, batch norm), in PHP and C++
11. Training LSTM / GRU layers, then graph networks (ResNet-style shortcuts, autoencoders)
12. More layers: transposed convolution, RBF, VAE sampling; an optional CUDA download for big CNNs
13. Serving: a long-running local service with models loaded once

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
| **[FFI](https://www.php.net/manual/en/book.ffi.php)** | Foreign function interface: PHP's built-in way to call a C library directly. It's how the turbo works without a PHP extension. |
| **[Eigen](https://eigen.tuxfamily.org)** | The C++ maths library neuralnet uses for fast matrix work. |
| **[Embedding](https://en.wikipedia.org/wiki/Sentence_embedding)** | A list of numbers that captures meaning. Similar sentences get similar lists, which is how semantic search works. |
| **[GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit) / [LSTM](https://en.wikipedia.org/wiki/Long_short-term_memory)** | RNN types with gates that decide what to remember and what to forget, so they handle long sequences. |
| **[JIT](https://www.php.net/manual/en/opcache.configuration.php#ini.opcache.jit)** | Just-in-time compiler: PHP 8 can turn hot loops into machine code while running. Free speed for the pure-PHP engine. |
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
