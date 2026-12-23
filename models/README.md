# Neural-Net-PHP model zoo

Pretrained models, each under a clearly permissive license. From PHP they download by themselves on
first use (`NeuralNet::toxicity()`, ...; see the main README), or ahead of time with
`vendor/bin/neuralnet download NAME`. Without PHP: `python3 python/nnp_zoo.py download NAME`, then the
`neuralnet` tool or the C++ API. Every download is checked against its SHA-256.
Every model ships with test files: `php php/tests/run.php` (both PHP engines) and `neuralnet check MODEL TEST` (C++)
confirm they give the same answers as PyTorch.

| model | what it does | size | license |
|---|---|---|---|
| [`minilm_l6`](#minilm-l6) | all-MiniLM-L6-v2 sentence embeddings | 90.6 MB | Apache-2.0 |
| [`bge_small_en`](#bge-small-en) | BGE small English v1.5 embeddings | 133.2 MB | MIT |
| [`toxicity`](#toxicity) | Detoxify (original) toxicity classifier | 438.3 MB | Apache-2.0 |
| [`blazeface`](#blazeface) | BlazeFace face detector (MediaPipe, front camera) | 0.5 MB | Apache-2.0 |
| [`lang_id`](#lang-id) | Language identification (32 languages) | 1.1 MB | Apache-2.0 (weights); training data CC BY 2.0 FR |
| [`spam`](#spam) | Short-message spam classifier | 0.6 MB | Apache-2.0 (weights); training data CC BY 4.0 |
| [`har`](#har) | Human activity recognition from phone sensors | 0.3 MB | Apache-2.0 (weights); training data CC BY 4.0 |
| [`ocr_line`](#ocr-line) | Printed text-line reader (CRNN + CTC) | 13.2 MB | Apache-2.0 (weights); trained on synthetic text rendered with open-licensed fonts |
| [`textlines`](#textlines) | Printed text-line detector (small FPN, DBNet-style map) | 0.5 MB | Apache-2.0 (weights); trained on synthetic renders of OFL / Apache / Bitstream Vera licensed fonts |
| [`photo_quality`](#photo-quality) | Photo quality check (MobileNetV3-small) | 6.1 MB | Apache-2.0 (weights); trained on public-domain scikit-image sample photos and procedural images |
| [`doodle`](#doodle) | Doodle recognition (40 classes) | 7.7 MB | Apache-2.0 (weights); training data CC BY 4.0 |

## minilm_l6

**all-MiniLM-L6-v2 sentence embeddings**: text embedding

- **Output:** 384-d unit vector
- **Use it for:** semantic search, clustering, duplicate detection, RAG retrieval; cosine similarity = dot product
- **Try:** `printf 'grilled chicken\nchicken, grilled\n' | neuralnet text minilm_l6.nnp`
- **Source:** https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- **License:** Apache-2.0
- **Attribution:** sentence-transformers (Nils Reimers et al.), based on Microsoft MiniLM
- **File:** `minilm_l6.nnp` (90.6 MB, SHA-256 `3e598b38fb334c48…`)

## bge_small_en

**BGE small English v1.5 embeddings**: text embedding

- **Output:** 384-d unit vector
- **Use it for:** retrieval / semantic search (stronger than MiniLM on benchmarks); for short queries against passages, prefix the query with "Represent this sentence for searching relevant passages: "
- **Try:** `printf 'how to cook rice\n' | neuralnet text bge_small_en.nnp`
- **Source:** https://huggingface.co/BAAI/bge-small-en-v1.5
- **License:** MIT
- **Attribution:** BAAI (Beijing Academy of Artificial Intelligence)
- **File:** `bge_small_en.nnp` (133.2 MB, SHA-256 `4e2f435214e48e3e…`)

## toxicity

**Detoxify (original) toxicity classifier**: text classification (multi-label)

- **Output:** probabilities for toxicity, severe_toxicity, obscene, threat, insult, identity_attack
- **Use it for:** moderating comments and chat; English; flag when toxicity > ~0.5. Known biases toward identity terms (see Detoxify README)
- **Try:** `printf 'you are an idiot\nhave a nice day\n' | neuralnet text toxicity.nnp`
- **Source:** https://github.com/unitaryai/detoxify
- **License:** Apache-2.0
- **Attribution:** Unitary AI (Laura Hanu et al.); trained on the Jigsaw Toxic Comment Classification data (CC0)
- **File:** `toxicity.nnp` (438.3 MB, SHA-256 `1bab879f3c534c6f…`)
- **max diff vs detoxify library:** 0

## blazeface

**BlazeFace face detector (MediaPipe, front camera)**: object detection + landmarks

- **Output:** face boxes with 6 landmarks (eyes, nose, mouth, ears)
- **Use it for:** fast face detection for selfie-style / front-camera photos (faces filling a good part of the image); blur faces, auto-crop avatars. Not designed for small faces in crowds
- **Try:** `neuralnet detect blazeface.nnp photo.jpg`
- **Source:** https://github.com/google/mediapipe (weights), PyTorch port https://github.com/hollance/BlazeFace-PyTorch
- **License:** Apache-2.0
- **Attribution:** Google MediaPipe; PyTorch conversion by Matthijs Hollemans
- **File:** `blazeface.nnp` (0.5 MB, SHA-256 `24086e0a2c4e2dc6…`)
- **faces found in test images:** 3

## lang_id

**Language identification (32 languages)**: text classification

- **Output:** probabilities over: English, Spanish, French, German, Italian, Portuguese, Dutch, Swedish, Danish, Norwegian Bokmål, Finnish, Polish, Czech, Hungarian, Romanian, Turkish, Russian, Ukrainian, Greek, Hebrew, Arabic, Persian, Hindi, Bengali, Japanese, Chinese (Mandarin), Korean, Vietnamese, Indonesian, Thai, Swahili, Esperanto
- **Use it for:** detect the language of a sentence or message; very short inputs (1-3 words) are naturally ambiguous
- **Try:** `printf 'Wo ist der Bahnhof?\n' | neuralnet text lang_id.nnp`
- **Source:** trained in this notebook (neuralnet ByteCNN, 281505 parameters)
- **License:** Apache-2.0 (weights); training data CC BY 2.0 FR
- **Attribution:** Training sentences from Tatoeba (https://tatoeba.org), CC BY 2.0 FR
- **File:** `lang_id.nnp` (1.1 MB, SHA-256 `eb3f293c4410b41d…`)
- **test accuracy:** 0.9867
- **test accuracy texts up to 20 chars:** 0.9734
- **per language accuracy:** eng 0.9956, spa 0.9844, fra 0.9969, deu 0.9953, ita 0.9914, por 0.9821, nld 0.9876, swe 0.9641, dan 0.9049, nob 0.8827, fin 0.9929, pol 0.9956, ces 0.992, hun 0.9901, ron 0.99, tur 0.9926, rus 0.9839, ukr 0.9915, ell 1, heb 1, ara 0.999, pes 0.9961, hin 1, ben 1, jpn 1, cmn 1, kor 1, vie 0.9985, ind 0.9935, tha 1, swh 0.9892, epo 0.9975
- **train seconds:** 1.032e+04

## spam

**Short-message spam classifier**: text classification

- **Output:** probabilities [ham, spam]
- **Use it for:** flag spammy SMS, comments and contact-form messages (English, trained on ~4.5k SMS: a starting point, fine-tune on your own data for best results)
- **Try:** `printf 'WINNER! You have won a 1000 cash prize. Call 09061701461 to claim now\n' | neuralnet text spam.nnp`
- **Source:** trained in this notebook (neuralnet ByteCNN)
- **License:** Apache-2.0 (weights); training data CC BY 4.0
- **Attribution:** SMS Spam Collection, Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository (CC BY 4.0)
- **File:** `spam.nnp` (0.6 MB, SHA-256 `28df1a0a2481992b…`)
- **test accuracy:** 0.9865
- **spam precision:** 0.9781
- **spam recall:** 0.9178
- **test messages:** 1114
- **train seconds:** 945.6

## har

**Human activity recognition from phone sensors**: sensor sequence classification (1-D CNN + GRU)

- **Output:** probabilities over: walking, walking_upstairs, walking_downstairs, sitting, standing, laying
- **Use it for:** classify 2.56 s windows (128 samples at 50 Hz) of accelerometer + gyroscope data: walking, stairs, sitting, standing, lying. Trained with the phone worn on the waist; other placements need fine-tuning
- **Try:** `neuralnet predict har.nnp < windows.csv   # 9 x 128 values per row`
- **Source:** trained in this notebook
- **License:** Apache-2.0 (weights); training data CC BY 4.0
- **Attribution:** Human Activity Recognition Using Smartphones, Anguita et al., UCI Machine Learning Repository (CC BY 4.0)
- **File:** `har.nnp` (0.3 MB, SHA-256 `ea6ba5a4bad42f60…`)
- **test accuracy:** 0.9338
- **test windows:** 2947
- **train seconds:** 35.2

## ocr_line

**Printed text-line reader (CRNN + CTC)**: OCR recognition (CNN + bidirectional LSTM)

- **Output:** the text in a cropped single-line image
- **Use it for:** read printed text from a cropped line: labels, prices, numbers, dates, screenshots. Needs a crop of one line (no text detection included). Handwriting is out of scope
- **Try:** `neuralnet ocr ocr_line.nnp line.png`
- **Source:** trained in this notebook on synthetic text lines
- **License:** Apache-2.0 (weights); trained on synthetic text rendered with open-licensed fonts
- **Attribution:** Rendered with open fonts: DejaVu (Bitstream Vera license), Liberation, Noto, Inter, Lato, Merriweather, Montserrat, Oswald, Source Code Pro, Humor Sans (SIL Open Font License) and Droid Sans Fallback (Apache-2.0). The model contains no font data; it learned to read their shapes.
- **File:** `ocr_line.nnp` (13.2 MB, SHA-256 `657ad74ac2c8b25a…`)
- **exact line accuracy training fonts:** 0.9083
- **char accuracy training fonts:** 0.9454
- **exact line accuracy unseen font:** 0.9733
- **char accuracy unseen font:** 0.9981
- **train steps:** 16000
- **train seconds:** 8792

## textlines

**Printed text-line detector (small FPN, DBNet-style map)**: text detection (fully convolutional, MobileNet-style encoder + FPN)

- **Output:** boxes around each line of printed text, for the OCR model to read
- **Use it for:** find text lines in screenshots, labels, receipts and documents, then read each with ocr_line. Horizontal printed text (up to a few degrees of tilt); not handwriting, curved or vertical text. Synthetic training data: expect it to need fine-tuning for hard real photos
- **Try:** `neuralnet lines textlines.nnp page.png --ocr ocr_line.nnp` (or `NeuralNet::ocr()->text('page.png')` in PHP)
- **Source:** trained in this notebook on synthetic pages
- **License:** Apache-2.0 (weights); trained on synthetic renders of OFL / Apache / Bitstream Vera licensed fonts
- **Attribution:** Fonts: DejaVu, Liberation and Google Fonts families as available: Inter_opsz_wght.ttf, Lato-Bold.ttf, Lato-Regular.ttf, Merriweather_opsz_wdth_wght.ttf, Montserrat_wght.ttf, Oswald_wght.ttf, SourceCodePro_wght.ttf, DejaVuSans-Bold.ttf, DejaVuSans-BoldOblique.ttf, DejaVuSans-Oblique.ttf, DejaVuSans.ttf, DejaVuSansDisplay.ttf, DejaVuSansMono-Bold.ttf, DejaVuSansMono-BoldOblique.ttf, DejaVuSansMono-Oblique.ttf, DejaVuSansMono.ttf, DejaVuSerif-Bold.ttf, DejaVuSerif-BoldItalic.ttf, DejaVuSerif-Italic.ttf, DejaVuSerif.ttf, DejaVuSerifDisplay.ttf, DroidSansFallbackFull.ttf, Humor-Sans.ttf, LiberationMono-Bold.ttf, LiberationMono-BoldItalic.ttf, LiberationMono-Italic.ttf, LiberationMono-Regular.ttf, LiberationSans-Bold.ttf, LiberationSans-BoldItalic.ttf, LiberationSans-Italic.ttf, LiberationSans-Regular.ttf, LiberationSerif-Bold.ttf, LiberationSerif-BoldItalic.ttf, LiberationSerif-Italic.ttf, LiberationSerif-Regular.ttf, NotoMono-Regular.ttf, NotoSansMono-Bold.ttf, NotoSansMono-Regular.ttf
- **File:** `textlines.nnp` (0.5 MB, SHA-256 `d64d960ac407dd62…`)
- **precision training fonts:** 0.9685
- **recall training fonts:** 0.9413
- **f1 training fonts:** 0.9547
- **precision unseen font:** 0.9701
- **recall unseen font:** 0.9631
- **f1 unseen font:** 0.9666
- **iou threshold:** 0.5
- **eval pages:** 200
- **sample lines found:** [3, 19, 15]
- **train steps:** 9000
- **train seconds:** 2652

## photo_quality

**Photo quality check (MobileNetV3-small)**: image classification

- **Output:** probabilities over: good, blurry, too_dark, overexposed
- **Use it for:** give quick 'retake the photo' feedback on obviously blurry, dark or blown-out photos. Judged after shrinking to 224 px, so slight blur in a large photo may pass. A starting point: fine-tune on your own uploads
- **Try:** `neuralnet classify photo_quality.nnp photo.jpg`
- **Source:** trained in this notebook (torchvision MobileNetV3-small architecture, no pretrained weights)
- **License:** Apache-2.0 (weights); trained on public-domain scikit-image sample photos and procedural images
- **Attribution:** scikit-image sample data (public domain / CC0 images)
- **File:** `photo_quality.nnp` (6.1 MB, SHA-256 `bb1da9dd6595c539…`)
- **synthetic test accuracy:** 0.9967
- **train seconds:** 1780

## doodle

**Doodle recognition (40 classes)**: image classification (small ResNet)

- **Output:** probabilities over: apple, banana, bicycle, bird, book, butterfly, cake, car, cat, chair, clock, cloud, cup, dog, donut, eye, face, fish, flower, guitar, hamburger, hand, house, ice cream, key, leaf, lightning, moon, mountain, mushroom, pizza, rabbit, rainbow, scissors, smiley face, snowman, star, sun, tree, umbrella
- **Use it for:** guess what someone drew on a canvas (games, kids' apps, sketch search). Draw dark strokes on a light background; the image is shrunk to 28 x 28 with area averaging, so normal pen widths work
- **Try:** `neuralnet classify doodle.nnp drawing.png`
- **Source:** trained in this notebook on Google's Quick, Draw! dataset
- **License:** Apache-2.0 (weights); training data CC BY 4.0
- **Attribution:** Quick, Draw! dataset by Google (https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0
- **File:** `doodle.nnp` (7.7 MB, SHA-256 `0206523b6377e9ea…`)
- **test top1:** 0.9415
- **test top3:** 0.9803
- **test drawings:** 40000
- **train drawings:** 600000
- **train seconds:** 1105
