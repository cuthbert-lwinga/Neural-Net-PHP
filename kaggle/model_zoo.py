"""Kaggle notebook body: build the public neuralnet model zoo.

Every model here is under a clearly permissive license (Apache-2.0 / MIT) or trained here on data
with a permissive license (CC BY / CC0 / synthetic). Each one is exported to .nnp with test files,
and zoo_report.json records the source, license, attribution and measured accuracy for the model
cards. Run locally afterwards: python3 -I kaggle/verify.py build/zoo

Bundled by kaggle/build_kernel.py zoo (with python/nnp_format.py and python/export_pytorch.py).
"""

import bz2
import io
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_pytorch import (LSTM, GRU, byte_tokenizer, ctc_greedy_decode, decode_detections, decode_text_lines, encode_bytes,
                            export_byte_text_test_vectors, export_detection_test_vectors, export_model, export_ocr_test,
                            export_preprocess_test, export_test_vectors, export_text_lines_test, export_text_test_vectors,
                            export_transformer,
                            ocr_preprocess, preprocess_image)

OUT = "/kaggle/working/zoo" if os.path.isdir("/kaggle/working") else "zoo"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle") else "zoo_tmp"
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
DEVICE = os.environ.get("NEURALNET_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
report = {"torch": torch.__version__, "device": DEVICE, "models": {}, "errors": {}}
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)

# Each section runs in its own process (a CUDA crash poisons the process that hit it), driven by main().
SECTIONS = {}


def section(name):
    def wrap(fn):
        SECTIONS[name] = fn
        return fn
    return wrap


def save_report():
    report["files"] = sorted(os.listdir(OUT))
    with open(OUT + "/zoo_report.json", "w") as f:
        json.dump(report, f, indent=2)


def card(name, **info):
    report["models"][name] = info


def fetch(url, name=None):
    path = os.path.join(TMP, name or url.split("/")[-1].split("?")[0])
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "neuralnet-model-zoo"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    return path


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *pkgs], check=True)


def train_loop(model, batches, steps, lr, loss_fn, log_every=500, wd=1e-4):
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(steps):
        loss = loss_fn(model, *next(batches))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % log_every == 0:
            print("  step %d loss %.4f" % (step, loss.item()), flush=True)
    model.eval()
    return round(time.time() - t0, 1)


class WithSoftmax(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return F.softmax(self.net(x), dim=-1)


TEXTS_EN = ["grilled chicken breast with rice", "How do I reset my password?", "I love this, thank you so much!",
            "You are a complete idiot and everyone hates you.", "Meeting moved to 3pm tomorrow.",
            "WINNER!! Claim your free prize now, text WIN to 80086", "The quick brown fox jumps over the lazy dog.",
            "Can you send me the invoice for December?", "This is the worst service I have ever had, shut up.",
            "Café crème brûlée, 2 servings!"]

# ================================================================ 1-2. sentence embeddings (pretrained)


@section("minilm_l6")
def _minilm():
    from transformers import AutoModel, AutoTokenizer
    src = "sentence-transformers/all-MiniLM-L6-v2"
    tok, model = AutoTokenizer.from_pretrained(src), AutoModel.from_pretrained(src).eval()
    export_transformer(model, tok, OUT + "/minilm_l6.nnp", pooling="mean", normalize=True, max_length=256,
                       metadata={"task": "sentence embeddings", "dims": 384})
    export_text_test_vectors(model, tok, OUT + "/minilm_l6_test.nnp", TEXTS_EN, pooling="mean", normalize=True, max_length=256)
    card("minilm_l6", title="all-MiniLM-L6-v2 sentence embeddings", kind="text embedding", output="384-d unit vector",
         source="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2", license="Apache-2.0",
         attribution="sentence-transformers (Nils Reimers et al.), based on Microsoft MiniLM",
         use="semantic search, clustering, duplicate detection, RAG retrieval; cosine similarity = dot product",
         cli="printf 'grilled chicken\\nchicken, grilled\\n' | neuralnet text minilm_l6.nnp")


@section("bge_small_en")
def _bge():
    from transformers import AutoModel, AutoTokenizer
    src = "BAAI/bge-small-en-v1.5"
    tok, model = AutoTokenizer.from_pretrained(src), AutoModel.from_pretrained(src).eval()
    export_transformer(model, tok, OUT + "/bge_small_en.nnp", pooling="cls", normalize=True, max_length=512,
                       metadata={"task": "sentence embeddings (retrieval)", "dims": 384,
                                 "query_prefix": "Represent this sentence for searching relevant passages: "})
    export_text_test_vectors(model, tok, OUT + "/bge_small_en_test.nnp", TEXTS_EN, pooling="cls", normalize=True, max_length=512)
    card("bge_small_en", title="BGE small English v1.5 embeddings", kind="text embedding", output="384-d unit vector",
         source="https://huggingface.co/BAAI/bge-small-en-v1.5", license="MIT", attribution="BAAI (Beijing Academy of Artificial Intelligence)",
         use="retrieval / semantic search (stronger than MiniLM on benchmarks); for short queries against passages, prefix the query "
             "with \"Represent this sentence for searching relevant passages: \"",
         cli="printf 'how to cook rice\\n' | neuralnet text bge_small_en.nnp")


# ================================================================ 3. toxicity (pretrained, Detoxify)


@section("toxicity")
def _toxicity():
    pip("detoxify")
    from detoxify import Detoxify
    d = Detoxify("original", device="cpu")
    model, tok = d.model.eval(), d.tokenizer
    labels = list(d.class_names)
    texts = TEXTS_EN + ["have a lovely day", "I will find you and hurt you", "what a stupid stupid question"]
    export_transformer(model, tok, OUT + "/toxicity.nnp", max_length=256, output_activation="sigmoid",
                       metadata={"task": "toxicity (multi-label probabilities)", "labels": labels})
    y = export_text_test_vectors(model, tok, OUT + "/toxicity_test.nnp", texts, max_length=256, output_activation="sigmoid", tolerance=1e-4)
    ref = d.predict(texts)
    diff = max(abs(float(ref[k][i]) - float(y[i, j])) for j, k in enumerate(labels) for i in range(len(texts)))
    card("toxicity", title="Detoxify (original) toxicity classifier", kind="text classification (multi-label)",
         output="probabilities for " + ", ".join(labels),
         source="https://github.com/unitaryai/detoxify", license="Apache-2.0",
         attribution="Unitary AI (Laura Hanu et al.); trained on the Jigsaw Toxic Comment Classification data (CC0)",
         metrics={"max_diff_vs_detoxify_library": diff},
         use="moderating comments and chat; English; flag when toxicity > ~0.5. Known biases toward identity terms (see Detoxify README)",
         cli="printf 'you are an idiot\\nhave a nice day\\n' | neuralnet text toxicity.nnp")


# ================================================================ 4. BlazeFace face detector (pretrained, ported)

BLAZE = "https://raw.githubusercontent.com/hollance/BlazeFace-PyTorch/master/"


@section("blazeface")
def _blazeface():
    for f in ("blazeface.py", "blazeface.pth", "anchors.npy"):
        fetch(BLAZE + f)
    sys.path.insert(0, TMP)
    from blazeface import BlazeFace
    net = BlazeFace()
    net.load_weights(os.path.join(TMP, "blazeface.pth"))
    anchors = torch.tensor(np.load(os.path.join(TMP, "anchors.npy")), dtype=torch.float32)

    class BlazeFaceDecoded(nn.Module):
        """Raw BlazeFace outputs -> [N, 896, 5 + 1 + 12]: cx, cy, w, h (pixels), score, p(face)=1, 6 keypoints."""

        def __init__(self, net, anchors):
            super().__init__()
            self.net = net
            self.register_buffer("axy", anchors[:, :2] * 128.0)        # anchor centres in pixels
            self.register_buffer("awh", anchors[:, 2:].clone())         # anchor sizes (1 for this model)
            self.register_buffer("kxy", anchors[:, :2].repeat(1, 6) * 128.0)
            self.register_buffer("kwh", anchors[:, 2:].repeat(1, 6))

        def forward(self, x):
            r, c = self.net(x)
            xy = r[..., 0:2] * self.awh + self.axy
            wh = r[..., 2:4] * self.awh
            kp = r[..., 4:16] * self.kwh + self.kxy
            score = torch.sigmoid(c)
            return torch.cat([xy, wh, score, score * 0.0 + 1.0, kp], -1)

    model = BlazeFaceDecoded(net, anchors).eval()
    pre = {"size": [128, 128], "resize": "letterbox", "pad_value": 0.0, "scale": 1 / 127.5, "mean": [1.0, 1.0, 1.0],
           "std": [1.0, 1.0, 1.0], "channels": "rgb", "filter": "area"}
    kp_names = ["right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear"]
    meta = {"task": "face detection with 6 landmarks", "detection": {"preprocess": pre, "labels": ["face"], "conf": 0.75, "iou": 0.3,
                                                                       "max_det": 50, "keypoints": 6, "keypoint_names": kp_names}}
    export_model(model, OUT + "/blazeface.nnp", input_shape=[-1, 3, 128, 128], metadata=meta)

    from PIL import Image as PILImage
    from skimage import data as skdata
    astro = skdata.astronaut()                                   # NASA photo, public domain
    PILImage.fromarray(astro).save(OUT + "/blazeface_astronaut.png")
    export_preprocess_test(OUT + "/blazeface_test_preprocess.nnp", "blazeface_astronaut.png", torch.from_numpy(astro), pre)
    xs = []
    for img in (astro, astro[:, ::-1].copy(), astro[50:400, 100:450].copy()):
        x, _, _ = preprocess_image(torch.from_numpy(img), pre)
        xs.append(x)
    X = torch.cat(xs)
    dets = export_detection_test_vectors(model, OUT + "/blazeface_test_a.nnp", X, conf=0.75, iou=0.3, max_det=50, keypoints=6,
                                         tolerance=1e-3, box_tolerance=2e-2)   # outputs are pixels (~0..128), not probabilities
    x, sx, sy = preprocess_image(torch.from_numpy(astro), pre)
    with torch.no_grad():
        d = decode_detections(model(x), conf=0.75, iou=0.3, max_det=50, keypoints=6)
    h, w = astro.shape[:2]
    expected = [{"label": "face", "score": r[5], "box": [min(max(r[1] / sx, 0), w), min(max(r[2] / sy, 0), h),
                                                          min(max(r[3] / sx, 0), w), min(max(r[4] / sy, 0), h)]} for r in d.tolist()]
    with open(OUT + "/blazeface_e2e.json", "w") as f:
        json.dump({"image": "blazeface_astronaut.png", "conf": 0.75, "iou": 0.3, "expected": expected, "truth": [{"label": "face"}]}, f, indent=1)
    card("blazeface", title="BlazeFace face detector (MediaPipe, front camera)", kind="object detection + landmarks",
         output="face boxes with 6 landmarks (eyes, nose, mouth, ears)",
         source="https://github.com/google/mediapipe (weights), PyTorch port https://github.com/hollance/BlazeFace-PyTorch",
         license="Apache-2.0", attribution="Google MediaPipe; PyTorch conversion by Matthijs Hollemans",
         metrics={"faces_found_in_test_images": int(len(dets))},
         use="fast face detection for selfie-style / front-camera photos (faces filling a good part of the image); blur faces, "
             "auto-crop avatars. Not designed for small faces in crowds",
         cli="neuralnet detect blazeface.nnp photo.jpg")


# ================================================================ byte-level text models (trained here)


class ByteCNN(nn.Module):
    """Raw UTF-8 bytes -> classes. Dilated convolutions + masked global max pool (padding can't change the answer)."""

    def __init__(self, classes, dim=64, width=192):
        super().__init__()
        self.emb = nn.Embedding(257, dim, padding_idx=0)
        self.mask = nn.Embedding(257, 1)
        with torch.no_grad():
            self.mask.weight.fill_(1.0)
            self.mask.weight[0] = 0.0
        self.mask.weight.requires_grad_(False)
        self.c1 = nn.Conv1d(dim, width, 3, padding=1)
        self.c2 = nn.Conv1d(width, width, 3, padding=2, dilation=2)
        self.c3 = nn.Conv1d(width, width, 3, padding=4, dilation=4)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(width, classes)

    def forward(self, ids):
        m = self.mask(ids).transpose(1, 2)            # [N, 1, T]: 1 for real bytes, 0 for padding
        x = self.emb(ids).transpose(1, 2)              # [N, dim, T]
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x)) + x
        x = F.relu(self.c3(x)) + x
        x = F.adaptive_max_pool1d(x * m, 1).flatten(1)  # ReLU outputs >= 0, so masked positions (0) never win
        return self.fc(self.drop(x))


def byte_batches(texts, labels, tok, batch=128):
    n = len(texts)
    while True:
        idx = np.random.randint(0, n, batch)
        ids = encode_bytes([texts[i] for i in idx], tok)
        yield ids.to(DEVICE), torch.tensor([labels[i] for i in idx], device=DEVICE)


def byte_accuracy(model, texts, labels, tok, batch=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            preds += model(encode_bytes(texts[i:i + batch], tok).to(DEVICE)).argmax(-1).tolist()
    return preds, float(np.mean([p == t for p, t in zip(preds, labels)]))


LANGS = {"eng": "English", "spa": "Spanish", "fra": "French", "deu": "German", "ita": "Italian", "por": "Portuguese",
         "nld": "Dutch", "swe": "Swedish", "dan": "Danish", "nob": "Norwegian Bokmål", "fin": "Finnish", "pol": "Polish",
         "ces": "Czech", "hun": "Hungarian", "ron": "Romanian", "tur": "Turkish", "rus": "Russian", "ukr": "Ukrainian",
         "ell": "Greek", "heb": "Hebrew", "ara": "Arabic", "pes": "Persian", "hin": "Hindi", "ben": "Bengali",
         "jpn": "Japanese", "cmn": "Chinese (Mandarin)", "kor": "Korean", "vie": "Vietnamese", "ind": "Indonesian",
         "tha": "Thai", "swh": "Swahili", "epo": "Esperanto"}


@section("lang_id")
def _lang_id():
    torch.backends.cudnn.enabled = False   # cuDNN has crashed on these dilated 1-D convolutions
    per_lang = 20000
    texts, labels, codes, counts = [], [], [], {}
    for code in LANGS:
        try:
            path = fetch("https://downloads.tatoeba.org/exports/per_language/%s/%s_sentences.tsv.bz2" % (code, code))
        except Exception as e:  # noqa: BLE001
            print("skip", code, e)
            continue
        with bz2.open(path, "rt", encoding="utf-8") as f:
            rows = [line.rstrip("\n").split("\t")[2] for line in f if line.count("\t") >= 2]
        random.Random(1).shuffle(rows)
        rows = [r for r in rows if 2 <= len(r) <= 300][:per_lang]
        if len(rows) < 1000:
            continue
        k = len(codes)
        codes.append(code)
        counts[code] = len(rows)
        texts += rows
        labels += [k] * len(rows)
    order = np.random.RandomState(2).permutation(len(texts))
    texts, labels = [texts[i] for i in order], [labels[i] for i in order]
    n_test = len(texts) // 10
    te_x, te_y, tr_x, tr_y = texts[:n_test], labels[:n_test], texts[n_test:], labels[n_test:]
    tok = byte_tokenizer(max_length=256, min_length=1)
    model = ByteCNN(len(codes))
    secs = train_loop(model, byte_batches(tr_x, tr_y, tok), 12000 if DEVICE == "cuda" else 1500, 3e-3,
                      lambda m, x, y: F.cross_entropy(m(x), y))
    preds, acc = byte_accuracy(model, te_x, te_y, tok)
    per = {codes[k]: round(float(np.mean([p == k for p, t in zip(preds, te_y) if t == k])), 4) for k in range(len(codes))}
    short = [i for i, t in enumerate(te_x) if len(t) <= 20]
    acc_short = float(np.mean([preds[i] == te_y[i] for i in short]))
    deploy = WithSoftmax(model.cpu()).eval()
    names = [LANGS[c] for c in codes]
    export_model(deploy, OUT + "/lang_id.nnp", [-1, -1], tokenizer=tok,
                 metadata={"task": "language identification", "labels": names, "codes": codes})
    samples = ["Where is the train station?", "¿Dónde está la estación de tren?", "Où est la gare ?", "Wo ist der Bahnhof?",
               "Где вокзал?", "駅はどこですか？", "火车站在哪里？", "기차역이 어디예요?", "Kituo cha treni kiko wapi?",
               "Ga tàu ở đâu?", "Dov'è la stazione?", "Tren istasyonu nerede?", "x"]
    export_byte_text_test_vectors(deploy, OUT + "/lang_id_test.nnp", samples, tok)
    card("lang_id", title="Language identification (%d languages)" % len(codes), kind="text classification",
         output="probabilities over: " + ", ".join(names), source="trained in this notebook (neuralnet ByteCNN, %d parameters)" %
         sum(p.numel() for p in model.parameters()), license="Apache-2.0 (weights); training data CC BY 2.0 FR",
         attribution="Training sentences from Tatoeba (https://tatoeba.org), CC BY 2.0 FR",
         metrics={"test_accuracy": round(acc, 4), "test_accuracy_texts_up_to_20_chars": round(acc_short, 4),
                  "per_language_accuracy": per, "train_seconds": secs, "sentences_per_language": counts},
         use="detect the language of a sentence or message; very short inputs (1-3 words) are naturally ambiguous",
         cli="printf 'Wo ist der Bahnhof?\\n' | neuralnet text lang_id.nnp")


@section("spam")
def _spam():
    torch.backends.cudnn.enabled = False   # cuDNN has crashed on these dilated 1-D convolutions
    path = fetch("https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", "sms_spam.zip")
    with zipfile.ZipFile(path) as z:
        raw = z.read("SMSSpamCollection").decode("utf-8", errors="replace")
    rows = [line.split("\t", 1) for line in raw.splitlines() if "\t" in line]
    texts, labels = [r[1] for r in rows], [1 if r[0] == "spam" else 0 for r in rows]
    order = np.random.RandomState(3).permutation(len(texts))
    texts, labels = [texts[i] for i in order], [labels[i] for i in order]
    n_test = len(texts) // 5
    te_x, te_y, tr_x, tr_y = texts[:n_test], labels[:n_test], texts[n_test:], labels[n_test:]
    tok = byte_tokenizer(max_length=512, min_length=1)
    model = ByteCNN(2, width=128)
    w = torch.tensor([1.0, 3.0], device=DEVICE)
    secs = train_loop(model, byte_batches(tr_x, tr_y, tok, 64), 3000 if DEVICE == "cuda" else 800, 2e-3,
                      lambda m, x, y: F.cross_entropy(m(x), y, weight=w), wd=1e-3)
    preds, acc = byte_accuracy(model, te_x, te_y, tok)
    tp = sum(p == 1 and t == 1 for p, t in zip(preds, te_y))
    fp = sum(p == 1 and t == 0 for p, t in zip(preds, te_y))
    fn = sum(p == 0 and t == 1 for p, t in zip(preds, te_y))
    deploy = WithSoftmax(model.cpu()).eval()
    export_model(deploy, OUT + "/spam.nnp", [-1, -1], tokenizer=tok, metadata={"task": "SMS / short message spam", "labels": ["ham", "spam"]})
    export_byte_text_test_vectors(deploy, OUT + "/spam_test.nnp", TEXTS_EN + te_x[:20], tok)
    card("spam", title="Short-message spam classifier", kind="text classification", output="probabilities [ham, spam]",
         source="trained in this notebook (neuralnet ByteCNN)", license="Apache-2.0 (weights); training data CC BY 4.0",
         attribution="SMS Spam Collection, Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository (CC BY 4.0)",
         metrics={"test_accuracy": round(acc, 4), "spam_precision": round(tp / max(tp + fp, 1), 4),
                  "spam_recall": round(tp / max(tp + fn, 1), 4), "test_messages": len(te_y), "train_seconds": secs},
         use="flag spammy SMS, comments and contact-form messages (English, trained on ~4.5k SMS: a starting point, "
             "fine-tune on your own data for best results)",
         cli="printf 'WINNER! claim your prize now\\n' | neuralnet text spam.nnp")


# ================================================================ 7. human activity recognition (trained here)


@section("har")
def _har():
    outer = fetch("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip", "har.zip")
    zf = zipfile.ZipFile(outer)
    if "UCI HAR Dataset.zip" in zf.namelist():      # the UCI download wraps the dataset zip in another zip
        zf = zipfile.ZipFile(io.BytesIO(zf.read("UCI HAR Dataset.zip")))
    signals = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
               "total_acc_x", "total_acc_y", "total_acc_z"]

    def load(split):
        chans = [np.loadtxt(io.StringIO(zf.read("UCI HAR Dataset/%s/Inertial Signals/%s_%s.txt" % (split, s, split)).decode()))
                 for s in signals]
        y = np.loadtxt(io.StringIO(zf.read("UCI HAR Dataset/%s/y_%s.txt" % (split, split)).decode())).astype(int) - 1
        return torch.tensor(np.stack(chans, 1), dtype=torch.float32), torch.tensor(y)

    Xtr, ytr = load("train")
    Xte, yte = load("test")
    mean, std = Xtr.mean((0, 2), keepdim=True), Xtr.std((0, 2), keepdim=True)

    class HAR(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", mean[0:1])
            self.register_buffer("std", std[0:1])
            self.conv = nn.Sequential(nn.Conv1d(9, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                      nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
            self.gru = GRU(64, 64, bidirectional=True)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(128, 6)

        def forward(self, x):                          # x: [N, 9, T] raw sensor values (T = 128 at 50 Hz)
            x = self.conv((x - self.mean) / self.std)
            x = self.gru(x.transpose(1, 2))
            return self.fc(self.drop(x.mean(1)))

    model = HAR()
    Xd, yd = Xtr.to(DEVICE), ytr.to(DEVICE)

    def batches():
        while True:
            idx = torch.randint(0, len(Xd), (64,), device=DEVICE)
            yield Xd[idx], yd[idx]

    secs = train_loop(model, batches(), 4000 if DEVICE == "cuda" else 800, 2e-3, lambda m, x, y: F.cross_entropy(m(x), y))
    model.cpu()
    with torch.no_grad():
        acc = float((model(Xte).argmax(-1) == yte).float().mean())
    names = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
    deploy = WithSoftmax(model).eval()
    export_model(deploy, OUT + "/har.nnp", [-1, 9, -1], metadata={
        "task": "human activity from phone accelerometer + gyroscope", "labels": names, "channels": signals,
        "sample_rate_hz": 50, "window": 128,
        "note": "body_acc = total_acc minus gravity (0.3 Hz Butterworth low-pass), units g; gyro in rad/s; phone on the waist"})
    export_test_vectors(deploy, OUT + "/har_test.nnp", Xte[:256], tolerance=1e-5)
    with open(OUT + "/har_labels.json", "w") as f:
        json.dump(yte[:256].tolist(), f)
    card("har", title="Human activity recognition from phone sensors", kind="sensor sequence classification (1-D CNN + GRU)",
         output="probabilities over: " + ", ".join(names), source="trained in this notebook", license="Apache-2.0 (weights); training data CC BY 4.0",
         attribution="Human Activity Recognition Using Smartphones, Anguita et al., UCI Machine Learning Repository (CC BY 4.0)",
         metrics={"test_accuracy": round(acc, 4), "test_windows": len(yte), "train_seconds": secs},
         use="classify 2.56 s windows (128 samples at 50 Hz) of accelerometer + gyroscope data: walking, stairs, sitting, standing, "
             "lying. Trained with the phone worn on the waist; other placements need fine-tuning",
         cli="neuralnet predict har.nnp < windows.csv   # 9 x 128 values per row")


# ================================================================ 8. OCR text-line reader (trained here, synthetic)

CHARSET = [chr(c) for c in range(32, 127)] + ["€", "£", "°", "µ"]


def find_fonts():
    fonts = []
    for root in ("/usr/share/fonts", "/usr/local/share/fonts", "/opt/conda/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf"):
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(".ttf") and not any(s in f for s in ("Symbol", "Emoji", "cmex", "cmsy", "Math", "STIX")):
                    fonts.append(os.path.join(dirpath, f))
    import matplotlib
    mpl = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    for f in os.listdir(mpl) if os.path.isdir(mpl) else []:
        if f.startswith("DejaVu") and f.endswith(".ttf"):
            fonts.append(os.path.join(mpl, f))
    for url in ("https://github.com/google/fonts/raw/main/apache/roboto/Roboto%5Bwdth,wght%5D.ttf",
                "https://github.com/google/fonts/raw/main/ofl/inter/Inter%5Bopsz,wght%5D.ttf",
                "https://github.com/google/fonts/raw/main/ofl/sourcecodepro/SourceCodePro%5Bwght%5D.ttf",
                "https://github.com/google/fonts/raw/main/ofl/lato/Lato-Regular.ttf",
                "https://github.com/google/fonts/raw/main/ofl/lato/Lato-Bold.ttf",
                "https://github.com/google/fonts/raw/main/ofl/merriweather/Merriweather%5Bopsz,wdth,wght%5D.ttf",
                "https://github.com/google/fonts/raw/main/ofl/oswald/Oswald%5Bwght%5D.ttf",
                "https://github.com/google/fonts/raw/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf"):
        try:
            fonts.append(fetch(url, url.split("/")[-1].replace("%5B", "_").replace("%5D", "").replace(",", "_")))
        except Exception as e:  # noqa: BLE001
            print("font download failed", url, e)
    from PIL import ImageFont
    ok = []
    for f in sorted(set(fonts)):
        try:
            font = ImageFont.truetype(f, 24)
            if font.getbbox("Ag0€")[2] > 0:
                ok.append(f)
        except Exception:  # noqa: BLE001
            pass
    return ok


def random_text(rng, words):
    kind = rng.random()
    if kind < 0.35:
        t = " ".join(rng.choice(words) for _ in range(rng.randint(1, 4)))
        r = rng.random()
        return t.upper() if r < 0.2 else t.capitalize() if r < 0.5 else t
    if kind < 0.65:
        num = lambda: str(round(rng.uniform(0, 999), rng.choice([0, 0, 1, 2])))  # noqa: E731
        return rng.choice([
            lambda: "%s kcal" % num(), lambda: "%sg" % num(), lambda: "%s g" % num(), lambda: "$%.2f" % rng.uniform(0, 500),
            lambda: "€%.2f" % rng.uniform(0, 500), lambda: "£%.2f" % rng.uniform(0, 99), lambda: "%s%%" % num(),
            lambda: "%d-%02d-%02d" % (rng.randint(1990, 2035), rng.randint(1, 12), rng.randint(1, 28)),
            lambda: "%02d:%02d" % (rng.randint(0, 23), rng.randint(0, 59)), lambda: "%s°C" % num(), lambda: "%s µg" % num(),
            lambda: "%s mg" % num(), lambda: "+1 %03d %03d %04d" % (rng.randint(100, 999), rng.randint(0, 999), rng.randint(0, 9999)),
            lambda: "%s x %s" % (num(), num()), lambda: "#%d" % rng.randint(0, 99999), lambda: num(),
            lambda: "%s: %s%s" % (rng.choice(words).capitalize(), num(), rng.choice(["g", "mg", " kcal", "%", ""])),
        ])()
    if kind < 0.85:
        return "".join(rng.choice(CHARSET[1:]) for _ in range(rng.randint(1, 16)))
    return rng.choice(words) + rng.choice([".", ",", "!", "?", ":", ";", ")", "'s"]) + " " + rng.choice(words)


def render_line(rng, text, fonts):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    font = ImageFont.truetype(rng.choice(fonts), rng.randint(18, 56))
    l, t, r, b = font.getbbox(text)
    pad_x, pad_y = rng.randint(1, 12), rng.randint(1, 10)
    W, H = max(1, r - l) + 2 * pad_x, max(1, b - t) + 2 * pad_y
    light = rng.random() < 0.8
    bg = tuple(rng.randint(170, 255) if light else rng.randint(0, 90) for _ in range(3))
    fg = tuple(rng.randint(0, 80) if light else rng.randint(180, 255) for _ in range(3))
    img = Image.new("RGB", (W, H), bg)
    ImageDraw.Draw(img).text((pad_x - l, pad_y - t), text, font=font, fill=fg)
    if rng.random() < 0.3:
        img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.BILINEAR, expand=True, fillcolor=bg)
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.4)))
    a = np.asarray(img).astype(np.float32)
    if rng.random() < 0.5:
        a = a + np.random.RandomState(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 14), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


OCR = {"height": 32, "min_width": 32, "max_width": 2048, "blank": 0, "mean": 0.5, "std": 0.5, "charset": CHARSET}


class CRNN(nn.Module):
    def __init__(self, classes):
        super().__init__()

        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU()]

        self.cnn = nn.Sequential(*block(1, 64), nn.MaxPool2d(2, 2),                     # 16 x W/2
                                 *block(64, 128), nn.MaxPool2d(2, 2),                   # 8 x W/4
                                 *block(128, 256), *block(256, 256), nn.MaxPool2d((2, 1), (2, 1)),   # 4 x W/4
                                 *block(256, 256), nn.MaxPool2d((2, 1), (2, 1)),        # 2 x W/4
                                 nn.Conv2d(256, 256, (2, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU())   # 1 x W/4
        self.rnn = LSTM(256, 192, num_layers=2, bidirectional=True, dropout=0.1)
        self.fc = nn.Linear(384, classes)

    def forward(self, x):                      # [N, 1, 32, W] -> [N, W/4, classes] (logits; CTC decode in C++)
        f = self.cnn(x).flatten(1, 2).transpose(1, 2)
        return self.fc(self.rnn(f))


class LineData(torch.utils.data.IterableDataset):
    def __init__(self, fonts, words, batch, seed):
        self.fonts, self.words, self.batch, self.seed = fonts, words, batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 7919)
        index = {c: i + 1 for i, c in enumerate(CHARSET)}
        while True:
            xs, targets, lens = [], [], []
            for _ in range(self.batch):
                text = random_text(rng, self.words).strip() or "0"
                xs.append(ocr_preprocess(render_line(rng, text, self.fonts), OCR)[0])
                targets += [index[c] for c in text]
                lens.append(len(text))
            W = max(x.shape[-1] for x in xs)
            X = torch.stack([F.pad(x, (0, W - x.shape[-1]), mode="replicate") for x in xs])
            yield X, torch.tensor(targets), torch.tensor(lens)


@section("ocr_line")
def _ocr():
    from transformers import AutoTokenizer
    vocab = AutoTokenizer.from_pretrained("bert-base-uncased").get_vocab()
    words = [w for w in vocab if w.isalpha() and w.isascii() and len(w) > 1] + [str(i) for i in range(100)]
    fonts = find_fonts()
    if len(fonts) < 3:
        raise RuntimeError("not enough fonts found: %r" % fonts)
    test_font = fonts[-1]                           # never seen in training
    train_fonts = fonts[:-1]
    model = CRNN(len(CHARSET) + 1)
    loader = torch.utils.data.DataLoader(LineData(train_fonts, words, 48, 1), batch_size=None, num_workers=4)
    it = iter(loader)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def batches():
        while True:
            X, tg, ln = next(it)
            yield X.to(DEVICE), tg.to(DEVICE), ln.to(DEVICE)

    def loss_fn(m, X, tg, ln):
        lp = F.log_softmax(m(X), -1).transpose(0, 1)   # [T, N, C]
        return ctc(lp, tg, torch.full((X.shape[0],), lp.shape[0], dtype=torch.long, device=DEVICE), ln)

    steps = 16000 if DEVICE == "cuda" else 1500
    secs = train_loop(model, batches(), steps, 1e-3, loss_fn, log_every=1000)
    model.cpu().eval()

    def evaluate(fonts_, n, seed):
        rng = random.Random(seed)
        exact, errs, chars = 0, 0, 0
        for _ in range(n):
            text = random_text(rng, words).strip() or "0"
            with torch.no_grad():
                got, _ = ctc_greedy_decode(model(ocr_preprocess(render_line(rng, text, fonts_), OCR))[0], CHARSET)
            exact += got == text
            errs += edit_distance(got, text)
            chars += len(text)
        return round(exact / n, 4), round(1 - errs / max(chars, 1), 4)

    acc_train_fonts, char_train_fonts = evaluate(train_fonts, 600, 77)
    acc_new_font, char_new_font = evaluate([test_font], 300, 78)
    export_model(model, OUT + "/ocr_line.nnp", [-1, 1, 32, -1], metadata={"task": "read one line of printed text", "ocr": OCR})
    rng = random.Random(5)
    first = ocr_preprocess(render_line(rng, "Protein 12.5g", train_fonts), OCR)[0]
    first = F.pad(first, (0, max(0, 160 - first.shape[-1])), mode="replicate")[..., :160]
    X = torch.stack([first] + [torch.randn(1, 32, 160) for _ in range(3)])
    export_test_vectors(model, OUT + "/ocr_line_test.nnp", X, tolerance=1e-4)
    from PIL import Image as PILImage
    files, imgs = [], []
    for i, text in enumerate(["Energy 250 kcal", "Protein 12.5g", "Total: $43.99", "2026-12-22 07:30", "Hello, World!",
                              "Fat 3.1 g (5%)", "Sodium 480mg", "neuralnet reads text"]):
        img = render_line(random.Random(100 + i), text, [test_font])
        PILImage.fromarray(img).save("%s/ocr_line_sample_%d.png" % (OUT, i))
        files.append("ocr_line_sample_%d.png" % i)
        imgs.append(torch.from_numpy(img))
    texts, _ = export_ocr_test(model, OUT + "/ocr_line_test_images.nnp", files, imgs, OCR)
    card("ocr_line", title="Printed text-line reader (CRNN + CTC)", kind="OCR recognition (CNN + bidirectional LSTM)",
         output="the text in a cropped single-line image", source="trained in this notebook on synthetic text lines",
         license="Apache-2.0 (weights); trained on synthetic renders of OFL / Apache / Bitstream Vera licensed fonts",
         attribution="Fonts: DejaVu, Liberation and Google Fonts families (Roboto, Inter, Source Code Pro, Lato, Merriweather, "
                     "Oswald, Montserrat) as available: %s" % ", ".join(os.path.basename(f) for f in fonts),
         metrics={"exact_line_accuracy_training_fonts": acc_train_fonts, "char_accuracy_training_fonts": char_train_fonts,
                  "exact_line_accuracy_unseen_font": acc_new_font, "char_accuracy_unseen_font": char_new_font,
                  "sample_reads": dict(zip(files, texts)), "train_steps": steps, "train_seconds": secs},
         charset="".join(CHARSET),
         use="read printed text from a cropped line: labels, prices, numbers, dates, screenshots. Needs a crop of one line "
             "(no text detection included). Handwriting is out of scope",
         cli="neuralnet ocr ocr_line.nnp line.png")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ================================================================ 8b. text-line detector (trained here, synthetic pages)

TEXTLINES = {"preprocess": {"size": [640, 640], "resize": "letterbox", "filter": "area", "pad_value": 255.0, "scale": 1 / 255,
                            "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
             "stride": 4, "threshold": 0.3, "box_threshold": 0.5, "shrink": 0.2, "min_pixels": 3}


class TextLineNet(nn.Module):
    """Small FPN: MobileNet-style encoder to 1/32, top-down merge to 1/4, one 'text here' map (sigmoid)."""

    def __init__(self):
        super().__init__()

        def cbr(cin, cout, s=1):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

        def ds(cin, cout, s=1):   # depthwise 3x3 + pointwise 1x1
            return nn.Sequential(nn.Conv2d(cin, cin, 3, s, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(),
                                 nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

        self.s2 = nn.Sequential(cbr(3, 16, 2), ds(16, 32, 2), ds(32, 32))                 # 1/4
        self.s3 = nn.Sequential(ds(32, 64, 2), ds(64, 64), ds(64, 64))                    # 1/8
        self.s4 = nn.Sequential(ds(64, 96, 2), ds(96, 96), ds(96, 96), ds(96, 96))        # 1/16
        self.s5 = nn.Sequential(ds(96, 128, 2), ds(128, 128), ds(128, 128))               # 1/32
        self.l2, self.l3, self.l4, self.l5 = (nn.Conv2d(c, 48, 1) for c in (32, 64, 96, 128))
        self.head = nn.Sequential(ds(48, 48), ds(48, 48), nn.Conv2d(48, 32, 1), nn.ReLU(), nn.Conv2d(32, 1, 1), nn.Sigmoid())

    def forward(self, x):
        c2 = self.s2(x)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        p = self.l5(c5)
        p = self.l4(c4) + F.interpolate(p, scale_factor=2.0, mode="nearest")
        p = self.l3(c3) + F.interpolate(p, scale_factor=2.0, mode="nearest")
        p = self.l2(c2) + F.interpolate(p, scale_factor=2.0, mode="nearest")
        return self.head(p)


def mono_fonts(fonts):
    m = [f for f in fonts if any(k in os.path.basename(f).lower() for k in ("mono", "code", "courier"))]
    return m or fonts


def page_text(rng, words, kind):
    if kind == "mrz":
        return "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<<<<") for _ in range(rng.randint(30, 44)))
    t = random_text(rng, words).strip()
    return t or rng.choice(words)


def make_page(rng, fonts, words, size=640):
    """A synthetic page (letterboxed like inference: content top-left, white padding) and its line boxes."""
    from PIL import Image, ImageDraw, ImageFont
    long_side = size
    aspect = rng.uniform(0.45, 2.2)
    w, h = (long_side, max(64, int(long_side / aspect))) if aspect >= 1 else (max(64, int(long_side * aspect)), long_side)
    mode = rng.random()
    if mode < 0.5:
        bg = tuple(rng.randint(200, 255) for _ in range(3))
    elif mode < 0.65:
        bg = tuple(rng.randint(150, 235) for _ in range(3))
    elif mode < 0.82:
        bg = tuple(rng.randint(0, 70) for _ in range(3))
    else:
        bg = tuple(rng.randint(0, 255) for _ in range(3))
    dark = sum(bg) / 3 < 128
    img = Image.new("RGB", (w, h), bg)
    if rng.random() < 0.25:   # gradient / blotches so the background isn't flat
        a = np.asarray(img).astype(np.float32)
        gy = np.linspace(0, 1, h)[:, None, None]
        gx = np.linspace(0, 1, w)[None, :, None]
        a += (rng.uniform(-60, 60) * gy + rng.uniform(-60, 60) * gx)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)

    def ink():
        if rng.random() < 0.1:   # coloured text
            return tuple(rng.randint(0, 255) for _ in range(3))
        return tuple(rng.randint(185, 255) for _ in range(3)) if dark else tuple(rng.randint(0, 90) for _ in range(3))

    taken = np.zeros((h // 8 + 1, w // 8 + 1), bool)   # coarse occupancy so blocks don't overlap

    def free(x1, y1, x2, y2):
        return not taken[max(0, y1 // 8):y2 // 8 + 1, max(0, x1 // 8):x2 // 8 + 1].any()

    def take(x1, y1, x2, y2):
        taken[max(0, y1 // 8):y2 // 8 + 1, max(0, x1 // 8):x2 // 8 + 1] = True

    boxes = []

    def put(x, y, text, font, color):
        """Draws one segment; its box spans the font's line height (so '....' and 'Ag' get the same height)."""
        l, _, r, _ = d.textbbox((x, y), text, font=font)
        _, at, _, ab = d.textbbox((x, y), "Ag|", font=font)
        if r - l < 2:
            return None
        d.text((x, y), text, font=font, fill=color)
        boxes.append([l, at, r, ab])
        return l, at, r, ab

    for _ in range(rng.randint(1, 4)):
        kind = rng.choices(["paragraph", "receipt", "table", "heading", "scatter", "mrz"], [30, 20, 18, 12, 14, 6])[0]
        fpath = rng.choice(mono_fonts(fonts) if kind in ("receipt", "mrz") else fonts)
        px = rng.choice([rng.randint(9, 16), rng.randint(12, 26), rng.randint(20, 48)]) if kind != "heading" else rng.randint(24, 64)
        font = ImageFont.truetype(fpath, px)
        color = ink()
        bw, lines = rng.randint(min(w, 120), w), rng.randint(1, 14 if kind != "heading" else 2)
        lh = int(px * rng.uniform(1.25, 2.0))
        bh = lines * lh
        for _try in range(12):
            bx, by = rng.randint(0, max(0, w - bw)), rng.randint(0, max(0, h - bh))
            if free(bx, by, bx + bw, by + bh):
                break
        else:
            continue
        take(bx, by, bx + bw, by + bh)
        if kind == "scatter":
            for _ in range(rng.randint(2, 10)):
                f2 = ImageFont.truetype(rng.choice(fonts), rng.randint(9, 40))
                x, y = rng.randint(bx, bx + bw), rng.randint(by, by + bh)
                t = page_text(rng, words, "scatter")
                l, t0, r, b0 = d.textbbox((x, y), t, font=f2)
                if r <= w and b0 <= h and all(r < bb[0] - 4 or l > bb[2] + 4 or b0 < bb[1] - 4 or t0 > bb[3] + 4 for bb in boxes):
                    put(x, y, t, f2, ink())
            continue
        for i in range(lines):
            y = by + i * lh
            if y + lh > h:
                break
            if kind in ("receipt", "table"):
                left = page_text(rng, words, kind)
                right = rng.choice(["%.2f" % rng.uniform(0, 300), "%dg" % rng.randint(0, 999), "%d%%" % rng.randint(0, 100),
                                    "x%d" % rng.randint(1, 9), "%d kcal" % rng.randint(0, 900)])
                a = put(bx, y, left, font, color)
                rw = d.textbbox((0, 0), right, font=font)[2]
                if a and bx + bw - rw > a[2] + 2 * px:
                    put(bx + bw - rw, y, right, font, color)
                if kind == "table" and rng.random() < 0.6:   # rules between rows: lines near text that are NOT text
                    yy = y + lh - max(1, (lh - px) // 3)
                    d.line([(bx, yy), (bx + bw, yy)], fill=color, width=rng.randint(1, 2))
            else:
                text, tries = page_text(rng, words, kind), 0
                while tries < 6 and d.textbbox((0, 0), text + " x", font=font)[2] < bw * rng.uniform(0.5, 1.0):
                    text += " " + rng.choice(words)
                    tries += 1
                while len(text) > 1 and d.textbbox((0, 0), text, font=font)[2] > bw:
                    text = text[:-1]
                tw = d.textbbox((0, 0), text, font=font)[2]
                x = bx + (bw - tw) // 2 if rng.random() < 0.2 else bx
                put(x, y, text, font, color)

    # Clutter that is not text: rules, boxes, blocks, barcodes, dots, circles.
    for _ in range(rng.randint(0, 8)):
        c = ink() if rng.random() < 0.7 else tuple(rng.randint(0, 255) for _ in range(3))
        x1, y1 = rng.randint(0, w - 1), rng.randint(0, h - 1)
        x2, y2 = min(w - 1, x1 + rng.randint(5, w // 2)), min(h - 1, y1 + rng.randint(5, h // 2))
        k = rng.random()
        if any(not (x2 < b[0] or x1 > b[2] or y2 < b[1] or y1 > b[3]) for b in boxes) and k > 0.35:
            continue   # big clutter must not cover text (thin rules may)
        if k < 0.35:
            d.line([(x1, y1), (x2, y1 if rng.random() < 0.5 else y2)], fill=c, width=rng.randint(1, 3))
        elif k < 0.5:
            d.rectangle([x1, y1, x2, y2], outline=c, width=rng.randint(1, 3))
        elif k < 0.62:
            d.rectangle([x1, y1, x2, y2], fill=c)
        elif k < 0.78:
            x = x1
            while x < x2:   # barcode
                wbar = rng.randint(1, 4)
                d.rectangle([x, y1, x + wbar - 1, min(y2, y1 + 60)], fill=c)
                x += wbar + rng.randint(1, 4)
        elif k < 0.9:
            r = rng.randint(3, 40)
            d.ellipse([x1, y1, x1 + r, y1 + r], outline=c, width=rng.randint(1, 3))
        else:
            for _ in range(rng.randint(5, 60)):
                xx, yy = rng.randint(0, w - 3), rng.randint(0, h - 3)
                d.rectangle([xx, yy, xx + 1, yy + 1], fill=c)

    # Camera-ish damage: small rotation, blur, noise, JPEG.
    from PIL import ImageFilter
    if rng.random() < 0.35:
        ang = rng.uniform(-3, 3)
        img = img.rotate(ang, resample=Image.BILINEAR, fillcolor=bg)
        cx, cy, t = w / 2, h / 2, math.radians(-ang)
        rot = []
        for (x1, y1, x2, y2) in boxes:
            pts = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
            pts = [(cx + (x - cx) * math.cos(t) - (y - cy) * math.sin(t), cy + (x - cx) * math.sin(t) + (y - cy) * math.cos(t)) for x, y in pts]
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            # axis-aligned box of the rotated line, trimmed back towards the line's own height
            hh = (y2 - y1)
            mid = (min(ys) + max(ys)) / 2
            rot.append([min(xs), mid - hh / 2, max(xs), mid + hh / 2])
        boxes = rot
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    a = np.asarray(img).astype(np.float32)
    if rng.random() < 0.5:
        a = a + np.random.RandomState(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 12), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.4:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(30, 90))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    page = np.full((size, size, 3), 255, np.uint8)
    page[:h, :w] = np.asarray(img)
    boxes = [[max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)] for x1, y1, x2, y2 in boxes]
    return page, [b for b in boxes if b[2] - b[0] >= 2 and b[3] - b[1] >= 2], (w, h)


def text_targets(boxes, size=640, stride=4, shrink=0.2):
    """Shrunk line boxes rasterised at 1/stride, plus a weight map that ignores text too small to learn."""
    n = size // stride
    target = np.zeros((n, n), np.float32)
    weight = np.ones((n, n), np.float32)
    centers = (np.arange(n) + 0.5) * stride
    for x1, y1, x2, y2 in boxes:
        hgt = y2 - y1
        s = shrink * hgt
        ys = (centers >= y1 + s) & (centers <= y2 - s)
        xs = (centers >= x1 + s) & (centers <= x2 - s)
        if hgt < 7 or not ys.any() or not xs.any():   # too small for a 1/4 map: don't punish either answer
            yy = (centers >= y1) & (centers <= y2)
            xx = (centers >= x1) & (centers <= x2)
            weight[np.ix_(yy, xx)] = 0.0
            continue
        target[np.ix_(ys, xs)] = 1.0
    return target, weight


class PageData(torch.utils.data.IterableDataset):
    def __init__(self, fonts, words, batch, seed):
        self.fonts, self.words, self.batch, self.seed = fonts, words, batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 7919)
        while True:
            xs, ts, ws = [], [], []
            for _ in range(self.batch):
                page, boxes, _ = make_page(rng, self.fonts, self.words)
                t, wgt = text_targets(boxes, shrink=TEXTLINES["shrink"])
                xs.append((torch.from_numpy(page).permute(2, 0, 1).float() / 255 - 0.5) / 0.5)
                ts.append(torch.from_numpy(t))
                ws.append(torch.from_numpy(wgt))
            yield torch.stack(xs), torch.stack(ts)[:, None], torch.stack(ws)[:, None]


def box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@section("textlines")
def _textlines():
    from transformers import AutoTokenizer
    from PIL import Image as PILImage
    vocab = AutoTokenizer.from_pretrained("bert-base-uncased").get_vocab()
    words = [w for w in vocab if w.isalpha() and w.isascii() and len(w) > 1] + [str(i) for i in range(100)]
    fonts = find_fonts()
    test_font = fonts[-1]
    train_fonts = fonts[:-1]
    model = TextLineNet()
    loader = torch.utils.data.DataLoader(PageData(train_fonts, words, 12, 3), batch_size=None, num_workers=4)
    it = iter(loader)

    def batches():
        while True:
            X, T, W = next(it)
            yield X.to(DEVICE), T.to(DEVICE), W.to(DEVICE)

    def loss_fn(m, X, T, W):
        p = m(X).clamp(1e-6, 1 - 1e-6)
        bce = (F.binary_cross_entropy(p, T, reduction="none") * W).sum() / W.sum().clamp(min=1)
        inter = (p * T * W).sum()
        dice = 1 - (2 * inter + 1) / ((p * W).sum() + (T * W).sum() + 1)
        return bce + dice

    steps = 9000 if DEVICE == "cuda" else 300
    secs = train_loop(model, batches(), steps, 2e-3, loss_fn, log_every=500)
    model.cpu().eval()

    def evaluate(fonts_, n, seed):
        rng = random.Random(seed)
        tp = fp = fn = 0
        for _ in range(n):
            page, truth, (w, h) = make_page(rng, fonts_, words)
            truth = [b for b in truth if b[3] - b[1] >= 7]   # the size the model is trained to find
            with torch.no_grad():
                x, sx, sy = preprocess_image(page[:h, :w], TEXTLINES["preprocess"])
                found = decode_text_lines(model(x)[0, 0].numpy(), TEXTLINES, sx, sy, w, h)
            used = set()
            for b in found:
                best, bi = 0.0, -1
                for i, t in enumerate(truth):
                    if i not in used:
                        v = box_iou(b, t)
                        if v > best:
                            best, bi = v, i
                if best >= 0.5:
                    used.add(bi)
                    tp += 1
                else:
                    fp += 1
            fn += len(truth) - len(used)
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return round(prec, 4), round(rec, 4), round(2 * prec * rec / max(1e-9, prec + rec), 4)

    p_tr, r_tr, f_tr = evaluate(train_fonts, 200, 91)
    p_new, r_new, f_new = evaluate([test_font], 200, 92)
    print("textlines train fonts P/R/F", p_tr, r_tr, f_tr, "unseen font", p_new, r_new, f_new, flush=True)

    meta = {"task": "find lines of printed text (for OCR)", "textlines": TEXTLINES}
    export_model(model, OUT + "/textlines.nnp", [-1, 3, 640, 640], metadata=meta)
    rng = random.Random(1234)
    files, imgs = [], []
    for i in range(3):
        page, _, (w, h) = make_page(rng, [test_font], words)
        PILImage.fromarray(page[:h, :w]).save("%s/textlines_sample_%d.png" % (OUT, i))
        files.append("textlines_sample_%d.png" % i)
        imgs.append(page[:h, :w])
    x0, _, _ = preprocess_image(imgs[0], TEXTLINES["preprocess"])
    export_test_vectors(model, OUT + "/textlines_test.nnp", x0, tolerance=1e-4)
    export_preprocess_test(OUT + "/textlines_test_preprocess.nnp", files[0], imgs[0], TEXTLINES["preprocess"])
    found = export_text_lines_test(model, OUT + "/textlines_test_images.nnp", files, imgs, TEXTLINES)
    card("textlines", title="Printed text-line detector (small FPN, DBNet-style map)",
         kind="text detection (fully convolutional, MobileNet-style encoder + FPN)",
         output="boxes around each line of printed text, for the OCR model to read",
         source="trained in this notebook on synthetic pages",
         license="Apache-2.0 (weights); trained on synthetic renders of OFL / Apache / Bitstream Vera licensed fonts",
         attribution="Fonts: DejaVu, Liberation and Google Fonts families as available: %s" % ", ".join(os.path.basename(f) for f in fonts),
         metrics={"precision_training_fonts": p_tr, "recall_training_fonts": r_tr, "f1_training_fonts": f_tr,
                  "precision_unseen_font": p_new, "recall_unseen_font": r_new, "f1_unseen_font": f_new,
                  "iou_threshold": 0.5, "eval_pages": 200, "sample_lines_found": [len(b) for b in found],
                  "train_steps": steps, "train_seconds": secs},
         use="find text lines in screenshots, labels, receipts and documents, then read each with ocr_line. Horizontal "
             "printed text (up to a few degrees of tilt); not handwriting, curved or vertical text. Synthetic training "
             "data: expect it to need fine-tuning for hard real photos",
         cli="neuralnet lines textlines.nnp page.png")


# ================================================================ 9. photo quality (trained here, MobileNetV3-small)

QUALITY = ["good", "blurry", "too_dark", "overexposed"]


def quality_sources():
    """Public-domain / CC0 photos from scikit-image plus procedural scenes."""
    from skimage import data as skdata
    names = ["astronaut", "coffee", "chelsea", "rocket", "hubble_deep_field", "immunohistochemistry", "retina", "skin", "cat"]
    imgs = []
    for n in names:
        try:
            a = getattr(skdata, n)()
            if a.ndim == 3 and a.shape[2] >= 3:
                imgs.append(torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float() / 255)
        except Exception:  # noqa: BLE001
            pass
    return imgs


def procedural(rng_t, size=256):
    g = torch.Generator().manual_seed(int(rng_t.integers(0, 1 << 31)))
    base = F.interpolate(torch.rand(1, 3, 4, 4, generator=g), size=(size, size), mode="bicubic", align_corners=False)[0]
    img = base.clamp(0, 1)
    yy, xx = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing="ij")
    for _ in range(int(torch.randint(5, 25, (1,), generator=g))):
        cx, cy, r = [float(v) for v in torch.rand(3, generator=g) * torch.tensor([size, size, size / 4])]
        col = torch.rand(3, 1, 1, generator=g)
        if torch.rand(1, generator=g) < 0.5:
            m = ((xx - cx) ** 2 + (yy - cy) ** 2) < r * r
        else:
            m = ((xx - cx).abs() < r) & ((yy - cy).abs() < r * float(torch.rand(1, generator=g) + 0.2))
        img = torch.where(m[None], col, img)
    if torch.rand(1, generator=g) < 0.7:   # fine texture so "sharp" has real detail
        img = img + 0.08 * (torch.rand(1, size, size, generator=g) - 0.5)
    return img.clamp(0, 1)


def gaussian_blur(img, sigma):
    k = int(sigma * 3) * 2 + 1
    x = torch.arange(k).float() - k // 2
    w = torch.exp(-x ** 2 / (2 * sigma ** 2))
    w = w / w.sum()
    c = img.shape[0]
    img = F.conv2d(F.pad(img[None], (k // 2, k // 2, 0, 0), mode="reflect"), w.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    img = F.conv2d(F.pad(img, (0, 0, k // 2, k // 2), mode="reflect"), w.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return img[0]


def motion_blur(img, length, horizontal):
    k = max(3, int(length) | 1)
    c = img.shape[0]
    w = torch.ones(c, 1, 1, k) / k if horizontal else torch.ones(c, 1, k, 1) / k
    pad = (k // 2, k // 2, 0, 0) if horizontal else (0, 0, k // 2, k // 2)
    return F.conv2d(F.pad(img[None], pad, mode="reflect"), w, groups=c)[0]


def quality_sample(rng, photos, size=224):
    src = photos[rng.integers(len(photos))] if (photos and rng.random() < 0.6) else procedural(rng)
    _, h, w = src.shape
    s = int(rng.integers(min(h, w) // 3, min(h, w) + 1))
    y0, x0 = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
    img = F.interpolate(src[None, :, y0:y0 + s, x0:x0 + s], size=(size, size), mode="area")[0]
    if rng.random() < 0.5:
        img = img.flip(-1)
    img = (img * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-0.05, 0.05))).clamp(0, 1)
    label = int(rng.integers(4))
    if label == 1:
        img = gaussian_blur(img, float(rng.uniform(1.8, 6))) if rng.random() < 0.6 else motion_blur(img, rng.uniform(7, 25), rng.random() < 0.5)
    elif label == 2:
        img = (img ** float(rng.uniform(1.6, 3.0))) * float(rng.uniform(0.06, 0.3))
    elif label == 3:
        img = (img * float(rng.uniform(2.2, 4.0)) + float(rng.uniform(0.1, 0.4))).clamp(0, 1)
    img = (img + float(rng.uniform(0, 0.02)) * torch.randn(img.shape)).clamp(0, 1)
    return img, label


@section("photo_quality")
def _quality():
    import torchvision
    photos = quality_sources()
    model = torchvision.models.mobilenet_v3_small(weights=None, num_classes=len(QUALITY))
    rng = np.random.default_rng(4)

    def batches():
        while True:
            xs, ys = zip(*[quality_sample(rng, photos) for _ in range(48)])
            yield torch.stack(xs).to(DEVICE), torch.tensor(ys, device=DEVICE)

    secs = train_loop(model, batches(), 3000 if DEVICE == "cuda" else 400, 2e-3, lambda m, x, y: F.cross_entropy(m(x), y),
                      log_every=500)
    model.cpu().eval()
    rng_t = np.random.default_rng(99)
    test = [quality_sample(rng_t, photos) for _ in range(600)]
    with torch.no_grad():
        pred = model(torch.stack([t[0] for t in test])).argmax(-1).tolist()
    acc = float(np.mean([p == t[1] for p, t in zip(pred, test)]))
    pre = {"size": [224, 224], "resize": "stretch", "pad_value": 0.0, "scale": 1 / 255, "mean": [0, 0, 0], "std": [1, 1, 1],
           "channels": "rgb", "filter": "area"}
    deploy = WithSoftmax(model).eval()
    export_model(deploy, OUT + "/photo_quality.nnp", [-1, 3, 224, 224], metadata={
        "task": "photo quality check", "classify": {"preprocess": pre, "labels": QUALITY}})
    export_test_vectors(deploy, OUT + "/photo_quality_test.nnp", torch.stack([t[0] for t in test[:12]]), tolerance=1e-4)
    from PIL import Image as PILImage
    from skimage import data as skdata
    coffee = skdata.coffee()
    PILImage.fromarray(coffee).save(OUT + "/photo_quality_coffee.png")
    export_preprocess_test(OUT + "/photo_quality_test_preprocess.nnp", "photo_quality_coffee.png", torch.from_numpy(coffee), pre)
    card("photo_quality", title="Photo quality check (MobileNetV3-small)", kind="image classification",
         output="probabilities over: " + ", ".join(QUALITY), source="trained in this notebook (torchvision MobileNetV3-small architecture, "
         "no pretrained weights)", license="Apache-2.0 (weights); trained on public-domain scikit-image sample photos and procedural images",
         attribution="scikit-image sample data (public domain / CC0 images)",
         metrics={"synthetic_test_accuracy": round(acc, 4), "train_seconds": secs},
         use="give quick 'retake the photo' feedback on obviously blurry, dark or blown-out photos. Judged after shrinking to "
             "224 px, so slight blur in a large photo may pass. A starting point: fine-tune on your own uploads",
         cli="neuralnet classify photo_quality.nnp photo.jpg")


# ================================================================ 10. doodle recognition (trained here, Quick, Draw!)

DOODLES = ["apple", "banana", "bicycle", "bird", "book", "butterfly", "cake", "car", "cat", "chair", "clock", "cloud", "cup",
           "dog", "donut", "eye", "face", "fish", "flower", "guitar", "hamburger", "hand", "house", "ice cream", "key",
           "leaf", "lightning", "moon", "mountain", "mushroom", "pizza", "rabbit", "rainbow", "scissors", "smiley face",
           "snowman", "star", "sun", "tree", "umbrella"]


class DoodleNet(nn.Module):
    """Small ResNet for 28 x 28 doodles. Takes normal images (dark lines on a light background)."""

    def __init__(self, classes):
        super().__init__()

        def cbr(cin, cout, s=1):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

        self.stem = cbr(1, 64)
        self.b1, self.b2 = cbr(64, 64), cbr(64, 64)
        self.down1 = cbr(64, 128, 2)
        self.b3, self.b4 = cbr(128, 128), cbr(128, 128)
        self.down2 = cbr(128, 256, 2)
        self.b5, self.b6 = cbr(256, 256), cbr(256, 256)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(256, classes)

    def forward(self, x):                      # x: [N, 3, 28, 28] in 0..1, dark strokes on light background
        x = 1.0 - x.mean(1, keepdim=True)       # strokes -> 1, like the Quick, Draw! bitmaps
        x = self.stem(x)
        x = x + self.b2(self.b1(x))
        x = self.down1(x)
        x = x + self.b4(self.b3(x))
        x = self.down2(x)
        x = x + self.b6(self.b5(x))
        return self.fc(self.drop(x.mean((2, 3))))


@section("doodle")
def _doodle():
    per_class = 15000
    xs, ys = [], []
    for k, name in enumerate(DOODLES):
        path = fetch("https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/%s.npy" % name.replace(" ", "%20"),
                     "qd_%s.npy" % name.replace(" ", "_"))
        a = np.load(path, mmap_mode="r")[:per_class + 1000]
        xs.append(np.asarray(a))
        ys.append(np.full(len(a), k))
        os.remove(path)                         # keep disk use down
    X = torch.from_numpy(np.concatenate(xs)).view(-1, 1, 28, 28)
    Y = torch.from_numpy(np.concatenate(ys))
    test_mask = torch.zeros(len(Y), dtype=torch.bool)
    off = 0
    for a in xs:
        test_mask[off + per_class:off + len(a)] = True
        off += len(a)
    Xtr, Ytr, Xte, Yte = X[~test_mask], Y[~test_mask], X[test_mask], Y[test_mask]
    model = DoodleNet(len(DOODLES))
    Xd, Yd = Xtr.to(DEVICE), Ytr.to(DEVICE)

    def batches():
        while True:
            idx = torch.randint(0, len(Xd), (256,), device=DEVICE)
            img = 1.0 - Xd[idx].float() / 255            # to dark-on-light, the way users draw
            if torch.rand(1).item() < 0.5:
                img = img.flip(-1)
            yield img.repeat(1, 3, 1, 1), Yd[idx]

    secs = train_loop(model, batches(), 12000 if DEVICE == "cuda" else 800, 3e-3, lambda m, x, y: F.cross_entropy(m(x), y, label_smoothing=0.05),
                      log_every=1000)
    model.cpu().eval()
    with torch.no_grad():
        logits = torch.cat([model((1.0 - Xte[i:i + 2048].float() / 255).repeat(1, 3, 1, 1)) for i in range(0, len(Xte), 2048)])
    top1 = float((logits.argmax(-1) == Yte).float().mean())
    top3 = float((logits.topk(3, -1).indices == Yte[:, None]).any(-1).float().mean())
    pre = {"size": [28, 28], "resize": "letterbox", "pad_value": 255.0, "scale": 1 / 255, "mean": [0, 0, 0], "std": [1, 1, 1],
           "channels": "rgb", "filter": "area"}
    deploy = WithSoftmax(model).eval()
    export_model(deploy, OUT + "/doodle.nnp", [-1, 3, 28, 28], metadata={"task": "doodle recognition", "classify": {"preprocess": pre, "labels": DOODLES}})
    sample = (1.0 - Xte[::len(Xte) // 64][:64].float() / 255).repeat(1, 3, 1, 1)
    export_test_vectors(deploy, OUT + "/doodle_test.nnp", sample, tolerance=1e-4)
    with open(OUT + "/doodle_labels.json", "w") as f:
        json.dump(Yte[::len(Xte) // 64][:64].tolist(), f)
    from PIL import Image as PILImage
    big = F.interpolate((1.0 - Xte[:1].float() / 255), size=(280, 280), mode="bilinear", align_corners=False)
    arr = (big[0, 0].clamp(0, 1) * 255).round().byte().numpy()
    PILImage.fromarray(np.stack([arr] * 3, -1)).save(OUT + "/doodle_sample.png")
    export_preprocess_test(OUT + "/doodle_test_preprocess.nnp", "doodle_sample.png", torch.from_numpy(np.stack([arr] * 3, -1)), pre)
    card("doodle", title="Doodle recognition (%d classes)" % len(DOODLES), kind="image classification (small ResNet)",
         output="probabilities over: " + ", ".join(DOODLES), source="trained in this notebook on Google's Quick, Draw! dataset",
         license="Apache-2.0 (weights); training data CC BY 4.0",
         attribution="Quick, Draw! dataset by Google (https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0",
         metrics={"test_top1": round(top1, 4), "test_top3": round(top3, 4), "test_drawings": len(Yte),
                  "train_drawings": len(Ytr), "train_seconds": secs},
         use="guess what someone drew on a canvas (games, kids' apps, sketch search). Draw dark strokes on a light background; "
             "the image is shrunk to 28 x 28 with area averaging, so normal pen widths work",
         cli="neuralnet classify doodle.nnp drawing.png")


def run_one(name):
    """Child process: run one section, write its card (or error) to OUT/_part_NAME.json."""
    t0 = time.time()
    part = {"models": {}, "error": None, "device": DEVICE}
    try:
        SECTIONS[name]()
    except Exception:  # noqa: BLE001
        part["error"] = traceback.format_exc()
        traceback.print_exc()
    part["models"] = report["models"]
    part["seconds"] = round(time.time() - t0, 1)
    with open("%s/_part_%s.json" % (OUT, name), "w") as f:
        json.dump(part, f, indent=1)
    print("section %s: %.1fs %s" % (name, part["seconds"], "FAILED" if part["error"] else "ok"), flush=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        run_one(sys.argv[2])
        return
    me = os.path.abspath(__file__)
    only = [n for n in os.environ.get("NEURALNET_ZOO_ONLY", "").split(",") if n]
    for name in [n for n in SECTIONS if not only or n in only]:
        tries = [DEVICE] + (["cpu"] if DEVICE == "cuda" else [])
        for dev in tries:
            env = dict(os.environ, NEURALNET_DEVICE=dev, CUDA_LAUNCH_BLOCKING="1")
            subprocess.run([sys.executable, me, "--only", name], env=env)
            part_path = "%s/_part_%s.json" % (OUT, name)
            part = json.load(open(part_path)) if os.path.exists(part_path) else {"error": "no result (process died)", "models": {}}
            if os.path.exists(part_path):
                os.remove(part_path)
            if not part.get("error"):
                for k, v in part["models"].items():
                    v["trained_on"] = dev
                report["models"].update(part["models"])
                report["errors"].pop(name, None)
                break
            report["errors"][name] = "[%s] %s" % (dev, part["error"])
            print("SECTION FAILED on %s: %s" % (dev, name), flush=True)
        save_report()
    print(json.dumps({k: v.get("metrics") for k, v in report["models"].items()}, indent=1))
    print("errors:", list(report["errors"]))


if __name__ == "__main__":
    main()
