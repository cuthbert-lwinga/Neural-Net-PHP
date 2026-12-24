"""Make docs/networks.gif: the kinds of network you can train in PHP today, one card each, drawn like
the classic neural-network zoo chart (yellow inputs, green hidden, orange outputs), with the code that
builds it and the numbers from actually training it (tools/networks_gif_data.php).

    python3 tools/make_networks_gif.py [--data networks.json] [--out docs/networks.gif]

Needs php and Pillow (drawing only).
"""

import argparse
import json
import math
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
W, H = 960, 440
BG = (13, 17, 23)
PANEL = (22, 27, 34)
LINE = (48, 54, 61)
FG = (230, 237, 243)
DIM = (139, 148, 158)
GREEN_T = (63, 185, 80)
NODE = {"in": (242, 204, 96), "hidden": (110, 200, 120), "out": (240, 140, 80), "drop": (110, 200, 120), "code": (190, 120, 230),
        "frozen": (88, 166, 255)}


def font(size, mono=False, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans%s%s.ttf" % ("Mono" if mono else "", "-Bold" if bold else "")), size)


F_CODE, F_TITLE, F_SUB, F_SMALL, F_STAT = font(14, mono=True), font(20, bold=True), font(14), font(12), font(15, mono=True, bold=True)


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# each card: layers = [(nodes drawn, kind, label)], the code, and how to describe the trained result
def cards(d):
    def acc(k):
        r = d[k]
        return "loss %.3f -> %.3f   accuracy %.0f%%" % (r["loss_before"], r["loss_after"], 100 * r["acc_after"])

    def mse(k):
        r = d[k]
        return "error %.4f -> %.4f" % (r["loss_before"], r["loss_after"])

    t = d["transfer"]
    return [
        dict(title="Perceptron", sub="one neuron draws a straight yes/no line",
             layers=[(2, "in", "2"), (1, "out", "1")],
             code=["Network::sequential([", "    Layer::dense(1, 'sigmoid'),", "]);", "->compile('binary_crossentropy')"],
             stat=acc("perceptron"), n=d["perceptron"]),
        dict(title="Deep feed-forward", sub="stacked layers learn curved boundaries",
             layers=[(2, "in", "2"), (6, "hidden", "64"), (6, "hidden", "64"), (3, "out", "3")],
             code=["Network::sequential([", "    Layer::dense(64, 'relu'),", "    Layer::dense(64, 'relu'),", "    Layer::dense(3, 'softmax'),",
                   "]);", "->compile('categorical_crossentropy')"],
             stat=acc("deep"), n=d["deep"]),
        dict(title="Regularised (dropout + L2)", sub="random neurons switched off while training, so it can't memorise",
             layers=[(2, "in", "2"), (6, "drop", "64"), (6, "drop", "64"), (3, "out", "3")],
             code=["Network::sequential([", "    Layer::dense(64, 'relu', l2: 1e-4),", "    Layer::dropout(0.1),",
                   "    Layer::dense(64, 'relu', l2: 1e-4),", "    Layer::dropout(0.1),", "    Layer::dense(3, 'softmax'),", "]);",
                   "->compile(..., Optimizer::adamw(0.01))"],
             stat=acc("dropout"), n=d["dropout"]),
        dict(title="Regression", sub="predicts a number instead of a class",
             layers=[(1, "in", "1"), (5, "hidden", "32"), (5, "hidden", "32"), (1, "out", "1")],
             code=["Network::sequential([", "    Layer::dense(32, 'tanh'),", "    Layer::dense(32, 'tanh'),", "    Layer::dense(1),", "]);",
                   "->compile('mse')"],
             stat=mse("regression"), n=d["regression"]),
        dict(title="Autoencoder", sub="squeezes 8 numbers into 2 and rebuilds them (target = input)",
             layers=[(8, "in", "8"), (5, "hidden", "16"), (2, "code", "2"), (5, "hidden", "16"), (8, "out", "8")],
             code=["Network::sequential([", "    Layer::dense(16, 'tanh'),", "    Layer::dense(2),          // the code",
                   "    Layer::dense(16, 'tanh'),", "    Layer::dense(8),", "]);", "->compile('mse');", "->train($X, $X)"],
             stat=mse("autoencoder"), n=d["autoencoder"]),
        dict(title="Transfer learning", sub="a pretrained text model + a small head you train",
             layers=[(1, "in", "text"), (7, "frozen", "384"), (6, "hidden", "64"), (3, "out", "3")],
             code=["TextClassifier::train(", "    $texts,   // 15 examples", "    $labels,  // billing, bug, praise", ");",
                   "->label('why did you take", "         my money twice?')", "// 'billing'"],
             stat="%d examples   unseen texts right: %d/%d" % (t["examples"], t["unseen_right"], t["unseen"]), n=t),
    ]


def positions(layers, box):
    x0, y0, x1, y1 = box
    n = len(layers)
    out = []
    for i, (count, _, _) in enumerate(layers):
        x = x0 + (x1 - x0) * (i / (n - 1) if n > 1 else 0.5)
        gap = min(34, (y1 - y0) / max(count, 1))
        top = (y0 + y1) / 2 - gap * (count - 1) / 2
        out.append([(x, top + j * gap) for j in range(count)])
    return out


def draw_net(d, card, phase, box):
    layers = card["layers"]
    pos = positions(layers, box)
    n = len(layers)
    wave = phase * (n + 0.6) - 0.3            # the signal's position, in layers
    # edges
    for i in range(n - 1):
        lit = max(0.0, 1 - abs(wave - (i + 0.5)) * 1.6)
        for a in pos[i]:
            for b in pos[i + 1]:
                d.line([a, b], fill=mix(LINE, (200, 210, 220), 0.55 * lit), width=1)
    # nodes
    for i, (count, kind, label) in enumerate(layers):
        lit = max(0.0, 1 - abs(wave - i) * 1.4)
        for j, (x, y) in enumerate(pos[i]):
            r = 11 if kind != "in" or count > 1 else 13
            col = NODE[kind]
            if kind == "drop" and (j * 7 + int(phase * 12) * 3) % 5 == 0:     # switched off this step
                d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=2, fill=PANEL)
                continue
            d.ellipse([x - r, y - r, x + r, y + r], fill=mix(mix(PANEL, col, 0.8), (255, 255, 255), 0.35 * lit), outline=col, width=2)
            if kind == "frozen":
                d.line([x - 4, y, x + 4, y], fill=PANEL, width=2)
        w = d.textlength(label, font=F_SMALL)
        d.text((pos[i][0][0] - w / 2, box[3] + 12), label, font=F_SMALL, fill=DIM)
    if any(k == "frozen" for _, k, _ in layers):
        i = [k for _, k, _ in layers].index("frozen")
        x = pos[i][0][0]
        w = d.textlength("pretrained, left as is", font=F_SMALL)
        d.text((x - w / 2, box[1] - 22), "pretrained, left as is", font=F_SMALL, fill=NODE["frozen"])


def render(card, index, total, phase, show_stat):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((24, 16), card["title"], font=F_TITLE, fill=FG)
    d.text((24, 44), card["sub"], font=F_SUB, fill=DIM)
    for i in range(total):
        d.rounded_rectangle([W - 24 - (total - i) * 20, 24, W - 24 - (total - i) * 20 + 12, 32], 3, fill=FG if i == index else LINE)
    d.rounded_rectangle([24, 76, 520, 384], 10, fill=PANEL, outline=LINE)
    draw_net(d, card, phase, (70, 116, 474, 336))
    d.rounded_rectangle([540, 76, 936, 384], 10, fill=PANEL, outline=LINE)
    for i, line in enumerate(card["code"]):
        d.text((558, 94 + i * 21), line, font=F_CODE, fill=DIM if line.lstrip().startswith("//") else FG)
    d.line([(558, 322), (918, 322)], fill=LINE)
    if show_stat:
        d.text((558, 334), "trained in PHP:", font=F_SMALL, fill=DIM)
        d.text((558, 352), card["stat"], font=F_STAT, fill=GREEN_T)
    else:
        d.text((558, 334), "training...", font=F_SMALL, fill=DIM)
    d.text((24, 400), "%s parameters · all of these train in plain PHP or on the C++ turbo · next: CNN, LSTM, GRU"
           % format(card["n"]["parameters"], ","), font=F_SMALL, fill=DIM)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "networks.gif"))
    a = ap.parse_args()
    if a.data:
        data = json.load(open(a.data))
    else:
        data = json.loads(subprocess.run(["php", "-d", "memory_limit=1G", os.path.join(HERE, "networks_gif_data.php")],
                                         check=True, capture_output=True, text=True).stdout)
    cs = cards(data)
    frames, durations = [], []
    steps = 14
    for i, c in enumerate(cs):
        for s in range(steps):
            frames.append(render(c, i, len(cs), s / (steps - 1), s >= steps // 2))
            durations.append(1500 if s == steps - 1 else 110)
    pal = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(a.out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print("wrote %s (%d frames, %.0f KB)" % (a.out, len(frames), os.path.getsize(a.out) / 1024))


if __name__ == "__main__":
    main()
