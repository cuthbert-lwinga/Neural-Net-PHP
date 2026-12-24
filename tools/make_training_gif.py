"""Make docs/training.gif, the README's top picture: three networks being trained in PHP, side by side
with their code. Every coloured pixel, curve, epoch, loss and accuracy comes from a real training run
(tools/train_gif_data.php); nothing is drawn by hand.

    python3 tools/make_training_gif.py [--data data.json] [--out docs/training.gif]

Needs php and Pillow (drawing only).
"""

import argparse
import json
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
GREEN = (63, 185, 80)
CLASS = [(88, 166, 255), (247, 120, 186), (210, 153, 34)]   # blue, pink, gold
SYNTAX = {"Network": (121, 192, 255), "Layer": (121, 192, 255), "Optimizer": (121, 192, 255)}
STR = (165, 214, 255)
NUM = (121, 192, 255)
FUNC = (210, 168, 255)
VAR = (255, 166, 87)


def font(size, mono=False, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans%s%s.ttf" % ("Mono" if mono else "", "-Bold" if bold else "")), size)


F_CODE, F_TITLE, F_SMALL, F_BIG = font(15, mono=True), font(17, bold=True), font(13), font(15, mono=True, bold=True)


def draw_code(d, x, y, lines):
    """Light PHP highlighting: strings, numbers, $vars, ->methods, class names."""
    import re
    tok = re.compile(r"('[^']*')|(\$\w+)|(->\w+|::\w+)|(\b\d+(?:\.\d+)?\b)|(\b[A-Z]\w*\b)|(\w+:)|(.)")
    cw = d.textlength("M", font=F_CODE)
    for i, line in enumerate(lines):
        cx = x
        for m in tok.finditer(line):
            s = m.group(0)
            if m.group(1):
                col = STR
            elif m.group(2):
                col = VAR
            elif m.group(3):
                col = FUNC
            elif m.group(4):
                col = NUM
            elif m.group(5):
                col = SYNTAX.get(s, FG)
            elif m.group(6):
                col = DIM
            else:
                col = FG
            d.text((cx, y + i * 22), s, font=F_CODE, fill=col)
            cx += cw * len(s)


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def field(task, frame, size):
    """The network's answer over the plane as a picture: each class tinted by how sure it is."""
    g = int(len(frame["answer"]) ** 0.5)
    img = Image.new("RGB", (g, g))
    px = img.load()
    for k, a in enumerate(frame["answer"]):
        r, c = divmod(k, g)
        if task["kind"] == "classes":
            best = max(range(len(a)), key=lambda j: a[j])
            sure = (a[best] - 1 / len(a)) / (1 - 1 / len(a))
            px[c, r] = mix(PANEL, CLASS[best], 0.15 + 0.4 * max(0.0, sure))
        else:
            best = 1 if a >= 0.5 else 0
            sure = abs(a - 0.5) * 2
            px[c, r] = mix(PANEL, CLASS[best], 0.15 + 0.4 * sure)
    return img.resize((size, size), Image.BILINEAR)


def plot(task, frame, size):
    x0, x1, y0, y1 = task["box"]
    sx = lambda v: (v - x0) / (x1 - x0) * size
    sy = lambda v: (y1 - v) / (y1 - y0) * size
    if task["kind"] == "regression":
        img = Image.new("RGB", (size, size), PANEL)
        d = ImageDraw.Draw(img)
        d.line([(0, sy(0)), (size, sy(0))], fill=LINE)
        for (x,), (y,) in zip(task["X"], task["y"]):
            d.ellipse([sx(x) - 3, sy(y) - 3, sx(x) + 3, sy(y) + 3], fill=mix(PANEL, CLASS[0], 0.75))
        pts = [(sx(x), sy(y)) for x, y in zip(task["line"], frame["answer"])]
        d.line(pts, fill=CLASS[2], width=3, joint="curve")
        return img
    img = field(task, frame, size)
    d = ImageDraw.Draw(img)
    for (x, y), c in zip(task["X"], task["y"]):
        d.ellipse([sx(x) - 3.2, sy(y) - 3.2, sx(x) + 3.2, sy(y) + 3.2], fill=CLASS[int(c)], outline=BG)
    return img


def render(task, frame, index, total):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((24, 18), "Train it in PHP", font=F_TITLE, fill=FG)
    d.text((24 + d.textlength("Train it in PHP", font=F_TITLE) + 10, 21), "· " + task["name"], font=F_SMALL, fill=DIM)
    # tabs: which of the three networks
    for i in range(total):
        d.rounded_rectangle([W - 24 - (total - i) * 22, 22, W - 24 - (total - i) * 22 + 14, 30], 3, fill=FG if i == index else LINE)
    # code
    d.rounded_rectangle([24, 52, 484, 404], 10, fill=PANEL, outline=LINE)
    draw_code(d, 42, 70, task["code"])
    acc = frame["accuracy"]
    status = "epoch %3d/%d   loss %.4f" % (frame["epoch"], task["epochs"], frame["loss"]) + ("   acc %3.0f%%" % (100 * acc) if acc is not None else "")
    d.line([(42, 338), (466, 338)], fill=LINE)
    d.text((42, 352), status, font=F_BIG, fill=GREEN)
    bar = (frame["epoch"] / task["epochs"])
    d.rounded_rectangle([42, 380, 466, 386], 3, fill=LINE)
    d.rounded_rectangle([42, 380, 42 + max(10, 424 * bar), 386], 3, fill=GREEN)
    # what the network has learned so far
    size = 352
    d.rounded_rectangle([508 - 1, 52 - 1, 508 + 428, 52 + size], 10, fill=PANEL, outline=LINE)
    p = plot(task, frame, size)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], 10, fill=255)
    img.paste(p, (546, 52), mask)
    d.text((24, 414), "same code on the pure-PHP engine or the C++ turbo · %s parameters" % format(task["parameters"], ","), font=F_SMALL, fill=DIM)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "training.gif"))
    a = ap.parse_args()
    if a.data:
        data = json.load(open(a.data))
    else:
        out = subprocess.run(["php", "-d", "memory_limit=1G", os.path.join(HERE, "train_gif_data.php")], check=True, capture_output=True, text=True).stdout
        data = json.loads(out)
    frames, durations = [], []
    tasks = data["tasks"]
    for i, t in enumerate(tasks):
        for j, f in enumerate(t["frames"]):
            frames.append(render(t, f, i, len(tasks)))
            durations.append(1600 if j == len(t["frames"]) - 1 else (450 if j == 0 else 160))
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(a.out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print("wrote %s (%d frames, %.0f KB)" % (a.out, len(frames), os.path.getsize(a.out) / 1024))


if __name__ == "__main__":
    main()
