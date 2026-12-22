"""Make the README demo GIFs from neuralnet's real output (no faked results).

    python3 tools/make_demo_gifs.py MODELS_DIR [--neuralnet build/release/neuralnet] [--out docs/gifs]

MODELS_DIR is the model zoo folder (build/zoo/zoo): it needs blazeface.nnp, ocr_line.nnp, doodle.nnp,
toxicity.nnp and the sample images the zoo notebook saves next to them. Every box, landmark, letter
and score drawn comes from running the neuralnet command-line tool. Needs Pillow (drawing only).
"""

import argparse
import json
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
BG = (13, 17, 23)          # GitHub dark
FG = (230, 237, 243)
DIM = (139, 148, 158)
ACCENT = (63, 185, 80)     # green
WARN = (248, 81, 73)       # red
GOLD = (210, 153, 34)


def font(size, mono=False, bold=False):
    name = "DejaVuSans%s%s.ttf" % ("Mono" if mono else "", "-Bold" if bold else "")
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


def run_json_lines(cmd, stdin=None):
    out = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True)
    return [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")], out.stderr


def save_gif(frames, path, ms, hold_last=1500, colors=128):
    durations = [ms] * (len(frames) - 1) + [hold_last]
    pal = [f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=False, disposal=1)
    print("wrote %s (%d frames, %.0f KB)" % (path, len(frames), os.path.getsize(path) / 1024))


def caption_bar(img, text, sub=None):
    """Add a dark caption strip under an image."""
    w, h = img.size
    out = Image.new("RGB", (w, h + 44), BG)
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((12, h + 8), text, font=font(18, bold=True), fill=FG)
    if sub:
        d.text((w - 12, h + 12), sub, font=font(14, mono=True), fill=DIM, anchor="ra")
    return out


# ------------------------------------------------------------------ faces


def face_gif(neuralnet, models, out):
    photo = os.path.join(models, "blazeface_astronaut.png")
    dets, err = run_json_lines([neuralnet, "detect", os.path.join(models, "blazeface.nnp"), photo])
    ms = err.strip().split(",")[-1].strip() if err.strip() else ""
    full = Image.open(photo).convert("RGB")
    # crop around the faces (2.6x their extent) so the landmarks are big enough to read
    xs = [v for det in dets for v in det["box"][0::2]] or [0, full.width]
    ys = [v for det in dets for v in det["box"][1::2]] or [0, full.height]
    side = min(max(max(xs) - min(xs), max(ys) - min(ys)) * 2.6, full.width, full.height)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    ox = min(max(cx - side / 2, 0), full.width - side)
    oy = min(max(cy - side / 2, 0), full.height - side)
    scale = 420 / side
    base = full.crop((round(ox), round(oy), round(ox + side), round(oy + side))).resize((420, 420), Image.LANCZOS)
    for det in dets:                                           # move coordinates into the crop
        det["box"] = [det["box"][0] - ox, det["box"][1] - oy, det["box"][2] - ox, det["box"][3] - oy]
        det["keypoints"] = {k: [x - ox, y - oy] for k, (x, y) in det.get("keypoints", {}).items()}
    W, H = base.size
    frames = []
    for i in range(0, 13):                                     # scan line sweeps down
        f = base.copy()
        d = ImageDraw.Draw(f, "RGBA")
        y = int(H * i / 12)
        d.rectangle([0, 0, W, y], fill=(63, 185, 80, 25))
        d.line([0, y, W, y], fill=ACCENT + (255,), width=2)
        frames.append(caption_bar(f, "neuralnet detect blazeface.nnp", "scanning..."))
    for step in range(1, 7):                                   # boxes grow in, landmarks pop
        f = base.copy()
        d = ImageDraw.Draw(f)
        for det in dets:
            x1, y1, x2, y2 = [v * scale for v in det["box"]]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            t = min(1.0, step / 4)
            bx1, by1 = cx + (x1 - cx) * t, cy + (y1 - cy) * t
            bx2, by2 = cx + (x2 - cx) * t, cy + (y2 - cy) * t
            d.rectangle([bx1, by1, bx2, by2], outline=ACCENT, width=3)
            if step >= 4:
                d.rectangle([x1, y1 - 22, x1 + 110, y1], fill=ACCENT)
                d.text((x1 + 5, y1 - 20), "face %.2f" % det["score"], font=font(15, bold=True), fill=BG)
            if step >= 5:
                for name, (kx, ky) in det.get("keypoints", {}).items():
                    kx, ky = kx * scale, ky * scale
                    r = 4 if step == 5 else 3
                    d.ellipse([kx - r, ky - r, kx + r, ky + r], fill=GOLD, outline=BG)
        frames.append(caption_bar(f, "%d face%s + 6 landmarks" % (len(dets), "" if len(dets) == 1 else "s"), ms))
    f = frames[-1].copy()                                      # final: landmark names
    d = ImageDraw.Draw(f)
    for det in dets:
        mid = (det["box"][0] + det["box"][2]) / 2 * scale
        for name, (kx, ky) in det.get("keypoints", {}).items():
            kx, ky = kx * scale, ky * scale
            left = kx < mid - 8 or (abs(kx - mid) <= 8 and name == "mouth")
            label = name.replace("_", " ")
            if name in ("nose", "mouth"):          # centre features: label out to the side with a leader line
                tx = det["box"][2] * scale + 10
                d.line([kx + 4, ky, tx - 2, ky], fill=GOLD, width=1)
                d.text((tx, ky - 8), label, font=font(14, bold=True), fill=GOLD, stroke_width=2, stroke_fill=BG)
            else:
                ty = ky + 6 if "ear" in name else ky - 22          # ears below the dot, eyes above
                d.text((kx - 7 if left else kx + 7, ty), label, font=font(14, bold=True), fill=GOLD,
                       anchor="ra" if left else "la", stroke_width=2, stroke_fill=BG)
    frames.append(f)
    save_gif(frames, os.path.join(out, "faces.gif"), 90, hold_last=2500)


# ------------------------------------------------------------------ OCR


def ocr_gif(neuralnet, models, out):
    files = sorted(f for f in os.listdir(models) if f.startswith("ocr_line_sample_") and f.endswith(".png"))[:4]
    paths = [os.path.join(models, f) for f in files]
    results, _ = run_json_lines([neuralnet, "ocr", os.path.join(models, "ocr_line.nnp")] + paths)
    W = 560
    rows = []
    for p, r in zip(paths, results):
        im = Image.open(p).convert("RGB")
        im = im.resize((min(W - 40, round(im.width * 44 / im.height)), 44), Image.LANCZOS)
        rows.append((im, r["text"], r["confidence"]))
    row_h = 110
    H = 40 + row_h * len(rows)
    frames = []

    def frame(upto_row, upto_char, sweep=None):
        f = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(f, "RGBA")
        d.text((16, 10), "$ neuralnet ocr ocr_line.nnp *.png", font=font(15, mono=True), fill=DIM)
        for i, (im, text, conf) in enumerate(rows):
            y = 40 + i * row_h
            if i > upto_row:
                break
            f.paste(im, (20, y))
            if i == upto_row and sweep is not None:
                x = 20 + int(im.width * sweep)
                d.rectangle([20, y, x, y + im.height], fill=(63, 185, 80, 40))
                d.line([x, y - 3, x, y + im.height + 3], fill=ACCENT + (255,), width=2)
            shown = text if i < upto_row else text[:upto_char]
            d.text((20, y + 54), "→ " + shown + ("▌" if i == upto_row and upto_char < len(text) else ""),
                   font=font(22, mono=True, bold=True), fill=FG)
            if i < upto_row or upto_char >= len(text):
                d.text((W - 16, y + 60), "%.0f%%" % (conf * 100), font=font(14, mono=True), fill=ACCENT, anchor="ra")
        return f

    for i, (im, text, _) in enumerate(rows):
        for s in range(0, 6):
            frames.append(frame(i, 0, sweep=s / 5))
        for c in range(1, len(text) + 1, 2):
            frames.append(frame(i, c))
        frames.append(frame(i, len(text)))
    save_gif(frames, os.path.join(out, "ocr.gif"), 70, hold_last=2500)


# ------------------------------------------------------------------ doodle


def doodle_gif(neuralnet, models, out):
    sample = os.path.join(models, "doodle_sample.png")
    res, _ = run_json_lines([neuralnet, "classify", os.path.join(models, "doodle.nnp"), sample, "--top", "3"])
    top = res[0]["top"]
    img = Image.open(sample).convert("RGB").resize((240, 240), Image.LANCZOS)
    W, H = 560, 280
    frames = []
    for s in range(1, 13):                                     # "drawing" it: reveal left to right
        f = Image.new("RGB", (W, H), BG)
        part = img.crop((0, 0, int(240 * s / 12), 240))
        canvas = Image.new("RGB", (240, 240), (255, 255, 255))
        canvas.paste(part, (0, 0))
        f.paste(canvas, (20, 20))
        ImageDraw.Draw(f).text((290, 30), "drawing...", font=font(18), fill=DIM)
        frames.append(f)
    for g in range(1, 9):                                      # bars grow
        f = Image.new("RGB", (W, H), BG)
        f.paste(img, (20, 20))
        d = ImageDraw.Draw(f)
        d.text((290, 24), "neuralnet classify doodle.nnp", font=font(13, mono=True), fill=DIM)
        for i, e in enumerate(top):
            y = 62 + i * 64
            d.text((290, y), e["label"], font=font(20, bold=i == 0), fill=FG if i == 0 else DIM)
            bw = int(240 * e["score"] * min(1, g / 6))
            d.rectangle([290, y + 30, 290 + 240, y + 44], fill=(33, 38, 45))
            d.rectangle([290, y + 30, 290 + bw, y + 44], fill=ACCENT if i == 0 else (56, 139, 253))
            if g >= 6:
                d.text((530, y + 2), "%.0f%%" % (e["score"] * 100), font=font(15, mono=True), fill=FG, anchor="ra")
        frames.append(f)
    save_gif(frames, os.path.join(out, "doodle.gif"), 80, hold_last=2500)


# ------------------------------------------------------------------ toxicity


def toxicity_gif(neuralnet, models, out):
    texts = ["have a lovely day", "this burger is killer", "you are a complete idiot", "I will hurt you"]
    names = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack"]
    proc = subprocess.run([neuralnet, "text", os.path.join(models, "toxicity.nnp")], input="\n".join(texts) + "\n",
                          capture_output=True, text=True, check=True)
    scores = [[float(v) for v in line.split(",")] for line in proc.stdout.strip().splitlines()]
    W, H = 600, 70 + 62 * len(texts)
    frames = []

    def frame(upto, chars, show_tag):
        f = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(f)
        d.text((16, 14), "$ neuralnet text toxicity.nnp", font=font(15, mono=True), fill=DIM)
        for i, (t, s) in enumerate(zip(texts, scores)):
            if i > upto:
                break
            y = 52 + i * 62
            shown = t if i < upto else t[:chars]
            d.text((16, y), "“%s”" % shown, font=font(20), fill=FG)
            if i < upto or show_tag:
                k = max(range(len(names)), key=lambda j: s[j] if j > 0 else -1)   # strongest specific label
                bad = s[0] > 0.5
                tag = ("⚠ %s %.2f" % (names[k], s[k])) if bad else ("✓ fine  %.2f" % s[0])
                d.text((16, y + 28), tag, font=font(16, mono=True, bold=True), fill=WARN if bad else ACCENT)
        return f

    for i, t in enumerate(texts):
        for c in range(0, len(t) + 1, 2):
            frames.append(frame(i, c, False))
        frames += [frame(i, len(t), True)] * 6
    save_gif(frames, os.path.join(out, "toxicity.gif"), 60, hold_last=2500)


# ------------------------------------------------------------------ YOLO-style detector on "video"


def yolo_gif(neuralnet, model, out, frames_n=40, W=384, H=256, seed=11):
    """Shapes bounce around like a video; neuralnet's YOLOX-style detector (kaggle/parity_check.py) runs on every frame.
    Scenes follow the detector's training recipe: flat colour + soft per-pixel noise, solid shapes."""
    import random
    import tempfile
    from PIL import ImageChops
    rng = random.Random(seed)
    bg = tuple(rng.randint(70, 170) for _ in range(3))
    noise = Image.merge("RGB", [Image.effect_noise((W, H), 18).convert("L") for _ in range(3)])
    base = ImageChops.add(Image.new("RGB", (W, H), bg), noise, scale=1.0, offset=-128)
    shapes = []
    for k, kind in enumerate(("circle", "square", "triangle", "triangle")):
        r = rng.uniform(22, 40)
        while True:      # colours that stand out from the background
            col = tuple(rng.randint(0, 255) for _ in range(3))
            if sum(abs(a - b) for a, b in zip(col, bg)) > 220:
                break
        shapes.append({"kind": kind, "r": r, "x": (k + 0.5) * W / 4, "y": rng.uniform(r, H - r),
                       "vx": rng.choice([-1, 1]) * rng.uniform(2, 4), "vy": rng.choice([-1, 1]) * rng.uniform(2, 4), "col": col})

    def step():
        for sh in shapes:
            sh["x"] += sh["vx"]
            sh["y"] += sh["vy"]
            if not sh["r"] <= sh["x"] <= W - sh["r"]:
                sh["vx"] = -sh["vx"]
            if not sh["r"] <= sh["y"] <= H - sh["r"]:
                sh["vy"] = -sh["vy"]
        for i in range(len(shapes)):          # bounce off each other (equal masses: swap velocities)
            for j in range(i + 1, len(shapes)):
                a, b = shapes[i], shapes[j]
                if abs(a["x"] - b["x"]) < a["r"] + b["r"] + 4 and abs(a["y"] - b["y"]) < a["r"] + b["r"] + 4:
                    a["vx"], b["vx"], a["vy"], b["vy"] = b["vx"], a["vx"], b["vy"], a["vy"]
                    a["x"] += a["vx"]; a["y"] += a["vy"]; b["x"] += b["vx"]; b["y"] += b["vy"]

    tmp = tempfile.mkdtemp()
    scenes, paths = [], []
    for i in range(frames_n):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for sh in shapes:
            x, y, r = sh["x"], sh["y"], sh["r"]
            if sh["kind"] == "circle":
                d.ellipse([x - r, y - r, x + r, y + r], fill=sh["col"])
            elif sh["kind"] == "square":
                d.rectangle([x - r, y - r, x + r, y + r], fill=sh["col"])
            else:
                d.polygon([(x, y - r), (x + r, y + r), (x - r, y + r)], fill=sh["col"])
        step()
        path = os.path.join(tmp, "f%03d.png" % i)
        im.save(path)
        scenes.append(im)
        paths.append(path)
    dets, err = run_json_lines([neuralnet, "detect", model, "--conf", "0.5"] + paths)
    times = [float(line.rsplit(",", 1)[1].split()[0]) for line in err.strip().splitlines() if "boxes," in line]
    ms = sum(times) / max(len(times), 1)
    colours = {"circle": (56, 139, 253), "square": ACCENT, "triangle": GOLD}
    frames = []
    for i, (im, path) in enumerate(zip(scenes, paths)):
        f = im.copy()
        d = ImageDraw.Draw(f)
        found = [det for det in dets if det["image"] == path]
        for det in found:
            x1, y1, x2, y2 = det["box"]
            c = colours.get(det["label"], FG)
            d.rectangle([x1, y1, x2, y2], outline=c, width=3)
            tag = "%s %.2f" % (det["label"], det["score"])
            tw = d.textlength(tag, font=font(13, bold=True))
            ty = y1 - 18 if y1 >= 18 else y2
            lx = min(x1, W - tw - 8)
            d.rectangle([lx, ty, lx + tw + 8, ty + 18], fill=c)
            d.text((lx + 4, ty + 1), tag, font=font(13, bold=True), fill=BG)
        frames.append(caption_bar(f, "neuralnet detect · %d found" % len(found), "%.0f ms/frame · CPU" % ms))
        os.remove(path)
    os.rmdir(tmp)
    save_gif(frames, os.path.join(out, "yolo.gif"), 70, hold_last=70, colors=32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("--neuralnet", default="build/release/neuralnet")
    ap.add_argument("--out", default="docs/gifs")
    ap.add_argument("--shapes", default="build/kaggle/shapes_det.nnp", help="YOLOX-style shapes detector from the parity check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(a.shapes):
        yolo_gif(a.neuralnet, a.shapes, a.out)
    for fn, need in ((face_gif, "blazeface.nnp"), (ocr_gif, "ocr_line.nnp"), (doodle_gif, "doodle.nnp"), (toxicity_gif, "toxicity.nnp")):
        if os.path.exists(os.path.join(a.models, need)):
            fn(a.neuralnet, a.models, a.out)
        else:
            print("skip %s (no %s yet)" % (fn.__name__, need))


if __name__ == "__main__":
    main()
