"""Make the README GIFs for the PHP features from the package's real output (no faked results).

    NEURALNET_LIB=build/release/libneuralnet.so python3 tools/make_php_gifs.py [--out docs/gifs]

Renders the demo inputs (a receipt, the ICAO specimen passport "UTOPIA" with no real person on it)
into a work folder, runs tools/php_gif_data.php on them (PHP with the turbo if NEURALNET_LIB is set),
then draws: page.gif, passport.gif, blur.gif, tagger.gif, search.gif. Every box, letter, tag and score
comes from that PHP run. Needs php (gd, ffi) and Pillow (drawing only).
"""

import argparse
import json
import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
BG = (13, 17, 23)          # GitHub dark
PANEL = (22, 27, 34)
FG = (230, 237, 243)
DIM = (139, 148, 158)
ACCENT = (63, 185, 80)     # green
WARN = (248, 81, 73)       # red
GOLD = (210, 153, 34)
BLUE = (88, 166, 255)


def font(size, mono=False, bold=False):
    name = "DejaVuSans%s%s.ttf" % ("Mono" if mono else "", "-Bold" if bold else "")
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


def save_gif(frames, path, durations, colors=128):
    pal = [f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print("wrote %s (%d frames, %.0f KB)" % (path, len(frames), os.path.getsize(path) / 1024))


def caption(img, text, sub=None):
    w, h = img.size
    out = Image.new("RGB", (w, h + 40), BG)
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((14, h + 10), text, font=font(16, mono=True), fill=FG)
    if sub:
        d.text((w - 14, h + 12), sub, font=font(13, mono=True), fill=DIM, anchor="ra")
    return out


# ------------------------------------------------------------------ demo inputs


def make_inputs(work):
    mono, bold = font(19, mono=True), font(24, mono=True, bold=True)
    W, H = 380, 520
    p = Image.new("RGB", (W, H), (250, 248, 242))
    d = ImageDraw.Draw(p)
    y = 24
    d.text((W // 2, y), "CORNER CAFE", font=bold, fill=(25, 25, 25), anchor="ma"); y += 40
    d.text((W // 2, y), "12 Market Street", font=mono, fill=(60, 60, 60), anchor="ma"); y += 30
    d.text((W // 2, y), "2026-12-22 08:41", font=mono, fill=(60, 60, 60), anchor="ma"); y += 44
    for a, b in [("Oat latte", "4.50"), ("Banana bread", "3.75"), ("Egg sandwich", "6.20"), ("Orange juice", "3.90")]:
        d.text((24, y), a, font=mono, fill=(25, 25, 25)); d.text((W - 24, y), b, font=mono, fill=(25, 25, 25), anchor="ra"); y += 34
    y += 6; d.line([(24, y), (W - 24, y)], fill=(120, 120, 120), width=1); y += 16
    d.text((24, y), "TOTAL", font=bold, fill=(20, 20, 20)); d.text((W - 24, y), "18.35", font=bold, fill=(20, 20, 20), anchor="ra"); y += 46
    d.text((24, y), "VISA ****1234", font=mono, fill=(60, 60, 60)); y += 34
    d.text((W // 2, y + 10), "Thank you!", font=mono, fill=(60, 60, 60), anchor="ma")
    table = (70, 58, 48)
    bg = Image.new("RGB", (460, 600), table)
    bg.paste(p.rotate(-1.5, expand=True, resample=Image.BICUBIC, fillcolor=table), (40, 30))
    bg.filter(ImageFilter.GaussianBlur(0.4)).save(os.path.join(work, "receipt.png"))

    # ICAO 9303 specimen data (fictional state UTOPIA, specimen holder): no real person or document.
    W, H = 900, 620
    im = Image.new("RGB", (W, H), (214, 226, 236))
    d = ImageDraw.Draw(im)
    for y in range(0, H, 6):
        d.line([(0, y), (W, y + 30)], fill=(206, 219, 231))
    d.rectangle([40, 90, 270, 380], fill=(150, 160, 170))
    d.ellipse([95, 130, 215, 260], fill=(120, 110, 100))
    d.pieslice([70, 250, 240, 440], 180, 360, fill=(120, 110, 100))
    d.rectangle([40, 345, 270, 380], fill=(150, 160, 170))
    d.text((40, 30), "UTOPIA  PASSPORT / PASSEPORT   SPECIMEN", font=font(26, bold=True), fill=(30, 40, 90))
    for i, (k, v) in enumerate([("Surname", "ERIKSSON"), ("Given names", "ANNA MARIA"), ("Nationality", "UTOPIAN"),
                                ("Date of birth", "12 AUG 1974"), ("Sex", "F"), ("Date of expiry", "15 APR 2012")]):
        d.text((300, 95 + i * 45), k, font=font(13), fill=(80, 90, 110))
        d.text((300, 111 + i * 45), v, font=font(18), fill=(10, 10, 10))
    mrz = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 30)
    d.text((30, 480), "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", font=mrz, fill=(15, 15, 15))
    d.text((30, 530), "L898902C36UTO7408122F1204159ZE184226B<<<<<10", font=mrz, fill=(15, 15, 15))
    im = im.rotate(1.2, resample=Image.BILINEAR, fillcolor=(214, 226, 236)).filter(ImageFilter.GaussianBlur(0.6))
    im.save(os.path.join(work, "passport.png"))

    astronaut = os.path.join(os.environ.get("NEURALNET_MODELS") or os.path.expanduser("~/.cache/neural-net-php"), "blazeface_astronaut.png")
    Image.open(astronaut).convert("RGB").save(os.path.join(work, "astronaut.png"))


def run_php(work):
    out = subprocess.run(["php", "-d", "ffi.enable=1", "-d", "memory_limit=2G", os.path.join(HERE, "php_gif_data.php"), work],
                         capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    with open(os.path.join(work, "data.json"), "w") as f:
        json.dump(data, f, indent=1)
    return data


def rows_of(lines):
    """Same grouping as Ocr::rows(): pieces whose vertical centres are within half a line height."""
    lines = sorted(lines, key=lambda l: l["box"][1] + l["box"][3])
    rows, centre, height = [], None, 0.0
    for l in lines:
        c, h = (l["box"][1] + l["box"][3]) / 2, l["box"][3] - l["box"][1]
        if rows and abs(c - centre) <= 0.5 * min(h, height):
            rows[-1].append(l)
            continue
        rows.append([l]); centre, height = c, h
    return [sorted(r, key=lambda l: l["box"][0]) for r in rows]


# ------------------------------------------------------------------ whole-page OCR


def page_gif(work, data, out):
    r = data["receipt"]
    src = Image.open(os.path.join(work, "receipt.png")).convert("RGB")
    s = 0.8
    img = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
    rows = rows_of(r["lines"])
    texts = r["text"].split("\n")
    assert len(rows) == len(texts), (len(rows), len(texts))
    row_y = [max(l["box"][3] for l in row) * s for row in rows]
    TW = 400
    W, H = img.width + TW, img.height

    def frame(scan_y, show_rows, cursor=False):
        f = Image.new("RGB", (W, H), BG)
        f.paste(img, (0, 0))
        d = ImageDraw.Draw(f, "RGBA")
        if scan_y is not None:
            d.rectangle([0, 0, img.width, scan_y], fill=(63, 185, 80, 22))
            d.line([0, scan_y, img.width, scan_y], fill=ACCENT + (255,), width=2)
        for i in range(show_rows):
            for l in rows[i]:
                x1, y1, x2, y2 = [v * s for v in l["box"]]
                d.rectangle([x1, y1, x2, y2], outline=ACCENT, width=2)
        x0 = img.width
        d.rectangle([x0, 0, W, H], fill=PANEL)
        d.text((x0 + 18, 18), "$text = NeuralNet::ocr()", font=font(14, mono=True), fill=DIM)
        d.text((x0 + 18, 38), "    ->text('receipt.png');", font=font(14, mono=True), fill=DIM)
        y = 82
        for i in range(show_rows):
            big = texts[i].startswith(("TOTAL", "CORNER"))
            d.text((x0 + 18, y), texts[i], font=font(19 if big else 17, mono=True, bold=big), fill=FG)
            y += 32
        if cursor:
            d.rectangle([x0 + 18, y + 2, x0 + 28, y + 20], fill=ACCENT)
        return caption(f, "whole-page OCR: find the lines, read each one", "%d lines · %.0f ms (turbo)" % (len(r["lines"]), r["ms"]))

    frames, durs = [], []
    for i in range(6):
        frames.append(frame(None, 0, cursor=i % 2 == 0)); durs.append(250)
    shown, steps = 0, 26
    for k in range(steps + 1):
        y = H * k / steps
        while shown < len(rows) and row_y[shown] <= y:
            shown += 1
        frames.append(frame(y, shown)); durs.append(70)
    frames.append(frame(None, len(rows))); durs.append(3200)
    save_gif(frames, os.path.join(out, "page.gif"), durs)


# ------------------------------------------------------------------ passport MRZ


def passport_gif(work, data, out):
    p = data["passport"]
    m = p["mrz"]
    src = Image.open(os.path.join(work, "passport.png")).convert("RGB")
    s = 0.62
    img = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
    mrz_boxes = [l["box"] for l in p["lines"] if l["box"][1] > src.height * 0.7]
    PW = 330
    W, H = img.width + PW, img.height + 40
    fields = [("surname", m["surname"], None), ("given names", m["given_names"], None),
              ("document no.", m["document_number"], "document_number"), ("nationality", m["nationality"], None),
              ("born", m["birth_date"], "birth_date"), ("sex", m["sex"], None),
              ("expires", m["expiry_date"], "expiry_date"), ("personal no.", m["optional"], "personal_number")]

    def frame(scan, boxes, n_fields, final=False):
        f = Image.new("RGB", (W, H), BG)
        f.paste(img, (0, 20))
        d = ImageDraw.Draw(f, "RGBA")
        if scan is not None:
            y = 20 + scan
            d.rectangle([0, 20, img.width, y], fill=(63, 185, 80, 22))
            d.line([0, y, img.width, y], fill=ACCENT + (255,), width=2)
        if boxes:
            for x1, y1, x2, y2 in mrz_boxes:
                d.rectangle([x1 * s - 2, y1 * s + 18, x2 * s + 2, y2 * s + 22], outline=GOLD, width=2)
        x0 = img.width + 16
        d.text((x0, 16), "NeuralNet::mrz()->read('passport.png')", font=font(11, mono=True), fill=DIM)
        y = 44
        for i, (k, v, chk) in enumerate(fields[:n_fields]):
            d.text((x0, y), k, font=font(13), fill=DIM)
            d.text((x0 + 104, y - 2), str(v), font=font(16, mono=True, bold=True), fill=FG)
            if chk:
                d.text((W - 16, y - 2), "✓", font=font(16, bold=True), fill=ACCENT, anchor="ra")
            y += 30
        if final:
            ok = m["valid"]
            d.rounded_rectangle([x0, y + 8, W - 16, y + 44], radius=6, fill=ACCENT if ok else WARN)
            d.text((x0 + 12, y + 16), "valid: every check digit agrees" if ok else "check digits disagree",
                   font=font(14, bold=True), fill=BG)
            rep = (m.get("repaired") or {}).get("composite_digit")
            if rep:
                d.text((x0, y + 56), "last digit read as %s, should be %s:" % (rep["read"], rep["expected"]), font=font(12), fill=GOLD)
                d.text((x0, y + 72), "repaired (all fields checked)", font=font(12), fill=GOLD)
        return caption(f, "passports and ID cards: the <<< lines, checked", "%.0f ms (turbo) · fictional specimen" % p["ms"])

    frames, durs = [], []
    frames.append(frame(None, False, 0)); durs.append(700)
    for k in range(1, 15):
        frames.append(frame(img.height * k / 14, k >= 12, 0)); durs.append(65)
    for n in range(1, len(fields) + 1):
        frames.append(frame(None, True, n)); durs.append(260)
    frames.append(frame(None, True, len(fields), final=True)); durs.append(3800)
    save_gif(frames, os.path.join(out, "passport.gif"), durs)


# ------------------------------------------------------------------ face blur + smart crop


def blur_gif(work, data, out):
    S = 340
    orig = Image.open(os.path.join(work, "astronaut.png")).convert("RGB")
    sc = S / orig.width
    a = orig.resize((S, round(orig.height * sc)), Image.LANCZOS)
    blur = Image.open(os.path.join(work, "astronaut_blur.png")).convert("RGB").resize(a.size, Image.LANCZOS)
    pix = Image.open(os.path.join(work, "astronaut_pixelate.png")).convert("RGB").resize(a.size, Image.NEAREST)
    crop = Image.open(os.path.join(work, "astronaut_crop.png")).convert("RGB")
    box = [v * sc for v in data["faces"]["found"][0]["box"]]
    CW = 220
    W, H = S + CW, a.height

    def frame(img, label, show_box=False, crop_alpha=0.0):
        f = Image.new("RGB", (W, H), BG)
        f.paste(img, (0, 0))
        d = ImageDraw.Draw(f)
        if show_box:
            d.rectangle(box, outline=ACCENT, width=3)
        x0 = S + 30
        d.text((x0, 20), label[0], font=font(13, mono=True), fill=FG)
        d.text((x0, 40), label[1], font=font(13, mono=True), fill=DIM)
        if crop_alpha > 0:
            d.text((x0, 96), "->smartCrop(160, 160)", font=font(13, mono=True), fill=FG)
            tile = Image.blend(Image.new("RGB", crop.size, BG), crop, crop_alpha)
            f.paste(tile, (x0, 120))
            d.text((x0, 290), "framed on the face,", font=font(12), fill=DIM)
            d.text((x0, 306), "not the middle", font=font(12), fill=DIM)
        return caption(f, "faces: blur for privacy, crop around faces", "face in %.0f ms" % data["faces"]["ms"])

    frames, durs = [], []
    frames.append(frame(a, ("NeuralNet::faces()", "->detect('photo.png')"))); durs.append(800)
    frames.append(frame(a, ("NeuralNet::faces()", "->detect('photo.png')"), show_box=True)); durs.append(900)
    for t in (0.25, 0.5, 0.75, 1.0):
        frames.append(frame(Image.blend(a, blur, t), ("->blur('photo.png')", "gaussian"))); durs.append(90)
    durs[-1] = 1500
    for t in (0.33, 0.66, 1.0):
        frames.append(frame(Image.blend(blur, pix, t), ("->blur('photo.png',", "  'pixelate')"))); durs.append(90)
    durs[-1] = 1500
    for t in (0.33, 0.66, 1.0):
        frames.append(frame(Image.blend(pix, a, t), ("NeuralNet::faces()", ""), crop_alpha=t)); durs.append(110)
    durs[-1] = 3000
    save_gif(frames, os.path.join(out, "blur.gif"), durs)


# ------------------------------------------------------------------ tagger


def tagger_gif(work, data, out):
    t = data["tagger"]
    W, H = 760, 120 + 44 * len(t["messages"])
    colors = {"billing": GOLD, "bug": WARN, "feature": BLUE, "account": (163, 113, 247), "praise": ACCENT}

    def frame(n, typed=None):
        f = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(f)
        d.text((18, 14), "$tagger = NeuralNet::tagger(['billing' => 'payment, charges...', 'bug' => ...]);",
               font=font(13, mono=True), fill=DIM)
        d.text((18, 36), "$tagger->tagMany($tickets);   // no training data", font=font(13, mono=True), fill=DIM)
        y = 76
        for i, msg in enumerate(t["messages"]):
            if i > n:
                break
            text = msg if (i < n or typed is None) else msg[:typed]
            d.text((18, y), '"%s"' % text if i < n or typed is None else '"%s' % text, font=font(16), fill=FG)
            if i < n:
                tag = t["tags"][i]
                unsure = tag["unsure"]
                col = DIM if unsure else colors.get(tag["tag"], ACCENT)
                label = ("unsure: ask a human" if unsure else tag["tag"])
                x = 500
                d.rounded_rectangle([x, y - 2, x + 15 + font(14, bold=True).getlength(label), y + 22], radius=10,
                                    fill=col if not unsure else None, outline=col, width=2)
                d.text((x + 8, y + 1), label, font=font(14, bold=True), fill=BG if not unsure else DIM)
                d.text((W - 18, y + 2), "%.2f" % tag["score"], font=font(13, mono=True), fill=DIM, anchor="ra")
            y += 44
        return caption(f, "tag anything by meaning, flag what doesn't fit", "MiniLM · %.0f ms for %d texts (turbo)" % (t["ms"], len(t["messages"])))

    frames, durs = [], []
    for i, msg in enumerate(t["messages"]):
        for k in range(0, len(msg) + 1, max(3, len(msg) // 6)):
            frames.append(frame(i, k)); durs.append(45)
        frames.append(frame(i, None)); durs.append(150)
        frames.append(frame(i + 1)); durs.append(500)
    durs[-1] = 3500
    save_gif(frames, os.path.join(out, "tagger.gif"), durs, colors=64)


# ------------------------------------------------------------------ semantic search


def search_gif(work, data, out):
    s = data["search"]
    W, H = 760, 300

    def frame(q, typed, n_hits, grow=1.0):
        f = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(f)
        d.text((18, 14), "NeuralNet::embeddings()->search($query, $helpArticles, 3);", font=font(13, mono=True), fill=DIM)
        d.rounded_rectangle([18, 44, W - 18, 84], radius=8, fill=PANEL, outline=(48, 54, 61))
        d.text((32, 54), "🔎" if False else ">", font=font(18, mono=True, bold=True), fill=ACCENT)
        d.text((56, 54), q["q"][:typed], font=font(18, mono=True), fill=FG)
        if typed < len(q["q"]) or n_hits == 0:
            x = 56 + font(18, mono=True).getlength(q["q"][:typed])
            d.rectangle([x + 2, 56, x + 12, 76], fill=ACCENT)
        y = 108
        for i, (doc, score) in enumerate(list(q["hits"].items())[:n_hits]):
            d.text((24, y), "%d." % (i + 1), font=font(16, bold=True), fill=DIM)
            d.text((54, y), doc, font=font(17, bold=i == 0), fill=FG)
            bw = int(170 * max(0.0, score) * (grow if i == n_hits - 1 else 1.0))
            d.rectangle([W - 250, y + 4, W - 250 + bw, y + 18], fill=ACCENT if i == 0 else (46, 106, 60))
            d.text((W - 18, y + 1), "%.2f" % score, font=font(14, mono=True), fill=DIM, anchor="ra")
            y += 42
        d.text((24, H - 26), "no shared words needed: it matches meaning", font=font(13), fill=DIM)
        return caption(f, "semantic search over your own texts", "%.0f ms per search (turbo)" % q["ms"])

    frames, durs = [], []
    for q in s["queries"]:
        for k in range(0, len(q["q"]) + 1, 2):
            frames.append(frame(q, k, 0)); durs.append(55)
        frames.append(frame(q, len(q["q"]), 0)); durs.append(300)
        for n in (1, 2, 3):
            for g in (0.5, 1.0):
                frames.append(frame(q, len(q["q"]), n, g)); durs.append(70)
        durs[-1] = 2600
    save_gif(frames, os.path.join(out, "search.gif"), durs, colors=64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/gifs")
    ap.add_argument("--work", default=None, help="folder for the inputs and data.json (default: a temp folder)")
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="nn-gifs-")
    os.makedirs(work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    make_inputs(work)
    data = run_php(work)
    print("engine:", data["engine"], "· work folder:", work)
    for fn in (page_gif, passport_gif, blur_gif, tagger_gif, search_gif):
        fn(work, data, a.out)


if __name__ == "__main__":
    main()
