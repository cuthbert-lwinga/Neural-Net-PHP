<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * Images for the pure-PHP engine: decoding, model pre-processing, detection decoding and OCR decoding.
 * Same maths as src/detect.cpp and src/ocr.cpp.
 *
 * Decoding uses GD when it's installed (JPEG, PNG, GIF, WebP, BMP). Without GD, PNG still works
 * through a small built-in decoder (needs only zlib); other formats then need GD or the C++ turbo.
 */
final class Image
{
    /**
     * @param int[] $rgb R, G, B bytes per pixel, rows top to bottom
     */
    private function __construct(public int $width, public int $height, public array $rgb)
    {
    }

    /** @param string|\GdImage $image file path, encoded file bytes, or a GD image */
    public static function load(mixed $image): self
    {
        if ($image instanceof \GdImage) {
            return self::fromGd($image);
        }
        if ($image instanceof self) {
            return $image;
        }
        if (!is_string($image) || $image === '') {
            throw new NeuralNetException('image: expected a file path, image bytes or a GdImage');
        }
        $bytes = self::bytesOf($image);
        if (extension_loaded('gd')) {
            $gd = @imagecreatefromstring($bytes);
            if ($gd === false) {
                throw new NeuralNetException("image: can't read the image (unsupported or damaged file)");
            }
            return self::fromGd($gd);
        }
        if (str_starts_with($bytes, "\x89PNG\r\n\x1a\n")) {
            return self::decodePng($bytes);
        }
        throw new NeuralNetException('image: only PNG can be read without the GD extension; install php-gd or use the C++ turbo');
    }

    /**
     * Text-line boxes from a detector's probability map; same walk and maths as src/detect.cpp
     * decode_text_lines. $p is the [h, w] map, row-major.
     *
     * @param float[] $p
     * @return array<int, array{box: float[], score: float}>
     */
    public static function decodeTextLines(array $p, int $h, int $w, array $cfg, float $sx, float $sy, int $imageW, int $imageH): array
    {
        $thr = (float) ($cfg['threshold'] ?? 0.3);
        $boxThr = (float) ($cfg['box_threshold'] ?? 0.5);
        $stride = (float) ($cfg['stride'] ?? 4);
        $shrink = (float) ($cfg['shrink'] ?? 0.2);
        $minPx = (int) ($cfg['min_pixels'] ?? 3);
        $n = $h * $w;
        $on = [];
        for ($i = 0; $i < $n; $i++) {
            $on[$i] = $p[$i] > $thr;
        }
        $seen = array_fill(0, $n, false);
        $boxes = [];
        $W = (float) $imageW;
        $H = (float) $imageH;
        for ($y0 = 0; $y0 < $h; $y0++) {
            for ($x0 = 0; $x0 < $w; $x0++) {
                $i0 = $y0 * $w + $x0;
                if (!$on[$i0] || $seen[$i0]) {
                    continue;
                }
                $seen[$i0] = true;
                $stack = [$i0];
                $cnt = 0;
                $total = 0.0;
                $x1 = $x2 = $x0;
                $y1 = $y2 = $y0;
                while ($stack) {
                    $i = array_pop($stack);
                    $y = intdiv($i, $w);
                    $x = $i - $y * $w;
                    $cnt++;
                    $total += $p[$i];
                    if ($x < $x1) $x1 = $x;
                    if ($x > $x2) $x2 = $x;
                    if ($y < $y1) $y1 = $y;
                    if ($y > $y2) $y2 = $y;
                    // neighbours in the same order as C++ / Python: up, down, left, right
                    if ($y > 0 && $on[$j = $i - $w] && !$seen[$j]) { $seen[$j] = true; $stack[] = $j; }
                    if ($y < $h - 1 && $on[$j = $i + $w] && !$seen[$j]) { $seen[$j] = true; $stack[] = $j; }
                    if ($x > 0 && $on[$j = $i - 1] && !$seen[$j]) { $seen[$j] = true; $stack[] = $j; }
                    if ($x < $w - 1 && $on[$j = $i + 1] && !$seen[$j]) { $seen[$j] = true; $stack[] = $j; }
                }
                $score = $total / $cnt;
                if ($cnt < $minPx || $score < $boxThr) {
                    continue;
                }
                $bx1 = $x1 * $stride;
                $by1 = $y1 * $stride;
                $bx2 = ($x2 + 1) * $stride;
                $by2 = ($y2 + 1) * $stride;
                $grow = $shrink * ($by2 - $by1) / (1.0 - 2.0 * $shrink);
                $b = [
                    min(max(($bx1 - $grow) / $sx, 0.0), $W), min(max(($by1 - $grow) / $sy, 0.0), $H),
                    min(max(($bx2 + $grow) / $sx, 0.0), $W), min(max(($by2 + $grow) / $sy, 0.0), $H),
                ];
                if ($b[2] - $b[0] >= 1 && $b[3] - $b[1] >= 1) {
                    $boxes[] = ['box' => $b, 'score' => $score];
                }
            }
        }
        usort($boxes, static fn ($a, $b) => [$a['box'][1], $a['box'][0], $a['box'][2], $a['box'][3]]
            <=> [$b['box'][1], $b['box'][0], $b['box'][2], $b['box'][3]]);
        return $boxes;
    }

    /** The pixels inside [x1, x2) x [y1, y2), rounded outwards and clipped (at least 1x1); like C++ crop_image. */
    public static function crop(self $img, float $x1, float $y1, float $x2, float $y2): self
    {
        $a = max(0, min($img->width - 1, (int) floor($x1)));
        $b = max(0, min($img->height - 1, (int) floor($y1)));
        $c = max($a + 1, min($img->width, (int) ceil($x2)));
        $d = max($b + 1, min($img->height, (int) ceil($y2)));
        $rgb = [];
        for ($y = $b; $y < $d; $y++) {
            array_push($rgb, ...array_slice($img->rgb, ($y * $img->width + $a) * 3, ($c - $a) * 3));
        }
        return new self($c - $a, $d - $b, $rgb);
    }

    /** Encodes as an 8-bit RGB PNG (needs only zlib), e.g. to hand a crop to the C++ turbo. */
    public static function toPng(self $img): string
    {
        $raw = '';
        $row = $img->width * 3;
        for ($y = 0; $y < $img->height; $y++) {
            $raw .= "\0" . pack('C*', ...array_slice($img->rgb, $y * $row, $row));
        }
        $chunk = static fn (string $type, string $data) => pack('N', strlen($data)) . $type . $data . pack('N', crc32($type . $data));
        return "\x89PNG\r\n\x1a\n"
            . $chunk('IHDR', pack('NNCCCCC', $img->width, $img->height, 8, 2, 0, 0, 0))
            . $chunk('IDAT', (string) gzcompress($raw, 6))
            . $chunk('IEND', '');
    }

    /** File contents if $image is a path, else $image itself (already bytes). */
    public static function bytesOf(string $image): string
    {
        if (strlen($image) < 4096 && !str_contains($image, "\0") && is_file($image)) {
            $bytes = file_get_contents($image);
            if ($bytes === false) {
                throw new NeuralNetException("image: can't read $image");
            }
            return $bytes;
        }
        return $image;
    }

    private static function fromGd(\GdImage $gd): self
    {
        if (!imageistruecolor($gd)) {
            imagepalettetotruecolor($gd);
        }
        $w = imagesx($gd);
        $h = imagesy($gd);
        $rgb = [];
        for ($y = 0; $y < $h; $y++) {
            for ($x = 0; $x < $w; $x++) {
                $c = imagecolorat($gd, $x, $y);
                $rgb[] = ($c >> 16) & 0xFF;
                $rgb[] = ($c >> 8) & 0xFF;
                $rgb[] = $c & 0xFF;
            }
        }
        return new self($w, $h, $rgb);
    }

    /** Minimal PNG decoder: 8/16-bit grey, RGB, palette, grey+alpha, RGBA; non-interlaced. Alpha is dropped like stb_image. */
    private static function decodePng(string $data): self
    {
        if (!function_exists('gzuncompress')) {
            throw new NeuralNetException('image: reading PNG without GD needs the zlib extension');
        }
        $pos = 8;
        $n = strlen($data);
        $w = $h = $depth = $color = $interlace = 0;
        $idat = '';
        $palette = '';
        while ($pos + 8 <= $n) {
            $len = unpack('N', $data, $pos)[1];
            $type = substr($data, $pos + 4, 4);
            $body = substr($data, $pos + 8, $len);
            $pos += 12 + $len;
            if ($type === 'IHDR') {
                ['w' => $w, 'h' => $h, 'd' => $depth, 'c' => $color, 'i' => $interlace] = unpack('Nw/Nh/Cd/Cc/Ccm/Cf/Ci', $body);
            } elseif ($type === 'PLTE') {
                $palette = $body;
            } elseif ($type === 'IDAT') {
                $idat .= $body;
            } elseif ($type === 'IEND') {
                break;
            }
        }
        $channels = [0 => 1, 2 => 3, 3 => 1, 4 => 2, 6 => 4][$color] ?? 0;
        if ($w < 1 || $h < 1 || $channels === 0 || $interlace !== 0 || !in_array($depth, $color === 3 ? [8] : [8, 16], true)) {
            throw new NeuralNetException('image: this PNG kind needs the GD extension (interlaced, palette below 8 bits or grey below 8 bits)');
        }
        $raw = @gzuncompress($idat);
        if ($raw === false) {
            throw new NeuralNetException('image: damaged PNG data');
        }
        $bpp = $channels * ($depth / 8);
        $stride = $w * $bpp;
        if (strlen($raw) < $h * ($stride + 1)) {
            throw new NeuralNetException('image: truncated PNG data');
        }
        $prev = array_fill(0, $stride, 0);
        $rgb = [];
        for ($y = 0; $y < $h; $y++) {
            $off = $y * ($stride + 1);
            $filter = ord($raw[$off]);
            $line = array_values(unpack("C$stride", $raw, $off + 1));
            $cur = [];
            for ($i = 0; $i < $stride; $i++) {
                $a = $i >= $bpp ? $cur[$i - $bpp] : 0;
                $b = $prev[$i];
                $c = $i >= $bpp ? $prev[$i - $bpp] : 0;
                $x = $line[$i];
                switch ($filter) {
                    case 1: $x += $a; break;
                    case 2: $x += $b; break;
                    case 3: $x += ($a + $b) >> 1; break;
                    case 4:
                        $p = $a + $b - $c;
                        $pa = abs($p - $a);
                        $pb = abs($p - $b);
                        $pc = abs($p - $c);
                        $x += ($pa <= $pb && $pa <= $pc) ? $a : ($pb <= $pc ? $b : $c);
                        break;
                }
                $cur[] = $x & 0xFF;
            }
            $step = $depth / 8;
            for ($px = 0; $px < $w; $px++) {
                $base = $px * $bpp;
                $v = static fn (int $ch) => $cur[$base + $ch * $step];   // 16-bit: high byte, like stb's >> 8
                switch ($color) {
                    case 0:
                    case 4:
                        $g = $v(0);
                        array_push($rgb, $g, $g, $g);
                        break;
                    case 3:
                        $k = 3 * $cur[$base];
                        array_push($rgb, ord($palette[$k] ?? "\0"), ord($palette[$k + 1] ?? "\0"), ord($palette[$k + 2] ?? "\0"));
                        break;
                    default:
                        array_push($rgb, $v(0), $v(1), $v(2));
                }
            }
            $prev = $cur;
        }
        return new self($w, $h, $rgb);
    }

    // ------------------------------------------------------------------ pre-processing

    /**
     * Image -> [1, 3, H, W] model input, like nn::preprocess. Returns the tensor and the scale factors
     * that map model-input pixels back to the image.
     *
     * @return array{0: Tensor, 1: array{sx: float, sy: float}}
     */
    public static function preprocess(self $img, array $p): array
    {
        [$H, $W] = array_map('intval', $p['size']);
        $h = $img->height;
        $w = $img->width;
        $resize = $p['resize'] ?? 'letterbox';
        $filter = $p['filter'] ?? 'bilinear';
        $pad = (float) ($p['pad_value'] ?? 114);
        $scale = (float) ($p['scale'] ?? 1 / 255);
        $mean = array_map('floatval', $p['mean'] ?? [0, 0, 0]);
        $std = array_map('floatval', $p['std'] ?? [1, 1, 1]);
        $bgr = ($p['channels'] ?? 'rgb') === 'bgr';
        if ($resize === 'letterbox') {
            $s = min($H / $h, $W / $w);
            $nh = max(1, (int) ($h * $s));
            $nw = max(1, (int) ($w * $s));
            $sx = $sy = $s;
        } else {
            $nh = $H;
            $nw = $W;
            $sx = $W / $w;
            $sy = $H / $h;
        }
        $f32 = static fn (float $v): float => unpack('g', pack('g', $v))[1];
        $scaleF = $f32($scale);
        $out = array_fill(0, 3 * $H * $W, $pad);
        for ($c = 0; $c < 3; $c++) {
            $plane = [];
            $n = $h * $w;
            for ($i = 0; $i < $n; $i++) {
                $plane[] = (float) $img->rgb[$i * 3 + $c];
            }
            $resized = $filter === 'area' ? self::resizeArea($plane, $h, $w, $nh, $nw) : Ops::resizeBilinear($plane, $h, $w, $nh, $nw, false);
            $oc = $bgr ? 2 - $c : $c;
            $base = $oc * $H * $W;
            for ($y = 0; $y < $nh; $y++) {
                $src = $y * $nw;
                $dst = $base + $y * $W;
                for ($x = 0; $x < $nw; $x++) {
                    $out[$dst + $x] = $resized[$src + $x];
                }
            }
        }
        for ($c = 0; $c < 3; $c++) {
            $base = $c * $H * $W;
            $m = $f32($mean[$c]);
            $sd = $f32($std[$c]);
            for ($i = 0; $i < $H * $W; $i++) {
                // float maths like the C++, so padding values come out bit-identical
                $out[$base + $i] = $f32(($f32($f32($out[$base + $i]) * $scaleF) - $m) / $sd);
            }
        }
        return [new Tensor([1, 3, $H, $W], $out), ['sx' => $sx, 'sy' => $sy]];
    }

    /**
     * F.interpolate(mode="area") of one plane.
     *
     * @param float[] $src
     * @return float[]
     */
    public static function resizeArea(array $src, int $ih, int $iw, int $oh, int $ow): array
    {
        $dst = [];
        $xr = [];
        for ($x = 0; $x < $ow; $x++) {
            $xr[] = [intdiv($x * $iw, $ow), intdiv(($x + 1) * $iw + $ow - 1, $ow)];
        }
        for ($y = 0; $y < $oh; $y++) {
            $y0 = intdiv($y * $ih, $oh);
            $y1 = intdiv(($y + 1) * $ih + $oh - 1, $oh);
            foreach ($xr as [$x0, $x1]) {
                $sum = 0.0;
                for ($yy = $y0; $yy < $y1; $yy++) {
                    $row = $yy * $iw;
                    for ($xx = $x0; $xx < $x1; $xx++) {
                        $sum += $src[$row + $xx];
                    }
                }
                $dst[] = unpack('g', pack('g', $sum / (($y1 - $y0) * ($x1 - $x0))))[1];
            }
        }
        return $dst;
    }

    /** Text line -> [1, 1, height, width], like nn::ocr_preprocess. */
    public static function ocrPreprocess(self $img, array $s): Tensor
    {
        $H = (int) ($s['height'] ?? 32);
        $h = $img->height;
        $w = $img->width;
        $W = (int) round($w * $H / $h, 0, PHP_ROUND_HALF_UP);
        $W = max((int) ($s['min_width'] ?? 32), min((int) ($s['max_width'] ?? 2048), $W));
        $grey = [];
        $n = $h * $w;
        $f32 = static fn (float $v): float => unpack('g', pack('g', $v))[1];
        [$cr, $cg, $cb] = [$f32(0.299), $f32(0.587), $f32(0.114)];   // C++ float constants
        for ($i = 0; $i < $n; $i++) {
            $grey[] = $f32($f32($f32($cr * $img->rgb[$i * 3]) + $f32($cg * $img->rgb[$i * 3 + 1])) + $f32($cb * $img->rgb[$i * 3 + 2]));
        }
        $mean = (float) ($s['mean'] ?? 0.5);
        $std = (float) ($s['std'] ?? 0.5);
        $out = [];
        foreach (Ops::resizeBilinear($grey, $h, $w, $H, $W, false) as $v) {
            $out[] = ($v / 255.0 - $mean) / $std;
        }
        return new Tensor([1, 1, $H, $W], $out);
    }

    // ------------------------------------------------------------------ decoding

    /**
     * Greedy CTC decode of [steps, classes] scores: best class per step, merge repeats, drop blanks.
     *
     * @param float[] $scores
     * @param string[] $charset
     * @return array{text: string, confidence: float}
     */
    public static function ctcDecode(array $scores, int $steps, int $classes, array $charset): array
    {
        if ($classes !== count($charset) + 1) {
            throw new NeuralNetException("ocr: model has $classes classes but the charset has " . count($charset) . ' characters (+1 blank)');
        }
        $text = '';
        $logConf = 0.0;
        $prev = -1;
        for ($t = 0; $t < $steps; $t++) {
            $base = $t * $classes;
            $best = 0;
            $mx = $scores[$base];
            for ($c = 1; $c < $classes; $c++) {
                if ($scores[$base + $c] > $mx) {
                    $mx = $scores[$base + $c];
                    $best = $c;
                }
            }
            $sum = 0.0;
            for ($c = 0; $c < $classes; $c++) {
                $sum += exp($scores[$base + $c] - $mx);
            }
            $logConf -= log($sum);
            if ($best !== 0 && $best !== $prev) {
                $text .= $charset[$best - 1];
            }
            $prev = $best;
        }
        return ['text' => $text, 'confidence' => $steps > 0 ? exp($logConf / $steps) : 0.0];
    }

    /**
     * Scores, filters and NMS-es a [1, boxes, 5 + classes + 2K] output like nn::decode_detections.
     *
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, cls: int, kp: float[]}>
     */
    public static function decodeDetections(Tensor $out, float $conf, float $iou, int $maxDet, int $keypoints): array
    {
        if (count($out->shape) !== 3 || $out->shape[2] < 6 + 2 * $keypoints) {
            throw new NeuralNetException('detect: model output must be [batch, boxes, 5 + classes + 2 * keypoints]');
        }
        [, $A, $K] = $out->shape;
        $C = $K - 5 - 2 * $keypoints;
        $d = $out->data;
        $cands = [];
        for ($a = 0; $a < $A; $a++) {
            $r = $a * $K;
            $best = 0;
            for ($c = 1; $c < $C; $c++) {
                if ($d[$r + 5 + $c] > $d[$r + 5 + $best]) {
                    $best = $c;
                }
            }
            $score = $d[$r + 4] * $d[$r + 5 + $best];
            if ($score < $conf) {
                continue;
            }
            $cands[] = [
                'x1' => $d[$r] - $d[$r + 2] / 2, 'y1' => $d[$r + 1] - $d[$r + 3] / 2,
                'x2' => $d[$r] + $d[$r + 2] / 2, 'y2' => $d[$r + 1] + $d[$r + 3] / 2,
                'score' => $score, 'cls' => $best, 'kp' => array_slice($d, $r + 5 + $C, 2 * $keypoints),
            ];
        }
        // Per-class greedy NMS, highest score first (stable, like std::stable_sort).
        $order = array_keys($cands);
        usort($order, static fn ($i, $j) => [$cands[$j]['score'], $i] <=> [$cands[$i]['score'], $j]);
        $kept = [];
        $removed = [];
        foreach ($order as $pi => $i) {
            if (count($kept) >= $maxDet) {
                break;
            }
            if (isset($removed[$i])) {
                continue;
            }
            $a = $cands[$i];
            $kept[] = $a;
            for ($pj = $pi + 1, $m = count($order); $pj < $m; $pj++) {
                $j = $order[$pj];
                if (isset($removed[$j]) || $cands[$j]['cls'] !== $a['cls']) {
                    continue;
                }
                $b = $cands[$j];
                $areaA = ($a['x2'] - $a['x1']) * ($a['y2'] - $a['y1']);
                $areaB = ($b['x2'] - $b['x1']) * ($b['y2'] - $b['y1']);
                $iw = max(0.0, min($a['x2'], $b['x2']) - max($a['x1'], $b['x1']));
                $ih = max(0.0, min($a['y2'], $b['y2']) - max($a['y1'], $b['y1']));
                $inter = $iw * $ih;
                if ($inter / ($areaA + $areaB - $inter) > $iou) {
                    $removed[$j] = true;
                }
            }
        }
        return $kept;
    }
}
