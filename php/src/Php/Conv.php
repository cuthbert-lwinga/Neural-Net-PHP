<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * Convolution and pooling for the pure-PHP engine (C++: src/conv.cpp). 1-D inputs [N, C, L] run as
 * 2-D with height 1. The inner loops walk one output row at a time, which is the fastest shape for PHP.
 */
final class Conv
{
    /**
     * Window settings from a layer's JSON: kernel_size, stride, padding, dilation as numbers or lists.
     *
     * @return array{kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dh: int, dw: int}
     */
    public static function window(array $e, int $dims, bool $strideDefaultsToKernel): array
    {
        $w = ['kh' => 1, 'kw' => 1, 'sh' => 1, 'sw' => 1, 'ph' => 0, 'pw' => 0, 'dh' => 1, 'dw' => 1];
        $read = static function (string $key, string $h, string $wk) use ($e, $dims, &$w): void {
            if (!array_key_exists($key, $e)) {
                return;
            }
            $v = $e[$key];
            if (!is_array($v)) {
                $w[$wk] = (int) $v;
                if ($dims === 2) {
                    $w[$h] = (int) $v;
                }
            } elseif ($dims === 1) {
                $w[$wk] = (int) $v[0];
            } else {
                $w[$h] = (int) $v[0];
                $w[$wk] = (int) $v[1];
            }
        };
        $read('kernel_size', 'kh', 'kw');
        if ($strideDefaultsToKernel) {
            $w['sh'] = $w['kh'];
            $w['sw'] = $w['kw'];
        }
        $read('stride', 'sh', 'sw');
        $read('padding', 'ph', 'pw');
        $read('dilation', 'dh', 'dw');
        return $w;
    }

    public static function windowOut(int $in, int $k, int $s, int $p, int $d, bool $ceilMode, string $who): int
    {
        $span = $d * ($k - 1) + 1;
        $room = $in + 2 * $p - $span;
        if ($room < 0) {
            throw new NeuralNetException("$who: input size $in is smaller than the window ($span with padding $p)");
        }
        $out = ($ceilMode ? intdiv($room + $s - 1, $s) : intdiv($room, $s)) + 1;
        if ($ceilMode && ($out - 1) * $s >= $in + $p) {
            $out--;
        }
        return $out;
    }

    /** @return array{0: int, 1: int, 2: int, 3: int} N, C, H, W */
    private static function geometry(Tensor $x, int $dims, string $who): array
    {
        if (count($x->shape) !== $dims + 2) {
            throw new NeuralNetException("$who: expects a " . ($dims + 2) . '-D input, got [' . implode(', ', $x->shape) . ']');
        }
        return $dims === 2 ? $x->shape : [$x->shape[0], $x->shape[1], 1, $x->shape[2]];
    }

    /**
     * @param array $L prepared layer: dims, w (flat [out, in/groups, kh, kw]), b, cin, cout, groups, win
     */
    public static function conv(Tensor $x, array $L): Tensor
    {
        $dims = $L['dims'];
        [$N, $C, $H, $W] = self::geometry($x, $dims, 'conv' . $dims . 'd');
        if ($C !== $L['cin']) {
            throw new NeuralNetException("conv{$dims}d: expects {$L['cin']} channels, got $C");
        }
        ['kh' => $kh, 'kw' => $kw, 'sh' => $sh, 'sw' => $sw, 'ph' => $ph, 'pw' => $pw, 'dh' => $dh, 'dw' => $dw] = $L['win'];
        $OW = self::windowOut($W, $kw, $sw, $pw, $dw, false, 'conv');
        $OH = $dims === 2 ? self::windowOut($H, $kh, $sh, $ph, $dh, false, 'conv') : 1;
        $Cout = $L['cout'];
        $groups = $L['groups'];
        $CinG = intdiv($C, $groups);
        $CoutG = intdiv($Cout, $groups);
        $wt = $L['w'];
        $bias = $L['b'];
        $xd = $x->data;
        $HW = $H * $W;
        $P = $OH * $OW;

        // Valid output-column range per kernel column (the rest reads padding).
        $cols = [];
        for ($kj = 0; $kj < $kw; $kj++) {
            $shift = $kj * $dw - $pw;
            $lo = $shift >= 0 ? 0 : intdiv(-$shift + $sw - 1, $sw);
            $hi = intdiv($W - 1 - $shift, $sw);
            if ($W - 1 - $shift < 0) {
                $hi = -1;
            }
            $cols[$kj] = [$lo, min($OW - 1, $hi), $shift];
        }
        // Fast paths (same maths, fewer passes over the output plane, which is what costs in PHP):
        // 1x1 stride-1 convs sum 4 input channels per pass; 3-wide stride-1 rows sum their 3 taps per pass.
        $pointwise = $kh === 1 && $kw === 1 && $sh === 1 && $sw === 1 && $ph === 0 && $pw === 0 && $dims === 2 || ($dims === 1 && $kw === 1 && $sw === 1 && $pw === 0);
        $row3 = !$pointwise && $kw === 3 && $sw === 1;
        if ($row3) {
            $loA = max($cols[0][0], $cols[1][0], $cols[2][0]);
            $hiA = min($cols[0][1], $cols[1][1], $cols[2][1]);
            $row3 = $loA <= $hiA;
        }
        $out = [];
        for ($n = 0; $n < $N; $n++) {
            for ($oc = 0; $oc < $Cout; $oc++) {
                $g = intdiv($oc, $CoutG);
                $plane = array_fill(0, $P, $bias[$oc]);
                if ($pointwise) {
                    $xb = ($n * $C + $g * $CinG) * $HW;
                    $wb = $oc * $CinG;
                    $icg = 0;
                    for (; $icg + 3 < $CinG; $icg += 4) {
                        $w0 = $wt[$wb + $icg];
                        $w1 = $wt[$wb + $icg + 1];
                        $w2 = $wt[$wb + $icg + 2];
                        $w3 = $wt[$wb + $icg + 3];
                        $b0 = $xb + $icg * $HW;
                        $b1 = $b0 + $HW;
                        $b2 = $b1 + $HW;
                        $b3 = $b2 + $HW;
                        for ($i = 0; $i < $P; $i++) {
                            $plane[$i] += $w0 * $xd[$b0 + $i] + $w1 * $xd[$b1 + $i] + $w2 * $xd[$b2 + $i] + $w3 * $xd[$b3 + $i];
                        }
                    }
                    for (; $icg < $CinG; $icg++) {
                        $w0 = $wt[$wb + $icg];
                        $b0 = $xb + $icg * $HW;
                        for ($i = 0; $i < $P; $i++) {
                            $plane[$i] += $w0 * $xd[$b0 + $i];
                        }
                    }
                    foreach ($plane as $v) {
                        $out[] = $v;
                    }
                    continue;
                }
                if ($row3) {
                    [$lo0, $hi0, $sh0] = $cols[0];
                    [$lo1, $hi1, $sh1] = $cols[1];
                    [$lo2, $hi2, $sh2] = $cols[2];
                    for ($icg = 0; $icg < $CinG; $icg++) {
                        $xbase = ($n * $C + $g * $CinG + $icg) * $HW;
                        $wbase = ($oc * $CinG + $icg) * $kh * 3;
                        for ($ki = 0; $ki < $kh; $ki++) {
                            $w0 = $wt[$wbase + $ki * 3];
                            $w1 = $wt[$wbase + $ki * 3 + 1];
                            $w2 = $wt[$wbase + $ki * 3 + 2];
                            for ($oh = 0; $oh < $OH; $oh++) {
                                $ih = $oh * $sh - $ph + $ki * $dh;
                                if ($ih < 0 || $ih >= $H) {
                                    continue;
                                }
                                $d0 = $oh * $OW;
                                $r = $xbase + $ih * $W - $d0;
                                $e0 = $r + $sh0;
                                $e1 = $r + $sh1;
                                $e2 = $r + $sh2;
                                $end = $d0 + $hiA;
                                for ($i = $d0 + $loA; $i <= $end; $i++) {
                                    $plane[$i] += $w0 * $xd[$i + $e0] + $w1 * $xd[$i + $e1] + $w2 * $xd[$i + $e2];
                                }
                                // the few edge columns where only some taps are inside the image
                                for ($i = $d0 + $lo0, $j = $d0 + $loA; $i < $j; $i++) {
                                    $plane[$i] += $w0 * $xd[$i + $e0];
                                }
                                for ($i = $d0 + $lo1, $j = $d0 + $loA; $i < $j; $i++) {
                                    $plane[$i] += $w1 * $xd[$i + $e1];
                                }
                                for ($i = $d0 + $lo2, $j = $d0 + $loA; $i < $j; $i++) {
                                    $plane[$i] += $w2 * $xd[$i + $e2];
                                }
                                for ($i = $end + 1, $j = $d0 + $hi0; $i <= $j; $i++) {
                                    $plane[$i] += $w0 * $xd[$i + $e0];
                                }
                                for ($i = $end + 1, $j = $d0 + $hi1; $i <= $j; $i++) {
                                    $plane[$i] += $w1 * $xd[$i + $e1];
                                }
                                for ($i = $end + 1, $j = $d0 + $hi2; $i <= $j; $i++) {
                                    $plane[$i] += $w2 * $xd[$i + $e2];
                                }
                            }
                        }
                    }
                    foreach ($plane as $v) {
                        $out[] = $v;
                    }
                    continue;
                }
                for ($icg = 0; $icg < $CinG; $icg++) {
                    $xbase = ($n * $C + $g * $CinG + $icg) * $HW;
                    $wbase = ($oc * $CinG + $icg) * $kh * $kw;
                    for ($ki = 0; $ki < $kh; $ki++) {
                        for ($kj = 0; $kj < $kw; $kj++) {
                            $wv = $wt[$wbase + $ki * $kw + $kj];
                            if ($wv == 0.0) {
                                continue;
                            }
                            [$lo, $hi, $shift] = $cols[$kj];
                            if ($lo > $hi) {
                                continue;
                            }
                            for ($oh = 0; $oh < $OH; $oh++) {
                                $ih = $oh * $sh - $ph + $ki * $dh;
                                if ($ih < 0 || $ih >= $H) {
                                    continue;
                                }
                                $d0 = $oh * $OW;
                                $s0 = $xbase + $ih * $W + $shift;
                                if ($sw === 1) {
                                    $delta = $s0 - $d0;
                                    $end = $d0 + $hi;
                                    for ($i = $d0 + $lo; $i <= $end; $i++) {
                                        $plane[$i] += $wv * $xd[$i + $delta];
                                    }
                                } else {
                                    for ($ow = $lo; $ow <= $hi; $ow++) {
                                        $plane[$d0 + $ow] += $wv * $xd[$s0 + $ow * $sw];
                                    }
                                }
                            }
                        }
                    }
                }
                foreach ($plane as $v) {
                    $out[] = $v;
                }
            }
        }
        return new Tensor($dims === 2 ? [$N, $Cout, $OH, $OW] : [$N, $Cout, $OW], $out);
    }

    /** max_pool / avg_pool with PyTorch's ceil_mode and divisor rules. */
    public static function pool(Tensor $x, array $L): Tensor
    {
        $dims = $L['dims'];
        [$N, $C, $H, $W] = self::geometry($x, $dims, $L['type']);
        ['kh' => $kh, 'kw' => $kw, 'sh' => $sh, 'sw' => $sw, 'ph' => $ph, 'pw' => $pw, 'dh' => $dh, 'dw' => $dw] = $L['win'];
        $ceil = $L['ceil_mode'];
        $OW = self::windowOut($W, $kw, $sw, $pw, $dw, $ceil, $L['type']);
        $OH = $dims === 2 ? self::windowOut($H, $kh, $sh, $ph, $dh, $ceil, $L['type']) : 1;
        $isMax = $L['max'];
        $includePad = $L['count_include_pad'];
        $xd = $x->data;
        $out = [];
        $planes = $N * $C;
        for ($p = 0; $p < $planes; $p++) {
            $base = $p * $H * $W;
            for ($oh = 0; $oh < $OH; $oh++) {
                for ($ow = 0; $ow < $OW; $ow++) {
                    if ($isMax) {
                        $m = -INF;
                        for ($ki = 0; $ki < $kh; $ki++) {
                            $ih = $oh * $sh - $ph + $ki * $dh;
                            if ($ih < 0 || $ih >= $H) {
                                continue;
                            }
                            for ($kj = 0; $kj < $kw; $kj++) {
                                $iw = $ow * $sw - $pw + $kj * $dw;
                                if ($iw < 0 || $iw >= $W) {
                                    continue;
                                }
                                $v = $xd[$base + $ih * $W + $iw];
                                if ($v > $m || is_nan($v)) {
                                    $m = $v;
                                }
                            }
                        }
                        $out[] = $m;
                    } else {
                        $h0 = $oh * $sh - $ph;
                        $w0 = $ow * $sw - $pw;
                        $h1 = min($h0 + $kh, $H + $ph);
                        $w1 = min($w0 + $kw, $W + $pw);
                        $padded = ($h1 - $h0) * ($w1 - $w0);
                        $h0 = max($h0, 0);
                        $w0 = max($w0, 0);
                        $h1 = min($h1, $H);
                        $w1 = min($w1, $W);
                        $s = 0.0;
                        for ($ih = $h0; $ih < $h1; $ih++) {
                            for ($iw = $w0; $iw < $w1; $iw++) {
                                $s += $xd[$base + $ih * $W + $iw];
                            }
                        }
                        $div = $includePad ? $padded : ($h1 - $h0) * ($w1 - $w0);
                        $out[] = $div > 0 ? $s / $div : 0.0;
                    }
                }
            }
        }
        $shape = $x->shape;
        $shape[count($shape) - 1] = $OW;
        if ($dims === 2) {
            $shape[2] = $OH;
        }
        return new Tensor($shape, $out);
    }

    public static function adaptivePool(Tensor $x, array $L): Tensor
    {
        $dims = $L['dims'];
        [$N, $C, $H, $W] = self::geometry($x, $dims, $L['type']);
        $OH = $dims === 2 ? $L['oh'] : 1;
        $OW = $L['ow'];
        $isMax = $L['max'];
        $xd = $x->data;
        $out = [];
        $planes = $N * $C;
        $HW = $H * $W;
        for ($p = 0; $p < $planes; $p++) {
            $base = $p * $HW;
            for ($oh = 0; $oh < $OH; $oh++) {
                $h0 = intdiv($oh * $H, $OH);
                $h1 = intdiv(($oh + 1) * $H + $OH - 1, $OH);
                for ($ow = 0; $ow < $OW; $ow++) {
                    $w0 = intdiv($ow * $W, $OW);
                    $w1 = intdiv(($ow + 1) * $W + $OW - 1, $OW);
                    $acc = $isMax ? -INF : 0.0;
                    for ($ih = $h0; $ih < $h1; $ih++) {
                        $row = $base + $ih * $W;
                        for ($iw = $w0; $iw < $w1; $iw++) {
                            $v = $xd[$row + $iw];
                            if ($isMax) {
                                if ($v > $acc || is_nan($v)) {
                                    $acc = $v;
                                }
                            } else {
                                $acc += $v;
                            }
                        }
                    }
                    $out[] = $isMax ? $acc : $acc / (($h1 - $h0) * ($w1 - $w0));
                }
            }
        }
        $shape = $x->shape;
        $shape[count($shape) - 1] = $OW;
        if ($dims === 2) {
            $shape[2] = $OH;
        }
        return new Tensor($shape, $out);
    }
}
