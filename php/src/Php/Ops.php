<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * Element-wise maths, dense layers and shape operations of the pure-PHP engine.
 * Each follows the C++ layer of the same name (src/layers.cpp, src/graph.cpp) so both engines agree.
 */
final class Ops
{
    // ------------------------------------------------------------------ activations

    public static function activation(string $kind, Tensor $x, float $slope = 0.01): Tensor
    {
        $d = $x->data;
        $out = [];
        switch ($kind) {
            case 'relu':
                foreach ($d as $v) {
                    $out[] = $v > 0.0 ? $v : 0.0;
                }
                break;
            case 'relu6':
                foreach ($d as $v) {
                    $out[] = $v > 0.0 ? ($v < 6.0 ? $v : 6.0) : 0.0;
                }
                break;
            case 'leaky_relu':
                foreach ($d as $v) {
                    $out[] = $v > 0.0 ? $v : $v * $slope;
                }
                break;
            case 'sigmoid':
                foreach ($d as $v) {
                    $out[] = 1.0 / (1.0 + exp(-$v));
                }
                break;
            case 'tanh':
                foreach ($d as $v) {
                    $out[] = tanh($v);
                }
                break;
            case 'silu':
                foreach ($d as $v) {
                    $out[] = $v / (1.0 + exp(-$v));
                }
                break;
            case 'gelu':
                foreach ($d as $v) {
                    $out[] = 0.5 * $v * (1.0 + self::erf($v * 0.70710678118654752));
                }
                break;
            case 'gelu_tanh':
                foreach ($d as $v) {
                    $out[] = 0.5 * $v * (1.0 + tanh(0.79788456080286536 * ($v + 0.044715 * $v * $v * $v)));
                }
                break;
            case 'hardsigmoid':
                foreach ($d as $v) {
                    $t = $v + 3.0;
                    $out[] = ($t > 0.0 ? ($t < 6.0 ? $t : 6.0) : 0.0) / 6.0;
                }
                break;
            case 'hardswish':
                foreach ($d as $v) {
                    $t = $v + 3.0;
                    $out[] = $v * ($t > 0.0 ? ($t < 6.0 ? $t : 6.0) : 0.0) / 6.0;
                }
                break;
            case 'exp':
                foreach ($d as $v) {
                    $out[] = exp($v);
                }
                break;
            case 'linear':
            case 'dropout':
                return $x;
            default:
                throw new NeuralNetException("activation \"$kind\" is not supported");
        }
        return new Tensor($x->shape, $out);
    }

    /** Error function (PHP has none). Max error about 1.2e-7, plenty for float32 models. */
    public static function erf(float $x): float
    {
        // Numerical Recipes erfc with Chebyshev fit.
        $z = abs($x);
        $t = 1.0 / (1.0 + 0.5 * $z);
        $r = $t * exp(-$z * $z - 1.26551223 + $t * (1.00002368 + $t * (0.37409196 + $t * (0.09678418 +
            $t * (-0.18628806 + $t * (0.27886807 + $t * (-1.13520398 + $t * (1.48851587 +
            $t * (-0.82215223 + $t * 0.17087277)))))))));
        return $x >= 0.0 ? 1.0 - $r : $r - 1.0;
    }

    public static function softmax(Tensor $x): Tensor
    {
        $cols = $x->dim(-1);
        $d = $x->data;
        $n = count($d);
        $out = [];
        for ($r = 0; $r < $n; $r += $cols) {
            $mx = $d[$r];
            for ($j = 1; $j < $cols; $j++) {
                if ($d[$r + $j] > $mx) {
                    $mx = $d[$r + $j];
                }
            }
            $row = [];
            $sum = 0.0;
            for ($j = 0; $j < $cols; $j++) {
                $e = exp($d[$r + $j] - $mx);
                $row[] = $e;
                $sum += $e;
            }
            foreach ($row as $e) {
                $out[] = $e / $sum;
            }
        }
        return new Tensor($x->shape, $out);
    }

    public static function affine(Tensor $x, float $scale, float $shift): Tensor
    {
        $out = [];
        foreach ($x->data as $v) {
            $out[] = $v * $scale + $shift;
        }
        return new Tensor($x->shape, $out);
    }

    // ------------------------------------------------------------------ dense

    /**
     * y = x . W + b on the last dimension; W is [in, out] (flat), b is [out].
     *
     * @param float[] $w
     * @param float[] $b
     */
    public static function dense(Tensor $x, array $w, array $b, int $in, int $outF): Tensor
    {
        if ($x->dim(-1) !== $in) {
            throw new NeuralNetException("dense: expects $in features, got [" . implode(', ', $x->shape) . ']');
        }
        $d = $x->data;
        $n = count($d);
        $out = [];
        for ($r = 0; $r < $n; $r += $in) {
            $acc = $b;
            for ($i = 0; $i < $in; $i++) {
                $xi = $d[$r + $i];
                if ($xi == 0.0) {
                    continue;
                }
                $off = $i * $outF;
                for ($j = 0; $j < $outF; $j++) {
                    $acc[$j] += $xi * $w[$off + $j];
                }
            }
            foreach ($acc as $v) {
                $out[] = $v;
            }
        }
        $shape = $x->shape;
        $shape[count($shape) - 1] = $outF;
        return new Tensor($shape, $out);
    }

    // ------------------------------------------------------------------ broadcasting

    /** @return int[] */
    public static function broadcastShapes(array $a, array $b): array
    {
        $r = max(count($a), count($b));
        $out = [];
        for ($i = 0; $i < $r; $i++) {
            $da = $i < $r - count($a) ? 1 : $a[$i - ($r - count($a))];
            $db = $i < $r - count($b) ? 1 : $b[$i - ($r - count($b))];
            if ($da === $db || $db === 1) {
                $out[] = $da;
            } elseif ($da === 1) {
                $out[] = $db;
            } else {
                throw new NeuralNetException('shapes [' . implode(', ', $a) . '] and [' . implode(', ', $b) . "] can't be broadcast together");
            }
        }
        return $out;
    }

    /** Element-wise a (op) b with NumPy broadcasting; op is add, sub, mul or div. */
    public static function binary(string $op, Tensor $a, Tensor $b): Tensor
    {
        $shape = self::broadcastShapes($a->shape, $b->shape);
        $pa = $a->data;
        $pb = $b->data;
        $out = [];
        if ($a->shape === $b->shape) {
            $n = count($pa);
            switch ($op) {
                case 'add': for ($i = 0; $i < $n; $i++) { $out[] = $pa[$i] + $pb[$i]; } break;
                case 'sub': for ($i = 0; $i < $n; $i++) { $out[] = $pa[$i] - $pb[$i]; } break;
                case 'mul': for ($i = 0; $i < $n; $i++) { $out[] = $pa[$i] * $pb[$i]; } break;
                case 'div': for ($i = 0; $i < $n; $i++) { $out[] = $pa[$i] / $pb[$i]; } break;
                default: throw new NeuralNetException("unknown binary op \"$op\"");
            }
            return new Tensor($shape, $out);
        }
        // Strides per output dim (0 where an input is stretched), merged so the inner loop is long.
        $r = count($shape);
        $sa = self::broadcastStrides($a->shape, $r);
        $sb = self::broadcastStrides($b->shape, $r);
        $ms = $ma = $mb = [];
        for ($i = 0; $i < $r; $i++) {
            if ($shape[$i] === 1) {
                continue;
            }
            $k = count($ms) - 1;
            if ($k >= 0 && ($ma[$k] === 0) === ($sa[$i] === 0) && ($mb[$k] === 0) === ($sb[$i] === 0)
                && ($ma[$k] === 0 || $ma[$k] === $sa[$i] * $shape[$i]) && ($mb[$k] === 0 || $mb[$k] === $sb[$i] * $shape[$i])) {
                $ms[$k] *= $shape[$i];
                if ($ma[$k] !== 0) {
                    $ma[$k] = $sa[$i];
                }
                if ($mb[$k] !== 0) {
                    $mb[$k] = $sb[$i];
                }
            } else {
                $ms[] = $shape[$i];
                $ma[] = $sa[$i];
                $mb[] = $sb[$i];
            }
        }
        if (!$ms) {
            return new Tensor($shape, [self::apply($op, $pa[0], $pb[0])]);
        }
        $m = count($ms);
        $inner = $ms[$m - 1];
        $ia = $ma[$m - 1];
        $ib = $mb[$m - 1];
        $total = (int) array_product($shape);
        $rows = intdiv($total, $inner);
        for ($row = 0; $row < $rows; $row++) {
            $rem = $row;
            $oa = $ob = 0;
            for ($k = $m - 2; $k >= 0; $k--) {
                $idx = $rem % $ms[$k];
                $rem = intdiv($rem, $ms[$k]);
                $oa += $idx * $ma[$k];
                $ob += $idx * $mb[$k];
            }
            switch ($op) {
                case 'add': for ($j = 0; $j < $inner; $j++) { $out[] = $pa[$oa + $j * $ia] + $pb[$ob + $j * $ib]; } break;
                case 'sub': for ($j = 0; $j < $inner; $j++) { $out[] = $pa[$oa + $j * $ia] - $pb[$ob + $j * $ib]; } break;
                case 'mul': for ($j = 0; $j < $inner; $j++) { $out[] = $pa[$oa + $j * $ia] * $pb[$ob + $j * $ib]; } break;
                case 'div': for ($j = 0; $j < $inner; $j++) { $out[] = $pa[$oa + $j * $ia] / $pb[$ob + $j * $ib]; } break;
                default: throw new NeuralNetException("unknown binary op \"$op\"");
            }
        }
        return new Tensor($shape, $out);
    }

    private static function apply(string $op, float $a, float $b): float
    {
        return match ($op) {
            'add' => $a + $b,
            'sub' => $a - $b,
            'mul' => $a * $b,
            'div' => $a / $b,
            default => throw new NeuralNetException("unknown binary op \"$op\""),
        };
    }

    /** @return int[] */
    private static function broadcastStrides(array $s, int $r): array
    {
        $st = array_fill(0, $r, 0);
        $acc = 1;
        $n = count($s);
        for ($k = 0; $k < $n; $k++) {
            $i = $n - 1 - $k;
            $st[$r - 1 - $k] = $s[$i] === 1 ? 0 : $acc;
            $acc *= $s[$i];
        }
        return $st;
    }

    // ------------------------------------------------------------------ shape operations

    public static function resolveAxis(int $axis, int $rank, string $who): int
    {
        $a = $axis < 0 ? $axis + $rank : $axis;
        if ($a < 1 || $a >= $rank) {
            throw new NeuralNetException("$who: axis $axis doesn't fit a {$rank}-D input (dim 0, the batch, can't be used)");
        }
        return $a;
    }

    /** @param Tensor[] $in */
    public static function concat(array $in, int $axis): Tensor
    {
        if (count($in) === 1) {
            return $in[0];
        }
        $a = self::resolveAxis($axis, count($in[0]->shape), 'concat');
        $shape = $in[0]->shape;
        $shape[$a] = 0;
        foreach ($in as $t) {
            $shape[$a] += $t->shape[$a];
        }
        $outer = 1;
        for ($d = 0; $d < $a; $d++) {
            $outer *= $shape[$d];
        }
        $inners = [];
        foreach ($in as $t) {
            $inners[] = intdiv(count($t->data), max(1, $outer));
        }
        $out = [];
        for ($o = 0; $o < $outer; $o++) {
            foreach ($in as $k => $t) {
                $inner = $inners[$k];
                $src = $t->data;
                $base = $o * $inner;
                for ($j = 0; $j < $inner; $j++) {
                    $out[] = $src[$base + $j];
                }
            }
        }
        return new Tensor($shape, $out);
    }

    public static function slice(Tensor $x, int $axis, int $start, ?int $end, int $step): Tensor
    {
        $a = self::resolveAxis($axis, count($x->shape), 'slice');
        $n = $x->shape[$a];
        $fix = static function (?int $v) use ($n): int {
            if ($v === null) {
                return $n;
            }
            if ($v < 0) {
                $v += $n;
            }
            return min(max($v, 0), $n);
        };
        $s = $fix($start);
        $e = $fix($end);
        $count = $e > $s ? intdiv($e - $s + $step - 1, $step) : 0;
        $shape = $x->shape;
        $shape[$a] = $count;
        $outer = 1;
        $inner = 1;
        for ($d = 0; $d < $a; $d++) {
            $outer *= $x->shape[$d];
        }
        for ($d = $a + 1; $d < count($shape); $d++) {
            $inner *= $x->shape[$d];
        }
        $src = $x->data;
        $out = [];
        for ($o = 0; $o < $outer; $o++) {
            for ($i = 0; $i < $count; $i++) {
                $base = ($o * $n + $s + $i * $step) * $inner;
                for ($j = 0; $j < $inner; $j++) {
                    $out[] = $src[$base + $j];
                }
            }
        }
        return new Tensor($shape, $out);
    }

    /** @param int[] $shape non-batch sizes, one may be -1 */
    public static function reshape(Tensor $x, array $shape): Tensor
    {
        $total = intdiv(count($x->data), max(1, $x->shape[0]));
        $known = 1;
        $free = 0;
        foreach ($shape as $d) {
            if ($d < 0) {
                $free++;
            } else {
                $known *= $d;
            }
        }
        $out = [$x->shape[0]];
        foreach ($shape as $d) {
            $out[] = $d >= 0 ? $d : ($known > 0 ? intdiv($total, $known) : 0);
        }
        if ($free > 1 || array_product($out) !== count($x->data)) {
            throw new NeuralNetException('reshape: can\'t reshape [' . implode(', ', $x->shape) . '] to [batch, ' . implode(', ', $shape) . ']');
        }
        return new Tensor($out, $x->data);
    }

    public static function flatten(Tensor $x, int $start, int $end): Tensor
    {
        $r = count($x->shape);
        if ($r < 2) {
            return $x;
        }
        $s = $start < 0 ? $start + $r : $start;
        $e = $end < 0 ? $end + $r : $end;
        if ($s < 1 || $e >= $r || $s > $e) {
            throw new NeuralNetException("flatten: dims $start..$end don't fit a {$r}-D input");
        }
        $out = [];
        $merged = 1;
        for ($i = 0; $i < $r; $i++) {
            if ($i < $s || $i > $e) {
                $out[] = $x->shape[$i];
                continue;
            }
            $merged *= $x->shape[$i];
            if ($i === $e) {
                $out[] = $merged;
            }
        }
        return new Tensor($out, $x->data);
    }

    /** @param int[] $dims reordering of 0..n-1 with dims[0] = 0 */
    public static function permute(Tensor $x, array $dims): Tensor
    {
        $r = count($x->shape);
        if (count($dims) !== $r) {
            throw new NeuralNetException('permute: has ' . count($dims) . " dims, input has $r");
        }
        $shape = [];
        foreach ($dims as $d) {
            $shape[] = $x->shape[$d];
        }
        if ($r < 2 || !$x->data) {
            return new Tensor($shape, $x->data);
        }
        $inStrides = array_fill(0, $r, 1);
        for ($k = $r - 2; $k >= 0; $k--) {
            $inStrides[$k] = $inStrides[$k + 1] * $x->shape[$k + 1];
        }
        $st = [];
        foreach ($dims as $d) {
            $st[] = $inStrides[$d];
        }
        $src = $x->data;
        $out = [];
        $inner = $shape[$r - 1];
        $innerStride = $st[$r - 1];
        $rows = intdiv(count($src), max(1, $inner));
        $idx = array_fill(0, $r, 0);
        for ($row = 0; $row < $rows; $row++) {
            $off = 0;
            for ($k = 0; $k < $r - 1; $k++) {
                $off += $idx[$k] * $st[$k];
            }
            for ($j = 0; $j < $inner; $j++) {
                $out[] = $src[$off + $j * $innerStride];
            }
            for ($k = $r - 2; $k >= 0; $k--) {
                if (++$idx[$k] < $shape[$k]) {
                    break;
                }
                $idx[$k] = 0;
            }
        }
        return new Tensor($shape, $out);
    }

    /** @param int[] $dims non-batch dimensions to average over */
    public static function mean(Tensor $x, array $dims, bool $keepdim): Tensor
    {
        $r = count($x->shape);
        $ds = [];
        foreach ($dims as $d) {
            $ds[self::resolveAxis($d, $r, 'mean')] = true;
        }
        $outShape = [];
        $outStride = array_fill(0, $r, 0);
        $acc = 1;
        $count = 1;
        for ($k = $r - 1; $k >= 0; $k--) {
            if (isset($ds[$k])) {
                $count *= $x->shape[$k];
            } else {
                $outStride[$k] = $acc;
                $acc *= $x->shape[$k];
            }
        }
        for ($k = 0; $k < $r; $k++) {
            if (!isset($ds[$k])) {
                $outShape[] = $x->shape[$k];
            } elseif ($keepdim) {
                $outShape[] = 1;
            }
        }
        // Fast path: the reduced dims are the trailing ones (global average pooling).
        $trailing = true;
        for ($k = $r - count($ds); $k < $r; $k++) {
            if (!isset($ds[$k])) {
                $trailing = false;
            }
        }
        $src = $x->data;
        if ($trailing) {
            $out = [];
            $n = count($src);
            for ($o = 0; $o < $n; $o += $count) {
                $s = 0.0;
                for ($j = 0; $j < $count; $j++) {
                    $s += $src[$o + $j];
                }
                $out[] = $s / $count;
            }
            return new Tensor($outShape, $out);
        }
        $sums = array_fill(0, $acc, 0.0);
        $idx = array_fill(0, $r, 0);
        foreach ($src as $v) {
            $o = 0;
            for ($k = 0; $k < $r; $k++) {
                $o += $idx[$k] * $outStride[$k];
            }
            $sums[$o] += $v;
            for ($k = $r - 1; $k >= 0; $k--) {
                if (++$idx[$k] < $x->shape[$k]) {
                    break;
                }
                $idx[$k] = 0;
            }
        }
        foreach ($sums as $i => $s) {
            $sums[$i] = $s / $count;
        }
        return new Tensor($outShape, $sums);
    }

    /** @param array<int, array{0: int, 1: int}> $pads [before, after] per dimension from dim 1 */
    public static function pad(Tensor $x, array $pads, float $value): Tensor
    {
        $in = $x->shape;
        $nd = count($in);
        $out = $in;
        $before = array_fill(0, $nd, 0);
        foreach ($pads as $i => [$a, $b]) {
            $out[$i + 1] += $a + $b;
            $before[$i + 1] = $a;
        }
        $outStride = array_fill(0, $nd, 1);
        for ($d = $nd - 1; $d > 0; $d--) {
            $outStride[$d - 1] = $outStride[$d] * $out[$d];
        }
        $y = array_fill(0, (int) array_product($out), $value);
        $row = $in[$nd - 1];
        $src = $x->data;
        $rows = intdiv(count($src), max($row, 1));
        for ($r = 0; $r < $rows; $r++) {
            $rem = $r;
            $off = $before[$nd - 1];
            for ($d = $nd - 2; $d >= 0; $d--) {
                $i = $rem % $in[$d];
                $rem = intdiv($rem, $in[$d]);
                $off += ($i + $before[$d]) * $outStride[$d];
            }
            $base = $r * $row;
            for ($j = 0; $j < $row; $j++) {
                $y[$off + $j] = $src[$base + $j];
            }
        }
        return new Tensor($out, $y);
    }

    /** F.interpolate for [N, C, H, W]: nearest or bilinear. */
    public static function upsample(Tensor $x, string $mode, float $scaleH, float $scaleW, int $sizeH, int $sizeW, bool $alignCorners): Tensor
    {
        [$n, $c, $ih, $iw] = $x->shape;
        $oh = $sizeH > 0 ? $sizeH : (int) floor($ih * $scaleH);
        $ow = $sizeW > 0 ? $sizeW : (int) floor($iw * $scaleW);
        if ($oh < 1 || $ow < 1) {
            throw new NeuralNetException('upsample: output would be empty');
        }
        $fh = $sizeH > 0 ? 0.0 : $scaleH;
        $fw = $sizeW > 0 ? 0.0 : $scaleW;
        $out = [];
        $planes = $n * $c;
        for ($p = 0; $p < $planes; $p++) {
            $plane = array_slice($x->data, $p * $ih * $iw, $ih * $iw);
            if ($mode === 'nearest') {
                $nh = self::f32(self::coordScale($ih, $oh, $fh, false));
                $nw = self::f32(self::coordScale($iw, $ow, $fw, false));
                for ($yy = 0; $yy < $oh; $yy++) {
                    $sy = min((int) floor(self::f32($yy * $nh)), $ih - 1);
                    for ($xx = 0; $xx < $ow; $xx++) {
                        $sx = min((int) floor(self::f32($xx * $nw)), $iw - 1);
                        $out[] = $plane[$sy * $iw + $sx];
                    }
                }
            } else {
                foreach (self::resizeBilinear($plane, $ih, $iw, $oh, $ow, $alignCorners, $fh, $fw) as $v) {
                    $out[] = $v;
                }
            }
        }
        return new Tensor([$n, $c, $oh, $ow], $out);
    }

    public static function coordScale(int $in, int $out, float $factor, bool $alignCorners): float
    {
        if ($alignCorners) {
            return $out > 1 ? ($in - 1) / ($out - 1) : 0.0;
        }
        return $factor > 0 ? 1.0 / $factor : $in / $out;
    }

    /** Rounds to float32, for coordinates where C++ uses float maths. */
    public static function f32(float $v): float
    {
        return unpack('g', pack('g', $v))[1];
    }

    /**
     * One plane like F.interpolate(mode="bilinear", antialias=False), with the C++ float coordinate maths.
     *
     * @param float[] $src
     * @return float[]
     */
    public static function resizeBilinear(array $src, int $ih, int $iw, int $oh, int $ow, bool $alignCorners, float $factorH = 0.0, float $factorW = 0.0): array
    {
        $sh = self::f32(self::coordScale($ih, $oh, $factorH, $alignCorners));
        $sw = self::f32(self::coordScale($iw, $ow, $factorW, $alignCorners));
        $xs = [];
        for ($x = 0; $x < $ow; $x++) {
            $fx = $alignCorners ? self::f32($sw * $x) : self::f32(self::f32($sw * self::f32($x + 0.5)) - 0.5);
            if ($fx < 0.0) {
                $fx = 0.0;
            }
            $x0 = min((int) $fx, $iw - 1);
            $x1 = $x0 + ($x0 < $iw - 1 ? 1 : 0);
            $lx = self::f32($fx - $x0);
            $xs[] = [$x0, $x1, $lx, self::f32(1.0 - $lx)];
        }
        $dst = [];
        for ($y = 0; $y < $oh; $y++) {
            $fy = $alignCorners ? self::f32($sh * $y) : self::f32(self::f32($sh * self::f32($y + 0.5)) - 0.5);
            if ($fy < 0.0) {
                $fy = 0.0;
            }
            $y0 = min((int) $fy, $ih - 1);
            $y1 = $y0 + ($y0 < $ih - 1 ? 1 : 0);
            $ly = self::f32($fy - $y0);
            $hy = self::f32(1.0 - $ly);
            $r0 = $y0 * $iw;
            $r1 = $y1 * $iw;
            foreach ($xs as [$x0, $x1, $lx, $hx]) {
                $dst[] = $hy * ($hx * $src[$r0 + $x0] + $lx * $src[$r0 + $x1]) + $ly * ($hx * $src[$r1 + $x0] + $lx * $src[$r1 + $x1]);
            }
        }
        return $dst;
    }

    // ------------------------------------------------------------------ embeddings and norms

    /** @param float[] $w [num, dim] flat */
    public static function embedding(Tensor $x, array $w, int $num, int $dim): Tensor
    {
        $out = [];
        foreach ($x->data as $i => $v) {
            $id = (int) $v;
            if (!($v >= 0.0) || (float) $id != $v || $id >= $num) {
                throw new NeuralNetException("embedding: input $v at position $i is not a token id in [0, $num)");
            }
            $base = $id * $dim;
            for ($j = 0; $j < $dim; $j++) {
                $out[] = $w[$base + $j];
            }
        }
        $shape = $x->shape;
        $shape[] = $dim;
        return new Tensor($shape, $out);
    }

    /**
     * @param float[] $w
     * @param float[] $b
     */
    public static function layerNorm(Tensor $x, array $w, array $b, float $eps): Tensor
    {
        $D = count($w);
        if ($x->dim(-1) !== $D) {
            throw new NeuralNetException("layer_norm: expects $D features in the last dimension");
        }
        return new Tensor($x->shape, self::layerNormRows($x->data, $w, $b, $eps));
    }

    /**
     * LayerNorm over rows of width count($w); flat in, flat out.
     *
     * @param float[] $d
     * @param float[] $w
     * @param float[] $b
     * @return float[]
     */
    public static function layerNormRows(array $d, array $w, array $b, float $eps): array
    {
        $D = count($w);
        $n = count($d);
        $out = [];
        for ($r = 0; $r < $n; $r += $D) {
            $mean = 0.0;
            for ($i = 0; $i < $D; $i++) {
                $mean += $d[$r + $i];
            }
            $mean /= $D;
            $var = 0.0;
            for ($i = 0; $i < $D; $i++) {
                $t = $d[$r + $i] - $mean;
                $var += $t * $t;
            }
            $inv = 1.0 / sqrt($var / $D + $eps);
            for ($i = 0; $i < $D; $i++) {
                $out[] = ($d[$r + $i] - $mean) * $inv * $w[$i] + $b[$i];
            }
        }
        return $out;
    }

    /**
     * @param float[] $scale
     * @param float[] $shift
     */
    public static function batchNorm(Tensor $x, array $scale, array $shift): Tensor
    {
        $C = count($scale);
        if ($x->shape[1] !== $C) {
            throw new NeuralNetException("batch_norm: expects $C channels in dimension 1");
        }
        $inner = intdiv(count($x->data), $x->shape[0] * $C);
        $out = [];
        $d = $x->data;
        $planes = $x->shape[0] * $C;
        for ($p = 0; $p < $planes; $p++) {
            $s = $scale[$p % $C];
            $t = $shift[$p % $C];
            $base = $p * $inner;
            for ($i = 0; $i < $inner; $i++) {
                $out[] = $d[$base + $i] * $s + $t;
            }
        }
        return new Tensor($x->shape, $out);
    }

    public static function lastStep(Tensor $x): Tensor
    {
        [$n, $t, $f] = $x->shape;
        $out = [];
        for ($i = 0; $i < $n; $i++) {
            $base = ($i * $t + $t - 1) * $f;
            for ($j = 0; $j < $f; $j++) {
                $out[] = $x->data[$base + $j];
            }
        }
        return new Tensor([$n, $f], $out);
    }
}
