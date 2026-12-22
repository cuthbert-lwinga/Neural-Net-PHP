<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * LSTM / GRU / RNN with PyTorch's layouts and gate order (LSTM i,f,g,o; GRU r,z,n).
 * [batch, time, in] -> [batch, time, hidden * directions]; the state starts at zero. (C++: src/recurrent.cpp)
 */
final class Recurrent
{
    /**
     * @param array $L prepared layer: cell (lstm|gru|rnn_tanh|rnn_relu), in, hidden, layers, dirs,
     *                 w[layer*dirs+d] = [wih, whh, bih, bhh] flat arrays in PyTorch layout
     */
    public static function forward(Tensor $x, array $L): Tensor
    {
        if (count($x->shape) !== 3 || $x->shape[2] !== $L['in']) {
            throw new NeuralNetException("{$L['type']}: expects [batch, time, {$L['in']}], got [" . implode(', ', $x->shape) . ']');
        }
        [$N, $T] = $x->shape;
        $H = $L['hidden'];
        $D = $L['dirs'];
        $in = $x->data;
        $F = $L['in'];
        for ($l = 0; $l < $L['layers']; $l++) {
            $width = $H * $D;
            $out = array_fill(0, $N * $T * $width, 0.0);
            for ($d = 0; $d < $D; $d++) {
                self::direction($in, $out, $N, $T, $F, $H, $width, $d, $L['cell'], $L['w'][$l * $D + $d]);
            }
            $in = $out;
            $F = $width;
        }
        return new Tensor([$N, $T, $H * $D], $in);
    }

    /**
     * @param float[] $in
     * @param float[] $out
     */
    private static function direction(array $in, array &$out, int $N, int $T, int $F, int $H, int $width, int $d, string $cell, array $w): void
    {
        [$wih, $whh, $bih, $bhh] = $w;
        $gates = $cell === 'lstm' ? 4 : ($cell === 'gru' ? 3 : 1);
        $G = $gates * $H;
        $gru = $cell === 'gru';
        // Input part of every step at once: xp = x . W_ih^T + b_ih (+ b_hh except GRU).
        $xp = [];
        $rows = $N * $T;
        for ($r = 0; $r < $rows; $r++) {
            $xb = $r * $F;
            for ($j = 0; $j < $G; $j++) {
                $s = $bih[$j] + ($gru ? 0.0 : $bhh[$j]);
                $wb = $j * $F;
                for ($i = 0; $i < $F; $i++) {
                    $s += $in[$xb + $i] * $wih[$wb + $i];
                }
                $xp[] = $s;
            }
        }
        for ($n = 0; $n < $N; $n++) {
            $h = array_fill(0, $H, 0.0);
            $c = array_fill(0, $H, 0.0);
            for ($s = 0; $s < $T; $s++) {
                $t = $d === 0 ? $s : $T - 1 - $s;
                // Hidden part: hh = h . W_hh^T (+ b_hh for GRU); zero at the first step.
                $hh = [];
                for ($j = 0; $j < $G; $j++) {
                    $acc = $gru ? $bhh[$j] : 0.0;
                    if ($s > 0) {
                        $wb = $j * $H;
                        for ($i = 0; $i < $H; $i++) {
                            $acc += $h[$i] * $whh[$wb + $i];
                        }
                    }
                    $hh[] = $acc;
                }
                $a = ($n * $T + $t) * $G;
                switch ($cell) {
                    case 'lstm':
                        for ($j = 0; $j < $H; $j++) {
                            $ig = 1.0 / (1.0 + exp(-($xp[$a + $j] + $hh[$j])));
                            $fg = 1.0 / (1.0 + exp(-($xp[$a + $H + $j] + $hh[$H + $j])));
                            $gg = tanh($xp[$a + 2 * $H + $j] + $hh[2 * $H + $j]);
                            $og = 1.0 / (1.0 + exp(-($xp[$a + 3 * $H + $j] + $hh[3 * $H + $j])));
                            $c[$j] = $fg * $c[$j] + $ig * $gg;
                            $h[$j] = $og * tanh($c[$j]);
                        }
                        break;
                    case 'gru':
                        for ($j = 0; $j < $H; $j++) {
                            $rg = 1.0 / (1.0 + exp(-($xp[$a + $j] + $hh[$j])));
                            $zg = 1.0 / (1.0 + exp(-($xp[$a + $H + $j] + $hh[$H + $j])));
                            $ng = tanh($xp[$a + 2 * $H + $j] + $rg * $hh[2 * $H + $j]);
                            $h[$j] = (1.0 - $zg) * $ng + $zg * $h[$j];
                        }
                        break;
                    case 'rnn_tanh':
                        for ($j = 0; $j < $H; $j++) {
                            $h[$j] = tanh($xp[$a + $j] + $hh[$j]);
                        }
                        break;
                    default:
                        for ($j = 0; $j < $H; $j++) {
                            $v = $xp[$a + $j] + $hh[$j];
                            $h[$j] = $v > 0.0 ? $v : 0.0;
                        }
                }
                $o = ($n * $T + $t) * $width + $d * $H;
                for ($j = 0; $j < $H; $j++) {
                    $out[$o + $j] = $h[$j];
                }
            }
        }
    }
}
