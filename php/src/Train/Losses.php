<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/**
 * Loss functions, the same formulas as the C++ library: the mean loss over the batch and dL/dpred
 * (already divided by the batch size).
 *
 * @internal
 */
final class Losses
{
    public const NAMES = ['categorical_crossentropy', 'binary_crossentropy', 'mean_squared_error', 'mean_absolute_error'];
    private const EPS = 1e-7;

    public static function canonical(string $name): string
    {
        $n = strtolower(trim($name));
        $n = match ($n) {
            'mse' => 'mean_squared_error',
            'mae' => 'mean_absolute_error',
            'crossentropy', 'cce' => 'categorical_crossentropy',
            'bce' => 'binary_crossentropy',
            default => $n,
        };
        if (!in_array($n, self::NAMES, true)) {
            throw new NeuralNetException("unknown loss \"$name\" (use " . implode(', ', self::NAMES) . ')');
        }
        return $n;
    }

    /**
     * @param float[] $pred
     * @param float[] $target
     * @param ?float[] $grad filled with dL/dpred when not null
     */
    public static function compute(string $loss, array $pred, int $rows, array $target, ?array &$grad = null, bool $wantGrad = false): float
    {
        if ($rows === 0) {
            return 0.0;
        }
        $cols = intdiv(count($pred), $rows);
        if ($loss === 'categorical_crossentropy') {
            return self::crossentropy($pred, $rows, $cols, $target, $grad, $wantGrad);
        }
        if (count($target) !== count($pred)) {
            throw new NeuralNetException("$loss: target has " . count($target) . ' values, prediction has ' . count($pred));
        }
        $total = 0.0;
        $count = count($pred);
        $g = [];
        switch ($loss) {
            case 'binary_crossentropy':
                foreach ($pred as $i => $p) {
                    $p = max(self::EPS, min(1.0 - self::EPS, $p));
                    $t = $target[$i];
                    $total -= $t * log($p) + (1.0 - $t) * log(1.0 - $p);
                    $g[] = -($t / $p - (1.0 - $t) / (1.0 - $p)) / $count;
                }
                break;
            case 'mean_squared_error':
                foreach ($pred as $i => $p) {
                    $d = $target[$i] - $p;
                    $total += $d * $d;
                    $g[] = -2.0 * $d / $count;
                }
                break;
            case 'mean_absolute_error':
                foreach ($pred as $i => $p) {
                    $d = $p - $target[$i];
                    $total += abs($d);
                    $g[] = ($d > 0.0 ? 1.0 : ($d < 0.0 ? -1.0 : 0.0)) / $count;
                }
                break;
        }
        if ($wantGrad) {
            $grad = $g;
        }
        return $total / $count;
    }

    /** Softmax followed by cross-entropy: (probs - one_hot) / rows, with respect to the softmax input. */
    public static function softmaxGradient(array $probs, int $rows, array $target): array
    {
        $cols = intdiv(count($probs), max(1, $rows));
        $d = $probs;
        if (count($target) === count($probs) && $cols > 1) {
            foreach ($target as $i => $t) {
                $d[$i] -= $t;
            }
        } else {
            foreach (self::labels($target, $rows, $cols) as $r => $c) {
                $d[$r * $cols + $c] -= 1.0;
            }
        }
        if ($rows > 0) {
            foreach ($d as $i => $v) {
                $d[$i] = $v / $rows;
            }
        }
        return $d;
    }

    /** @return int[] class id per row, from class ids (one per row) or one-hot rows */
    public static function labels(array $target, int $rows, int $cols): array
    {
        $out = [];
        if (count($target) === $rows) {
            foreach ($target as $v) {
                $c = (int) round($v);
                if ($c < 0 || $c >= $cols || abs($v - $c) > 1e-3) {
                    throw new NeuralNetException("crossentropy: class id $v out of range (the model has $cols outputs)");
                }
                $out[] = $c;
            }
            return $out;
        }
        if (count($target) === $rows * $cols) {
            for ($r = 0; $r < $rows; $r++) {
                $best = 0;
                for ($c = 1; $c < $cols; $c++) {
                    if ($target[$r * $cols + $c] > $target[$r * $cols + $best]) {
                        $best = $c;
                    }
                }
                $out[] = $best;
            }
            return $out;
        }
        throw new NeuralNetException("crossentropy: targets are neither class ids nor one-hot rows for $cols classes");
    }

    private static function crossentropy(array $pred, int $rows, int $cols, array $target, ?array &$grad, bool $wantGrad): float
    {
        $total = 0.0;
        $g = $wantGrad ? array_fill(0, count($pred), 0.0) : [];
        if (count($target) === count($pred) && $cols > 1) {
            foreach ($target as $i => $t) {
                if ($t == 0.0) {
                    continue;
                }
                $p = max(self::EPS, min(1.0 - self::EPS, $pred[$i]));
                $total -= $t * log($p);
                if ($wantGrad) {
                    $g[$i] = -$t / $p / $rows;
                }
            }
        } else {
            foreach (self::labels($target, $rows, $cols) as $r => $c) {
                $i = $r * $cols + $c;
                $p = max(self::EPS, min(1.0 - self::EPS, $pred[$i]));
                $total -= log($p);
                if ($wantGrad) {
                    $g[$i] = -1.0 / $p / $rows;
                }
            }
        }
        if ($wantGrad) {
            $grad = $g;
        }
        return $total / $rows;
    }
}
