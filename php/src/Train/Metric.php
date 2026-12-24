<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/** Accuracy: categorical (top class), binary (output > 0.5), regression (within std/250). @internal */
final class Metric
{
    private float $precision = -1.0;

    public function __construct(public string $kind)
    {
        if (!in_array($kind, ['categorical', 'binary', 'regression'], true)) {
            throw new NeuralNetException("unknown accuracy \"$kind\" (use categorical, binary or regression)");
        }
    }

    /** Called with all training targets before training (regression uses them). */
    public function init(array $targets): void
    {
        if ($this->kind !== 'regression') {
            return;
        }
        $n = count($targets);
        if ($n === 0) {
            $this->precision = 0.0;
            return;
        }
        $mean = array_sum($targets) / $n;
        $var = 0.0;
        foreach ($targets as $t) {
            $var += ($t - $mean) ** 2;
        }
        $this->precision = sqrt($var / $n) / 250.0;
    }

    public function ready(): bool
    {
        return $this->kind !== 'regression' || $this->precision >= 0.0;
    }

    /** @return array{0: int, 1: int} correct, total */
    public function count(array $pred, int $rows, array $target): array
    {
        if ($this->kind === 'categorical') {
            $cols = intdiv(count($pred), max(1, $rows));
            $correct = 0;
            foreach (Losses::labels($target, $rows, $cols) as $r => $c) {
                $o = $r * $cols;
                $best = 0;
                for ($j = 1; $j < $cols; $j++) {
                    if ($pred[$o + $j] > $pred[$o + $best]) {
                        $best = $j;
                    }
                }
                $correct += $best === $c ? 1 : 0;
            }
            return [$correct, $rows];
        }
        if (count($pred) !== count($target)) {
            throw new NeuralNetException("{$this->kind} accuracy: target size doesn't match the prediction");
        }
        $hits = 0;
        if ($this->kind === 'binary') {
            foreach ($pred as $i => $p) {
                $hits += (($p > 0.5 ? 1.0 : 0.0) == $target[$i]) ? 1 : 0;
            }
        } else {
            foreach ($pred as $i => $p) {
                $hits += abs($p - $target[$i]) < $this->precision ? 1 : 0;
            }
        }
        return [$hits, count($pred)];
    }
}
