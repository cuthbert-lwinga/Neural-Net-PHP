<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/** relu, leaky_relu, sigmoid, tanh, linear and softmax (over the last dimension). @internal */
final class ActivationLayer extends TrainLayer
{
    public const KINDS = ['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear', 'softmax'];

    /** @var float[] what backward needs: the input (relu, leaky_relu) or the output (the rest) */
    private array $saved = [];
    private int $cols = 1;

    public function __construct(public string $kind, public float $slope = 0.01)
    {
        if (!in_array($kind, self::KINDS, true)) {
            throw new NeuralNetException("unknown activation \"$kind\" (use " . implode(', ', self::KINDS) . ')');
        }
    }

    public function type(): string
    {
        return $this->kind;
    }

    public function forward(array $x, array $shape, bool $training): array
    {
        $y = [];
        switch ($this->kind) {
            case 'relu':
                foreach ($x as $v) {
                    $y[] = $v > 0.0 ? $v : 0.0;
                }
                break;
            case 'leaky_relu':
                $s = $this->slope;
                foreach ($x as $v) {
                    $y[] = $v > 0.0 ? $v : $v * $s;
                }
                break;
            case 'sigmoid':
                foreach ($x as $v) {
                    $y[] = 1.0 / (1.0 + exp(-$v));
                }
                break;
            case 'tanh':
                foreach ($x as $v) {
                    $y[] = tanh($v);
                }
                break;
            case 'linear':
                $y = $x;
                break;
            case 'softmax':
                $c = (int) end($shape);
                $this->cols = max(1, $c);
                $n = count($x);
                for ($o = 0; $o < $n; $o += $c) {
                    $max = -INF;
                    for ($j = 0; $j < $c; $j++) {
                        if ($x[$o + $j] > $max) {
                            $max = $x[$o + $j];
                        }
                    }
                    $sum = 0.0;
                    $row = [];
                    for ($j = 0; $j < $c; $j++) {
                        $e = exp($x[$o + $j] - $max);
                        $row[] = $e;
                        $sum += $e;
                    }
                    foreach ($row as $e) {
                        $y[] = $e / $sum;
                    }
                }
                break;
        }
        if ($training) {
            $this->saved = ($this->kind === 'relu' || $this->kind === 'leaky_relu') ? $x : $y;
        }
        return [$y, $shape];
    }

    /** The last training output (softmax + cross-entropy skip this layer's backward). */
    public function lastOutput(): array
    {
        return $this->saved;
    }

    public function backward(array $dy): array
    {
        $s = $this->saved;
        if (count($s) !== count($dy)) {
            throw new NeuralNetException("{$this->kind}: backward() before forward(training: true)");
        }
        $dx = [];
        switch ($this->kind) {
            case 'relu':
                foreach ($dy as $i => $g) {
                    $dx[] = $s[$i] > 0.0 ? $g : 0.0;
                }
                break;
            case 'leaky_relu':
                $k = $this->slope;
                foreach ($dy as $i => $g) {
                    $dx[] = $s[$i] > 0.0 ? $g : $g * $k;
                }
                break;
            case 'sigmoid':
                foreach ($dy as $i => $g) {
                    $dx[] = $g * $s[$i] * (1.0 - $s[$i]);
                }
                break;
            case 'tanh':
                foreach ($dy as $i => $g) {
                    $dx[] = $g * (1.0 - $s[$i] * $s[$i]);
                }
                break;
            case 'linear':
                $dx = $dy;
                break;
            case 'softmax':
                // dx = y * (dy - sum(dy * y)) per row
                $c = $this->cols;
                $n = count($dy);
                for ($o = 0; $o < $n; $o += $c) {
                    $dot = 0.0;
                    for ($j = 0; $j < $c; $j++) {
                        $dot += $s[$o + $j] * $dy[$o + $j];
                    }
                    for ($j = 0; $j < $c; $j++) {
                        $dx[] = $s[$o + $j] * ($dy[$o + $j] - $dot);
                    }
                }
                break;
        }
        return $dx;
    }

    public function config(): array
    {
        return $this->kind === 'leaky_relu' ? ['negative_slope' => $this->slope] : [];
    }
}
