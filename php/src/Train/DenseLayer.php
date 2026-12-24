<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/**
 * Fully connected: y = x . W + b on the last dimension. W is [in, out] row-major, like the C++ layer
 * and PyTorch's Linear (transposed). Optional L1/L2 penalties on weights and biases.
 *
 * @internal
 */
final class DenseLayer extends TrainLayer
{
    /** @var float[] */
    public array $dWeight = [];
    /** @var float[] */
    public array $dBias = [];
    /** @var float[] */
    private array $x = [];

    /**
     * @param float[] $weight in * out values
     * @param float[] $bias out values
     * @param array{weight_l1?: float, weight_l2?: float, bias_l1?: float, bias_l2?: float} $reg
     */
    public function __construct(public int $in, public int $out, public array $weight, public array $bias, public array $reg = [])
    {
        if ($in <= 0 || $out <= 0 || count($weight) !== $in * $out || count($bias) !== $out) {
            throw new NeuralNetException("dense: weights don't match [$in, $out]");
        }
        $this->weight = array_values(array_map('floatval', $weight));
        $this->bias = array_values(array_map('floatval', $bias));
    }

    /** Glorot-uniform weights and zero biases, like the C++ layer (from PHP's mt_rand, seedable with mt_srand). */
    public static function create(int $in, int $out, array $reg = []): self
    {
        if ($in <= 0 || $out <= 0) {
            throw new NeuralNetException('dense: sizes must be positive');
        }
        $limit = sqrt(6.0 / ($in + $out));
        $max = mt_getrandmax() + 1;
        $w = [];
        for ($i = 0, $n = $in * $out; $i < $n; $i++) {
            $w[] = (mt_rand() / $max * 2.0 - 1.0) * $limit;
        }
        return new self($in, $out, $w, array_fill(0, $out, 0.0), $reg);
    }

    public function type(): string
    {
        return 'dense';
    }

    public function outputShape(array $shape): array
    {
        if (count($shape) < 2 || end($shape) !== $this->in) {
            throw new NeuralNetException("dense: expects {$this->in} features in the last dimension, input is [" . implode(', ', $shape) . ']');
        }
        $shape[count($shape) - 1] = $this->out;
        return $shape;
    }

    public function forward(array $x, array $shape, bool $training): array
    {
        $outShape = $this->outputShape($shape);
        $in = $this->in;
        $outF = $this->out;
        $w = $this->weight;
        $b = $this->bias;
        $n = count($x);
        $y = [];
        for ($r = 0; $r < $n; $r += $in) {
            $acc = $b;
            for ($i = 0; $i < $in; $i++) {
                $xi = $x[$r + $i];
                if ($xi == 0.0) {
                    continue;
                }
                $off = $i * $outF;
                for ($j = 0; $j < $outF; $j++) {
                    $acc[$j] += $xi * $w[$off + $j];
                }
            }
            foreach ($acc as $v) {
                $y[] = $v;
            }
        }
        $this->x = $training ? $x : [];
        return [$y, $outShape];
    }

    public function backward(array $dy): array
    {
        $in = $this->in;
        $outF = $this->out;
        $x = $this->x;
        $rows = intdiv(count($x), $in);
        if ($rows === 0 || count($dy) !== $rows * $outF) {
            throw new NeuralNetException('dense: backward() before forward(training: true), or the gradient has the wrong shape');
        }
        $w = $this->weight;
        $dW = array_fill(0, $in * $outF, 0.0);
        $db = array_fill(0, $outF, 0.0);
        $dx = [];
        for ($r = 0; $r < $rows; $r++) {
            $g = array_slice($dy, $r * $outF, $outF);
            foreach ($g as $j => $gj) {
                $db[$j] += $gj;
            }
            $xo = $r * $in;
            for ($i = 0; $i < $in; $i++) {
                $xi = $x[$xo + $i];
                $off = $i * $outF;
                $s = 0.0;
                if ($xi == 0.0) {
                    for ($j = 0; $j < $outF; $j++) {
                        $s += $g[$j] * $w[$off + $j];
                    }
                } else {
                    for ($j = 0; $j < $outF; $j++) {
                        $gj = $g[$j];
                        $s += $gj * $w[$off + $j];
                        $dW[$off + $j] += $xi * $gj;
                    }
                }
                $dx[] = $s;
            }
        }
        $r = $this->reg;
        if (($l1 = (float) ($r['weight_l1'] ?? 0.0)) > 0.0) {
            foreach ($w as $k => $v) {
                $dW[$k] += $v >= 0.0 ? $l1 : -$l1;
            }
        }
        if (($l2 = (float) ($r['weight_l2'] ?? 0.0)) > 0.0) {
            foreach ($w as $k => $v) {
                $dW[$k] += 2.0 * $l2 * $v;
            }
        }
        if (($l1 = (float) ($r['bias_l1'] ?? 0.0)) > 0.0) {
            foreach ($this->bias as $k => $v) {
                $db[$k] += $v >= 0.0 ? $l1 : -$l1;
            }
        }
        if (($l2 = (float) ($r['bias_l2'] ?? 0.0)) > 0.0) {
            foreach ($this->bias as $k => $v) {
                $db[$k] += 2.0 * $l2 * $v;
            }
        }
        $this->dWeight = $dW;
        $this->dBias = $db;
        return $dx;
    }

    public function paramNames(): array
    {
        return ['weight', 'bias'];
    }

    public function regularizationLoss(): float
    {
        $r = $this->reg;
        $loss = 0.0;
        if (($l1 = (float) ($r['weight_l1'] ?? 0.0)) > 0.0) {
            $loss += $l1 * array_sum(array_map('abs', $this->weight));
        }
        if (($l2 = (float) ($r['weight_l2'] ?? 0.0)) > 0.0) {
            $s = 0.0;
            foreach ($this->weight as $v) {
                $s += $v * $v;
            }
            $loss += $l2 * $s;
        }
        if (($l1 = (float) ($r['bias_l1'] ?? 0.0)) > 0.0) {
            $loss += $l1 * array_sum(array_map('abs', $this->bias));
        }
        if (($l2 = (float) ($r['bias_l2'] ?? 0.0)) > 0.0) {
            $s = 0.0;
            foreach ($this->bias as $v) {
                $s += $v * $v;
            }
            $loss += $l2 * $s;
        }
        return $loss;
    }

    public function config(): array
    {
        $c = ['in_features' => $this->in, 'out_features' => $this->out];
        foreach (['weight_l1', 'weight_l2', 'bias_l1', 'bias_l2'] as $k) {
            if ((float) ($this->reg[$k] ?? 0.0) > 0.0) {
                $c[$k] = (float) $this->reg[$k];
            }
        }
        return $c;
    }
}
