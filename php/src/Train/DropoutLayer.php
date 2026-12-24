<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/** Training: zeroes a `rate` share of values at random and scales the rest by 1/(1-rate). @internal */
final class DropoutLayer extends TrainLayer
{
    /** @var float[] */
    private array $mask = [];

    public function __construct(public float $rate)
    {
        if (!($rate >= 0.0 && $rate < 1.0)) {
            throw new NeuralNetException('dropout: rate must be in [0, 1)');
        }
    }

    public function type(): string
    {
        return 'dropout';
    }

    public function forward(array $x, array $shape, bool $training): array
    {
        if (!$training || $this->rate == 0.0) {
            $this->mask = [];
            return [$x, $shape];
        }
        $keep = 1.0 - $this->rate;
        $scale = 1.0 / $keep;
        $max = mt_getrandmax() + 1;
        $mask = [];
        $y = [];
        foreach ($x as $i => $v) {
            $m = (mt_rand() / $max) < $keep ? $scale : 0.0;
            $mask[] = $m;
            $y[] = $v * $m;
        }
        $this->mask = $mask;
        return [$y, $shape];
    }

    public function backward(array $dy): array
    {
        if (!$this->mask) {
            return $dy;
        }
        $m = $this->mask;
        foreach ($dy as $i => $g) {
            $dy[$i] = $g * $m[$i];
        }
        return $dy;
    }

    public function config(): array
    {
        return ['rate' => $this->rate];
    }
}
