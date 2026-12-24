<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/** Merges dimensions start..end into one, like torch.flatten; the default gives [rows, everything]. @internal */
final class FlattenLayer extends TrainLayer
{
    public function __construct(public int $startDim = 1, public int $endDim = -1)
    {
    }

    public function type(): string
    {
        return 'flatten';
    }

    public function outputShape(array $shape): array
    {
        $r = count($shape);
        if ($r <= 1) {
            return $shape;
        }
        $s = $this->startDim < 0 ? $this->startDim + $r : $this->startDim;
        $e = $this->endDim < 0 ? $this->endDim + $r : $this->endDim;
        if ($s < 1 || $e >= $r || $s > $e) {
            throw new NeuralNetException("flatten: dims {$this->startDim}..{$this->endDim} don't fit a {$r}-D input (the rows, dim 0, can't be merged)");
        }
        $out = [];
        $merged = 1;
        foreach ($shape as $i => $d) {
            if ($i < $s || $i > $e) {
                $out[] = $d;
                continue;
            }
            $merged = ($merged < 0 || $d < 0) ? -1 : $merged * $d;
            if ($i === $e) {
                $out[] = $merged;
            }
        }
        return $out;
    }

    public function forward(array $x, array $shape, bool $training): array
    {
        return [$x, $this->outputShape($shape)];
    }

    public function backward(array $dy): array
    {
        return $dy;
    }

    public function config(): array
    {
        $c = [];
        if ($this->startDim !== 1) {
            $c['start_dim'] = $this->startDim;
        }
        if ($this->endDim !== -1) {
            $c['end_dim'] = $this->endDim;
        }
        return $c;
    }
}
