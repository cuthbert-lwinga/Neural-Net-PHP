<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

/** N-dimensional float tensor: a shape plus a flat, row-major, 0-indexed list of values. */
final class Tensor
{
    /**
     * @param int[] $shape
     * @param float[] $data
     */
    public function __construct(public array $shape, public array $data)
    {
    }

    public function size(): int
    {
        return count($this->data);
    }

    public function dim(int $i): int
    {
        return $this->shape[$i < 0 ? count($this->shape) + $i : $i];
    }

    /** @param int[] $shape */
    public function reshaped(array $shape): self
    {
        return new self($shape, $this->data);
    }
}
