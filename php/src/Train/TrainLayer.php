<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

/**
 * A layer of the pure-PHP trainer. Values are flat, row-major float lists plus a shape (dimension 0 =
 * rows), the same layout the C++ library uses, so both engines run the same maths in the same order.
 *
 * @internal
 */
abstract class TrainLayer
{
    /** Type id in .nnp files: "dense", "relu", ... */
    abstract public function type(): string;

    /**
     * @param float[] $x
     * @param int[] $shape
     * @return array{0: float[], 1: int[]} output values and shape
     */
    abstract public function forward(array $x, array $shape, bool $training): array;

    /**
     * Given dL/dy for the last forward(training: true), returns dL/dx and fills parameter gradients.
     *
     * @param float[] $dy
     * @return float[]
     */
    abstract public function backward(array $dy): array;

    /** @return int[] output shape for an input shape (dimension 0 may be -1) */
    public function outputShape(array $shape): array
    {
        return $shape;
    }

    /** @return array<string, mixed> settings saved in the file (not the weights) */
    public function config(): array
    {
        return [];
    }

    /** Names of trainable tensors: ["weight", "bias"] for dense, [] for the rest. */
    public function paramNames(): array
    {
        return [];
    }

    public function regularizationLoss(): float
    {
        return 0.0;
    }
}
