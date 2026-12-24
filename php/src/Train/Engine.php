<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\Php\Tensor;

/**
 * Where a Network trains: pure PHP or the C++ turbo. Both start from the same layer list and weights
 * (a .nnp header's "layers" plus its tensors) and run the same maths.
 *
 * @internal
 */
interface Engine
{
    /** "php" or "cpp" */
    public function name(): string;

    /** @param array{loss: string, optimizer: array, accuracy: ?string} $spec resets optimizer state */
    public function compile(array $spec): void;

    /** Seeds the random numbers dropout uses. */
    public function seed(int $seed): void;

    /**
     * Converts a dataset once, before the epochs.
     *
     * @param float[] $flat
     * @param int[] $shape dimension 0 = rows
     */
    public function prepare(array $flat, array $shape): mixed;

    /**
     * One epoch over the rows in the given order (null = in order), batch rows per step (0 = all).
     *
     * @return array{loss: float, data_loss: float, regularization_loss: float, accuracy: ?float}
     */
    public function trainEpoch(mixed $x, mixed $y, ?array $order, int $batch): array;

    /** @return array{loss: float, data_loss: float, regularization_loss: float, accuracy: ?float} */
    public function evaluate(mixed $x, mixed $y, int $batch): array;

    /** @return array{data: float[], shape: int[]} */
    public function predict(array $flat, array $shape): array;

    /** @return array{layers: array<int, array<string, mixed>>, tensors: array<string, Tensor>} the current weights, as a file would hold them */
    public function export(): array;
}
