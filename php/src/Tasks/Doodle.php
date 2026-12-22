<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Guesses what a sketch is (40 things: apple, cat, house, pizza...). Dark lines on a light background.
 *
 *   NeuralNet::doodle()->guess('drawing.png');   // ['apple' => 0.9, 'eye' => 0.01, 'cake' => 0.01]
 */
final class Doodle
{
    public function __construct(private Model $model)
    {
    }

    /** @return array<string, float> */
    public function guess(mixed $image, int $top = 3): array
    {
        return $this->model->classify($image, $top);
    }

    public function best(mixed $image): string
    {
        return (string) array_key_first($this->model->classify($image, 1));
    }

    /** @return string[] */
    public function labels(): array
    {
        return $this->model->metadata()['classify']['labels'];
    }

    public function model(): Model
    {
        return $this->model;
    }
}
