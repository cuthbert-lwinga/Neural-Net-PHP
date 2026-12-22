<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Is a photo usable? good, blurry, too_dark or overexposed (MobileNetV3-small).
 *
 *   NeuralNet::photoQuality()->check('upload.jpg');   // 'blurry'
 */
final class PhotoQuality
{
    public function __construct(private Model $model)
    {
    }

    public function check(mixed $image): string
    {
        return (string) array_key_first($this->model->classify($image, 1));
    }

    public function isGood(mixed $image): bool
    {
        return $this->check($image) === 'good';
    }

    /** @return array<string, float> */
    public function scores(mixed $image): array
    {
        return $this->model->classify($image, 4);
    }

    public function model(): Model
    {
        return $this->model;
    }
}
