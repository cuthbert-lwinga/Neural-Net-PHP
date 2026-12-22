<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Detection;
use NeuralNetPHP\Model;

/**
 * Face detection with 6 landmarks (BlazeFace, front-camera / selfie distance).
 *
 *   $face = NeuralNet::faces()->detect('selfie.jpg')[0];
 *   $face->box;                    // [x1, y1, x2, y2]
 *   $face->landmarks['left_eye'];  // [x, y]
 */
final class Faces
{
    public function __construct(private Model $model)
    {
    }

    /**
     * @param string|\GdImage $image file path, image bytes, or a GD image
     * @return Detection[] best first
     */
    public function detect(mixed $image, ?float $minScore = null): array
    {
        return $this->model->detect($image, $minScore);
    }

    public function count(mixed $image): int
    {
        return count($this->detect($image));
    }

    public function model(): Model
    {
        return $this->model;
    }
}
