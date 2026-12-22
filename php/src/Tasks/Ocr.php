<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Reads one line of printed text from a cropped image (labels, price tags, receipts lines).
 *
 *   NeuralNet::ocr()->read('label.png');   // 'Protein 12.5g'
 */
final class Ocr
{
    public function __construct(private Model $model)
    {
    }

    public function read(mixed $image): string
    {
        return $this->model->readText($image)['text'];
    }

    /** @return array{text: string, confidence: float} */
    public function readWithConfidence(mixed $image): array
    {
        return $this->model->readText($image);
    }

    public function model(): Model
    {
        return $this->model;
    }
}
