<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Spam detection for short messages (trained on English SMS: it knows prize/claim/call-this-number spam best).
 *
 *   NeuralNet::spam()->isSpam('WINNER! You have won a 1000 cash prize. Call 09061701461 to claim now');   // true
 */
final class Spam
{
    public function __construct(private Model $model)
    {
    }

    /**
     * Spam probability, 0..1.
     *
     * @param string|string[] $text
     * @return float|float[]
     */
    public function score(string|array $text): float|array
    {
        $rows = $this->model->text(is_string($text) ? [$text] : $text);
        $spam = array_map(static fn (array $r) => round((float) $r[1], 4), $rows);
        return is_string($text) ? $spam[0] : $spam;
    }

    public function isSpam(string $text, float $threshold = 0.5): bool
    {
        return $this->score($text) >= $threshold;
    }

    public function model(): Model
    {
        return $this->model;
    }
}
