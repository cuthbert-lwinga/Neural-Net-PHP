<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Toxic comment detection (Detoxify "original", English).
 *
 *   NeuralNet::toxicity()->check('you are an idiot');   // ['toxicity' => 0.99, 'insult' => 0.96, ...]
 *   NeuralNet::toxicity()->isToxic($comment);          // true / false
 */
final class Toxicity
{
    public function __construct(private Model $model)
    {
    }

    /**
     * Probabilities for toxicity, severe_toxicity, obscene, threat, insult, identity_attack.
     *
     * @param string|string[] $text one text, or a list (then one result per text)
     */
    public function check(string|array $text): array
    {
        $labels = $this->model->metadata()['labels'];
        $rows = $this->model->text(is_string($text) ? [$text] : $text);
        $out = array_map(static fn (array $r) => array_combine($labels, array_map(static fn ($v) => round((float) $v, 4), $r)), $rows);
        return is_string($text) ? $out[0] : $out;
    }

    /** True when the toxicity probability is at least $threshold. */
    public function isToxic(string $text, float $threshold = 0.5): bool
    {
        return $this->check($text)['toxicity'] >= $threshold;
    }

    public function model(): Model
    {
        return $this->model;
    }
}
