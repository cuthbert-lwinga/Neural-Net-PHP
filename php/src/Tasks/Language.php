<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Which language a text is in (32 languages).
 *
 *   NeuralNet::language()->detect('Wo ist der Bahnhof?');   // 'German'
 *   NeuralNet::language()->code('Wo ist der Bahnhof?');     // 'deu' (ISO 639-3)
 */
final class Language
{
    public function __construct(private Model $model)
    {
    }

    public function detect(string $text): string
    {
        return (string) array_key_first($this->scores($text, 1));
    }

    /** ISO 639-3 code of the most likely language. */
    public function code(string $text): string
    {
        $md = $this->model->metadata();
        $p = $this->model->text($text);
        return (string) $md['codes'][array_search(max($p), $p, true)];
    }

    /** @return array<string, float> language => probability, most likely first */
    public function scores(string $text, int $top = 5): array
    {
        $labels = $this->model->metadata()['labels'];
        $scores = array_combine($labels, array_map(static fn ($v) => round((float) $v, 4), $this->model->text($text)));
        arsort($scores);
        return array_slice($scores, 0, max(1, $top), true);
    }

    /** @return string[] */
    public function languages(): array
    {
        return $this->model->metadata()['labels'];
    }

    public function model(): Model
    {
        return $this->model;
    }
}
