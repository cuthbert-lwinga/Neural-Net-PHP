<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\NeuralNetException;

/**
 * Sorts texts into your own categories without training anything: each tag is described in a few
 * words, and a text gets the tag whose description is closest in meaning (sentence embeddings).
 *
 *   $t = NeuralNet::tagger([
 *       'billing' => 'a question about payment, charges, invoices or my credit card',
 *       'bug'     => 'the app is broken, crashes, shows an error or does not work',
 *   ]);
 *   $t->tag('app keeps closing when I open the camera');
 *   // ['tag' => 'bug', 'score' => 0.48, 'runner_up' => 'billing', 'margin' => 0.35, 'unsure' => false]
 *
 * Descriptions matter: "payment, charges, invoices" works better than just "billing". Scores are
 * similarities, not probabilities. 'unsure' is true when the top two are close or the best one is
 * weak ("hello" fits no tag): send those to a human, or give both tags.
 */
final class Tagger
{
    /** @var string[] */
    private array $names;
    /** @var float[][] */
    private array $vectors;

    /**
     * @param array<string, string>|string[] $labels tag => description, or a plain list of tags (used as their own description)
     * @param float $minMargin a gap between the best two tags smaller than this counts as unsure
     * @param float $minScore a best score below this counts as unsure (the text fits no tag well)
     */
    public function __construct(private Embeddings $embeddings, array $labels, private float $minMargin = 0.05, private float $minScore = 0.2)
    {
        if (count($labels) < 2) {
            throw new NeuralNetException('tagger: give at least 2 tags');
        }
        $this->names = array_map('strval', array_is_list($labels) ? $labels : array_keys($labels));
        $this->vectors = $embeddings->embed(array_map('strval', array_values($labels)));
    }

    /**
     * The best tag for a text.
     *
     * @return array{tag: string, score: float, runner_up: string, margin: float, unsure: bool}
     */
    public function tag(string $text): array
    {
        return $this->result($this->rank($this->embeddings->embedQuery($text)));
    }

    /**
     * Tags for many texts at once (faster than calling tag() in a loop).
     *
     * @param string[] $texts
     * @return array<int, array{tag: string, score: float, runner_up: string, margin: float, unsure: bool}>
     */
    public function tagMany(array $texts): array
    {
        $out = [];
        foreach (array_chunk(array_values($texts), 32) as $chunk) {
            foreach ($this->embeddings->embed($chunk) as $v) {
                $out[] = $this->result($this->rank($v));
            }
        }
        return $out;
    }

    /**
     * Every tag with its score, best first.
     *
     * @return array<string, float>
     */
    public function scores(string $text): array
    {
        return array_map(static fn ($s) => round($s, 4), $this->rank($this->embeddings->embedQuery($text)));
    }

    /** @return string[] */
    public function tags(): array
    {
        return $this->names;
    }

    /** @return array<string, float> */
    private function rank(array $v): array
    {
        $scores = [];
        foreach ($this->vectors as $i => $lv) {
            $scores[$this->names[$i]] = Embeddings::dot($v, $lv);
        }
        arsort($scores);
        return $scores;
    }

    private function result(array $scores): array
    {
        $names = array_keys($scores);
        $vals = array_values($scores);
        $margin = $vals[0] - $vals[1];
        return [
            'tag' => $names[0],
            'score' => round($vals[0], 4),
            'runner_up' => $names[1],
            'margin' => round($margin, 4),
            'unsure' => $margin < $this->minMargin || $vals[0] < $this->minScore,
        ];
    }
}
