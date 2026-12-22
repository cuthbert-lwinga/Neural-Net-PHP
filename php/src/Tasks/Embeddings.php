<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;

/**
 * Sentence embeddings for semantic search, "find similar" and duplicate detection.
 * Vectors are unit length, so cosine similarity is a plain dot product.
 *
 *   $e = NeuralNet::embeddings();                              // all-MiniLM-L6-v2 (or 'bge' for BGE small)
 *   $e->similarity('grilled chicken', 'chicken, grilled');      // 0.98
 *   $e->search('high protein breakfast', $listOfFoods, 3);      // ['greek yogurt' => 0.61, ...]
 */
final class Embeddings
{
    public function __construct(private Model $model)
    {
    }

    /**
     * @param string|string[] $text
     * @return float[]|float[][] one 384-number vector per text
     */
    public function embed(string|array $text): array
    {
        if (is_array($text) && count($text) > 32) {   // long lists: batches, so padding stays short
            $out = [];
            foreach (array_chunk(array_values($text), 32) as $chunk) {
                foreach ($this->model->text($chunk) as $v) {
                    $out[] = $v;
                }
            }
            return $out;
        }
        return $this->model->text($text);
    }

    /** Embeds a search query (adds the model's query prefix, which BGE wants for short queries). */
    public function embedQuery(string $query): array
    {
        return $this->model->text(($this->model->metadata()['query_prefix'] ?? '') . $query);
    }

    /** Cosine similarity of two texts, -1..1 (about 0.5+ means related for MiniLM). */
    public function similarity(string $a, string $b): float
    {
        [$va, $vb] = $this->model->text([$a, $b]);
        return round(self::dot($va, $vb), 4);
    }

    /**
     * The candidates most similar to the query.
     *
     * @param string[] $candidates
     * @return array<string, float> candidate => similarity, best first
     */
    public function search(string $query, array $candidates, int $top = 5): array
    {
        if (!$candidates) {
            return [];
        }
        $q = $this->embedQuery($query);
        $vecs = $this->model->text(array_values($candidates));
        $scores = [];
        foreach (array_values($candidates) as $i => $c) {
            $scores[(string) $c] = round(self::dot($q, $vecs[$i]), 4);
        }
        arsort($scores);
        return array_slice($scores, 0, max(1, $top), true);
    }

    /**
     * Pairs of texts that mean (nearly) the same thing: repeated questions, copy-paste spam, duplicate
     * listings. Compares every pair, so keep it to a few thousand texts per call.
     *
     * @param string[] $texts
     * @param float $threshold 0.9 = near-identical wording; 0.8 = same meaning, different words (MiniLM)
     * @return array<int, array{0: int|string, 1: int|string, 2: float}> [key a, key b, similarity], most similar first
     */
    public function duplicates(array $texts, float $threshold = 0.9): array
    {
        $keys = array_keys($texts);
        $vecs = [];
        foreach (array_chunk(array_values($texts), 32) as $chunk) {
            foreach ($this->model->text($chunk) as $v) {
                $vecs[] = $v;
            }
        }
        $pairs = [];
        $n = count($vecs);
        for ($i = 0; $i < $n; $i++) {
            for ($j = $i + 1; $j < $n; $j++) {
                $s = self::dot($vecs[$i], $vecs[$j]);
                if ($s >= $threshold) {
                    $pairs[] = [$keys[$i], $keys[$j], round($s, 4)];
                }
            }
        }
        usort($pairs, static fn ($a, $b) => $b[2] <=> $a[2]);
        return $pairs;
    }

    /** An empty semantic-search index using this model (see VectorIndex). */
    public function index(): \NeuralNetPHP\VectorIndex
    {
        return new \NeuralNetPHP\VectorIndex($this);
    }

    /** Dot product (= cosine similarity for these unit vectors). */
    public static function dot(array $a, array $b): float
    {
        $s = 0.0;
        foreach ($a as $i => $v) {
            $s += $v * $b[$i];
        }
        return $s;
    }

    public function model(): Model
    {
        return $this->model;
    }
}
