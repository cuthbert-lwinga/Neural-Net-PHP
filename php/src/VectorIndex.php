<?php

declare(strict_types=1);

namespace NeuralNetPHP;

use NeuralNetPHP\Tasks\Embeddings;

/**
 * A small semantic-search index: embed your texts once, save them to one file, search by meaning.
 * Brute force (every vector is compared), which is instant up to tens of thousands of items with the
 * turbo and fine for a few thousand in pure PHP. For millions, use a real vector database.
 *
 *   $index = NeuralNet::embeddings()->index();
 *   $index->add('faq-12', 'How do I reset my password?');
 *   $index->addMany(['faq-13' => 'Where is my invoice?', 'faq-14' => 'Can I get a refund?']);
 *   $index->save('faq.idx');
 *
 *   $index = VectorIndex::open('faq.idx', NeuralNet::embeddings());
 *   $index->search('forgot my login', 3);   // ['faq-12' => 0.71, ...]
 *
 * Use the same embeddings model for building and searching.
 */
final class VectorIndex
{
    private const MAGIC = 'NNVI';

    /** @var array<string, int> id => row */
    private array $rows = [];
    /** @var string[] row => id */
    private array $ids = [];
    /** @var float[][] row => vector */
    private array $vectors = [];
    /** @var array<int, mixed> row => your data (optional) */
    private array $payloads = [];

    public function __construct(private Embeddings $embeddings)
    {
    }

    /** Loads an index saved with save(). */
    public static function open(string $path, Embeddings $embeddings): self
    {
        $f = @fopen($path, 'rb');
        if ($f === false) {
            throw new NeuralNetException("vector index: can't open $path");
        }
        try {
            $head = fread($f, 12);
            if ($head === false || strlen($head) < 12 || substr($head, 0, 4) !== self::MAGIC) {
                throw new NeuralNetException("vector index: $path is not a Neural-Net-PHP index");
            }
            ['dim' => $dim, 'json' => $jsonLen] = unpack('Vdim/Vjson', $head, 4);
            $meta = json_decode((string) fread($f, $jsonLen), true);
            if (!is_array($meta) || !isset($meta['ids'])) {
                throw new NeuralNetException("vector index: $path is damaged");
            }
            $index = new self($embeddings);
            foreach ($meta['ids'] as $row => $id) {
                $bin = fread($f, 4 * $dim);
                if ($bin === false || strlen($bin) !== 4 * $dim) {
                    throw new NeuralNetException("vector index: $path is truncated");
                }
                $index->put((string) $id, array_values(unpack('g*', $bin)), $meta['payloads'][$row] ?? null);
            }
            return $index;
        } finally {
            fclose($f);
        }
    }

    /** Adds (or replaces) one item. $payload is anything JSON-able you want back from search(). */
    public function add(string $id, string $text, mixed $payload = null): void
    {
        $this->put($id, $this->embeddings->embed($text), $payload);
    }

    /**
     * Adds many items: id => text. Faster than add() in a loop (batches of 32).
     *
     * @param array<string|int, string> $items
     */
    public function addMany(array $items): void
    {
        foreach (array_chunk($items, 32, true) as $chunk) {
            $vecs = $this->embeddings->embed(array_values($chunk));
            $k = 0;
            foreach ($chunk as $id => $_) {
                $this->put((string) $id, $vecs[$k++], null);
            }
        }
    }

    /** Adds an item whose vector you already have (e.g. stored in your database). */
    public function put(string $id, array $vector, mixed $payload = null): void
    {
        if ($this->vectors && count($vector) !== count($this->vectors[0])) {
            throw new NeuralNetException('vector index: vector has ' . count($vector) . ' numbers, the index uses ' . count($this->vectors[0]));
        }
        $row = $this->rows[$id] ?? count($this->ids);
        $this->rows[$id] = $row;
        $this->ids[$row] = $id;
        $this->vectors[$row] = $vector;
        $this->payloads[$row] = $payload;
    }

    public function remove(string $id): void
    {
        if (!isset($this->rows[$id])) {
            return;
        }
        $row = $this->rows[$id];
        $last = count($this->ids) - 1;
        if ($row !== $last) {   // move the last row into the hole
            $this->ids[$row] = $this->ids[$last];
            $this->vectors[$row] = $this->vectors[$last];
            $this->payloads[$row] = $this->payloads[$last];
            $this->rows[$this->ids[$row]] = $row;
        }
        unset($this->ids[$last], $this->vectors[$last], $this->payloads[$last], $this->rows[$id]);
    }

    public function count(): int
    {
        return count($this->ids);
    }

    public function has(string $id): bool
    {
        return isset($this->rows[$id]);
    }

    /**
     * The items closest in meaning to the query.
     *
     * @param float $minScore drop results below this similarity
     * @return array<string, float> id => similarity, best first
     */
    public function search(string $query, int $top = 5, float $minScore = -1.0): array
    {
        return $this->searchVector($this->embeddings->embedQuery($query), $top, $minScore);
    }

    /**
     * Like search(), with each item's payload.
     *
     * @return array<int, array{id: string, score: float, payload: mixed}>
     */
    public function searchWithPayload(string $query, int $top = 5, float $minScore = -1.0): array
    {
        $out = [];
        foreach ($this->search($query, $top, $minScore) as $id => $score) {
            $out[] = ['id' => (string) $id, 'score' => $score, 'payload' => $this->payloads[$this->rows[(string) $id]]];
        }
        return $out;
    }

    /** @return array<string, float> */
    public function searchVector(array $q, int $top = 5, float $minScore = -1.0): array
    {
        $scores = [];
        foreach ($this->vectors as $row => $v) {
            $s = 0.0;
            foreach ($v as $i => $x) {
                $s += $x * $q[$i];
            }
            if ($s >= $minScore) {
                $scores[$row] = $s;
            }
        }
        arsort($scores);
        $out = [];
        foreach (array_slice($scores, 0, max(1, $top), true) as $row => $s) {
            $out[$this->ids[$row]] = round($s, 4);
        }
        return $out;
    }

    /** Saves to one file: a small header, the ids and payloads as JSON, then float32 vectors. */
    public function save(string $path): void
    {
        $dim = $this->vectors ? count($this->vectors[0]) : 0;
        $json = json_encode(['ids' => array_values($this->ids), 'payloads' => array_values($this->payloads)], JSON_UNESCAPED_UNICODE | JSON_THROW_ON_ERROR);
        $tmp = $path . '.tmp';
        $f = @fopen($tmp, 'wb');
        if ($f === false) {
            throw new NeuralNetException("vector index: can't write $path");
        }
        fwrite($f, self::MAGIC . pack('VV', $dim, strlen($json)) . $json);
        foreach ($this->vectors as $v) {
            fwrite($f, pack('g*', ...$v));
        }
        fclose($f);
        if (!@rename($tmp, $path)) {
            @unlink($tmp);
            throw new NeuralNetException("vector index: can't write $path");
        }
    }
}
