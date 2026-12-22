<?php

declare(strict_types=1);

namespace NeuralNetPHP\Trees;

use NeuralNetPHP\NeuralNetException;

/**
 * Runs a LightGBM model in plain PHP: the text file `booster.save_model('model.txt')` writes
 * (also what most ".lgb" files are). Gives the same numbers as LightGBM's own predict().
 *
 *   $m = LightGbm::load('model.txt');
 *   $m->predict(['age' => 41, 'income' => 52000, ...]);    // features by name
 *   $m->predict([41, 52000, ...]);                         // or in training order
 *   $m->predictMany($rows);                                // many rows
 *
 * Covers regression, binary (probability), multiclass (probabilities), ranking (lambdarank, scores)
 * and random-forest mode; numerical and categorical splits; missing values (null or NAN).
 * No training: train in Python, run here.
 */
final class LightGbm
{
    /** @var string[] */
    private array $featureNames = [];
    /** @var array<string, int> */
    private array $featureIndex = [];
    private int $numClass = 1;
    private int $treesPerIteration = 1;
    private string $objective = 'regression';
    private float $sigmoid = 1.0;
    private bool $averageOutput = false;

    /**
     * Each tree, flattened: per internal node [feature, threshold, decisionType, left, right], leaves
     * as values; children < 0 are leaves (~child). Categorical nodes keep their bitset.
     *
     * @var array<int, array{f: int[], t: float[], d: int[], l: int[], r: int[], v: float[], cat: array<int, int[]>}>
     */
    private array $trees = [];

    private function __construct()
    {
    }

    public static function load(string $path): self
    {
        $text = @file_get_contents($path);
        if ($text === false) {
            throw new NeuralNetException("lightgbm: can't read $path");
        }
        return self::fromString($text);
    }

    public static function fromString(string $text): self
    {
        $m = new self();
        $blocks = preg_split('/\n\s*\n/', str_replace("\r\n", "\n", $text));
        $header = self::keyValues($blocks[0] ?? '');
        if (($header[''] ?? null) !== 'tree' && !isset($header['version'])) {
            throw new NeuralNetException('lightgbm: not a LightGBM text model (save it with booster.save_model("model.txt"))');
        }
        $m->numClass = (int) ($header['num_class'] ?? 1);
        $m->treesPerIteration = (int) ($header['num_tree_per_iteration'] ?? 1);
        $m->featureNames = isset($header['feature_names']) ? explode(' ', $header['feature_names']) : [];
        $m->featureIndex = array_flip($m->featureNames);
        $m->averageOutput = array_key_exists('average_output', $header);
        $obj = explode(' ', $header['objective'] ?? 'regression');
        $m->objective = $obj[0];
        foreach ($obj as $o) {
            if (str_starts_with($o, 'sigmoid:')) {
                $m->sigmoid = (float) substr($o, 8);
            }
        }
        foreach ($blocks as $block) {
            if (!str_starts_with(ltrim($block), 'Tree=')) {
                continue;
            }
            $m->trees[] = self::parseTree(self::keyValues($block));
        }
        if (!$m->trees) {
            throw new NeuralNetException('lightgbm: the model has no trees');
        }
        return $m;
    }

    /**
     * Prediction for one row: a float (regression, binary probability, ranking score) or, for
     * multiclass, an array of class probabilities.
     *
     * @param array<string, float|int|null>|array<int, float|int|null> $features by name or in training order
     */
    public function predict(array $features): float|array
    {
        $raw = $this->raw($this->row($features));
        return $this->transform($raw);
    }

    /**
     * @param array<int, array> $rows
     * @return array<int, float|array>
     */
    public function predictMany(array $rows): array
    {
        $out = [];
        foreach ($rows as $k => $r) {
            $out[$k] = $this->predict($r);
        }
        return $out;
    }

    /**
     * The raw score (sum of the trees) before the sigmoid / softmax: one value per class.
     *
     * @return float[]
     */
    public function predictRaw(array $features): array
    {
        return $this->raw($this->row($features));
    }

    /** @return string[] */
    public function featureNames(): array
    {
        return $this->featureNames;
    }

    public function objective(): string
    {
        return $this->objective;
    }

    public function numTrees(): int
    {
        return count($this->trees);
    }

    /** @return float[] */
    private function raw(array $x): array
    {
        $k = $this->treesPerIteration;
        $sum = array_fill(0, $k, 0.0);
        foreach ($this->trees as $i => $tree) {
            $sum[$i % $k] += self::leaf($tree, $x);
        }
        if ($this->averageOutput) {
            $iters = intdiv(count($this->trees), $k);
            foreach ($sum as $c => $v) {
                $sum[$c] = $v / max(1, $iters);
            }
        }
        return $sum;
    }

    private function transform(array $raw): float|array
    {
        switch ($this->objective) {
            case 'binary':
            case 'cross_entropy':
            case 'xentropy':
                return 1.0 / (1.0 + exp(-$this->sigmoid * $raw[0]));
            case 'multiclass':
            case 'softmax':
                $mx = max($raw);
                $e = array_map(static fn ($v) => exp($v - $mx), $raw);
                $s = array_sum($e);
                return array_map(static fn ($v) => $v / $s, $e);
            case 'multiclassova':
            case 'multiclass_ova':
            case 'ova':
            case 'ovr':
                return array_map(fn ($v) => 1.0 / (1.0 + exp(-$this->sigmoid * $v)), $raw);
            case 'poisson':
            case 'gamma':
            case 'tweedie':
                return exp($raw[0]);
            default:   // regression, lambdarank, rank_xendcg, huber, quantile, ...
                return count($raw) === 1 ? $raw[0] : $raw;
        }
    }

    /** Features (by name or position) -> a 0-indexed row; missing = NAN. */
    private function row(array $features): array
    {
        if (array_is_list($features)) {
            return array_map(static fn ($v) => $v === null ? NAN : (float) $v, $features);
        }
        $x = array_fill(0, count($this->featureNames), NAN);
        foreach ($features as $name => $v) {
            if (!isset($this->featureIndex[$name])) {
                throw new NeuralNetException("lightgbm: unknown feature \"$name\"");
            }
            $x[$this->featureIndex[$name]] = $v === null ? NAN : (float) $v;
        }
        return $x;
    }

    /** Walks one tree, with LightGBM's exact missing-value and categorical rules. */
    private static function leaf(array $t, array $x): float
    {
        if (!$t['f']) {
            return $t['v'][0];   // a tree with a single leaf
        }
        $node = 0;
        $f = $t['f'];
        $th = $t['t'];
        $dt = $t['d'];
        $l = $t['l'];
        $r = $t['r'];
        while ($node >= 0) {
            $v = $x[$f[$node]] ?? NAN;
            $d = $dt[$node];
            $missing = ($d >> 2) & 3;   // 0 none, 1 zero, 2 NaN
            if ($d & 1) {   // categorical: NaN and negative categories always go right (as LightGBM does)
                $iv = is_nan($v) ? -1 : (int) $v;
                $go = $iv >= 0 && self::inBitset($t['cat'][$node], $iv);
                $node = $go ? $l[$node] : $r[$node];
                continue;
            }
            if (is_nan($v) && $missing !== 2) {
                $v = 0.0;
            }
            if (($missing === 1 && abs($v) <= 1e-35) || ($missing === 2 && is_nan($v))) {
                $node = ($d & 2) ? $l[$node] : $r[$node];
            } else {
                $node = $v <= $th[$node] ? $l[$node] : $r[$node];
            }
        }
        return $t['v'][~$node];
    }

    /** @param int[] $bits 32-bit words */
    private static function inBitset(array $bits, int $pos): bool
    {
        $w = $pos >> 5;
        return $w < count($bits) && (($bits[$w] >> ($pos & 31)) & 1) === 1;
    }

    private static function parseTree(array $kv): array
    {
        $ints = static fn (string $k) => isset($kv[$k]) && $kv[$k] !== '' ? array_map('intval', explode(' ', $kv[$k])) : [];
        $floats = static fn (string $k) => isset($kv[$k]) && $kv[$k] !== '' ? array_map([self::class, 'num'], explode(' ', $kv[$k])) : [];
        $leaves = (int) ($kv['num_leaves'] ?? 1);
        $tree = ['f' => [], 't' => [], 'd' => [], 'l' => [], 'r' => [], 'v' => $floats('leaf_value'), 'cat' => []];
        if ($leaves <= 1) {
            return $tree;
        }
        $tree['f'] = $ints('split_feature');
        $tree['t'] = $floats('threshold');
        $tree['d'] = $ints('decision_type');
        $tree['l'] = $ints('left_child');
        $tree['r'] = $ints('right_child');
        if ((int) ($kv['num_cat'] ?? 0) > 0) {
            $bounds = $ints('cat_boundaries');
            $words = array_map(static fn ($w) => (int) $w & 0xFFFFFFFF, $floats('cat_threshold'));
            foreach ($tree['d'] as $node => $d) {
                if ($d & 1) {
                    $ci = (int) $tree['t'][$node];
                    $tree['cat'][$node] = array_slice($words, $bounds[$ci], $bounds[$ci + 1] - $bounds[$ci]);
                }
            }
        }
        return $tree;
    }

    /** A number as LightGBM writes it, including inf / -inf / nan (which floatval() turns into 0). */
    private static function num(string $v): float
    {
        return match (strtolower($v)) {
            'inf', '+inf', 'infinity' => INF,
            '-inf', '-infinity' => -INF,
            'nan', '-nan' => NAN,
            default => (float) $v,
        };
    }

    /** "key=value" lines -> array; the bare first line ("tree") is stored under '', bare flags as keys. */
    private static function keyValues(string $block): array
    {
        $out = [];
        foreach (explode("\n", trim($block)) as $line) {
            $p = strpos($line, '=');
            if ($p === false) {
                $out[''] ??= trim($line);
                $out[trim($line)] = '';   // flags such as average_output
                continue;
            }
            $out[substr($line, 0, $p)] = substr($line, $p + 1);
        }
        return $out;
    }
}
