<?php

declare(strict_types=1);

namespace NeuralNetPHP;

use NeuralNetPHP\Php\PhpBackend;

/**
 * Any .nnp model, yours or from the zoo, on the C++ turbo when it's available and pure PHP otherwise.
 *
 *   $m = Model::load('my_model.nnp');
 *   $m->predict([[0.1, 0.2], [0.3, 0.4]]);   // nested arrays in, nested arrays out
 */
final class Model
{
    private ?array $info = null;

    private function __construct(private Backend $backend)
    {
    }

    /** @param ?string $engine 'cpp', 'php', or null for NeuralNet::useEngine()'s choice */
    public static function load(string $path, ?string $engine = null): self
    {
        if (!is_file($path)) {
            throw new NeuralNetException("model file not found: $path");
        }
        $engine ??= NeuralNet::preferredEngine();
        if ($engine === 'cpp' || ($engine === 'auto' && Turbo::available())) {
            return new self(new TurboBackend($path));
        }
        return new self(new PhpBackend($path));
    }

    /** "cpp" (turbo) or "php" */
    public function engine(): string
    {
        return $this->backend->engine();
    }

    public function info(): array
    {
        return $this->info ??= $this->backend->info();
    }

    public function metadata(): array
    {
        return $this->info()['metadata'] ?? [];
    }

    /**
     * Runs the model on nested arrays (dimension 0 = batch) and returns nested arrays.
     *
     * @param array $input e.g. [[1.0, 2.0], [3.0, 4.0]] for 2 rows of 2 features
     */
    public function predict(array $input): array
    {
        $shape = [];
        $flat = self::flatten($input, $shape);
        $r = $this->backend->predict($flat, $shape);
        return self::nest($r['data'], $r['shape']);
    }

    /**
     * Flat values plus shape in, flat values plus shape out (no nesting, faster for big inputs).
     *
     * @param float[] $data
     * @param int[] $shape
     * @return array{data: float[], shape: int[]}
     */
    public function predictFlat(array $data, array $shape): array
    {
        return $this->backend->predict($data, $shape);
    }

    /**
     * Text models: one output row per text (a single string gives a single row).
     *
     * @param string|string[] $texts
     */
    public function text(string|array $texts): array
    {
        $single = is_string($texts);
        $r = $this->backend->text($single ? [$texts] : array_values($texts));
        $rows = self::nest($r['data'], $r['shape']);
        return $single ? $rows[0] : $rows;
    }

    /** @return int[] token ids */
    public function tokenize(string $text): array
    {
        return $this->backend->tokenize($text);
    }

    /**
     * Detectors.
     *
     * @param string|\GdImage $image file path, image bytes, or a GD image
     * @return Detection[]
     */
    public function detect(mixed $image, ?float $conf = null, ?float $iou = null): array
    {
        return array_map(
            static fn (array $d) => new Detection($d['label'], (float) $d['score'], $d['box'], $d['keypoints'] ?? []),
            $this->backend->detect($image, $conf ?? 0.0, $iou ?? 0.0)
        );
    }

    /**
     * Image classifiers.
     *
     * @return array<string, float> label => probability, best first
     */
    public function classify(mixed $image, int $top = 5): array
    {
        $out = [];
        foreach ($this->backend->classify($image, $top) as $c) {
            $out[$c['label']] = (float) $c['score'];
        }
        return $out;
    }

    /**
     * Text-line readers.
     *
     * @return array{text: string, confidence: float}
     */
    public function readText(mixed $image): array
    {
        return $this->backend->ocr($image);
    }

    /**
     * Text-line detectors: lines of printed text, top to bottom.
     * @return array<int, array{box: float[], score: float}>
     */
    public function textLines(mixed $image): array
    {
        return $this->backend->textLines($image);
    }

    /** @internal */
    public function backend(): Backend
    {
        return $this->backend;
    }

    /** @param int[] $shape filled in */
    private static function flatten(array $a, array &$shape): array
    {
        $shape = [];
        $probe = $a;
        while (is_array($probe)) {
            $shape[] = count($probe);
            $probe = $probe ? reset($probe) : null;
        }
        $flat = [];
        array_walk_recursive($a, static function ($v) use (&$flat): void {
            $flat[] = (float) $v;
        });
        if (count($flat) !== (int) array_product($shape)) {
            throw new NeuralNetException('predict: input rows have different lengths');
        }
        return $flat;
    }

    /**
     * @param float[] $data
     * @param int[] $shape
     */
    public static function nest(array $data, array $shape): array
    {
        if (count($shape) <= 1) {
            return $data;
        }
        $inner = intdiv(count($data), max(1, $shape[0]));
        $rest = array_slice($shape, 1);
        $out = [];
        for ($i = 0; $i < $shape[0]; $i++) {
            $out[] = self::nest(array_slice($data, $i * $inner, $inner), $rest);
        }
        return $out;
    }
}
