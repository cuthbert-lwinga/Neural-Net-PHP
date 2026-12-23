<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/**
 * One loaded model on one engine. Both engines (pure PHP, C++ turbo) return the same shapes,
 * so the classes on top never care which one runs.
 *
 * Images are a file path, encoded file bytes or a GdImage.
 */
interface Backend
{
    /** "php" or "cpp" */
    public function engine(): string;

    /** @return array{input_shape: int[], metadata: array, tokenizer: ?string, layers: int, parameters: ?int} */
    public function info(): array;

    /**
     * @param float[] $data flat, row-major
     * @param int[] $shape dimension 0 = batch
     * @return array{data: float[], shape: int[]}
     */
    public function predict(array $data, array $shape): array;

    /**
     * Text models: tokenizes with the model's own tokenizer and runs it.
     *
     * @param string[] $texts
     * @return array{data: float[], shape: int[]}
     */
    public function text(array $texts): array;

    /** @return int[] */
    public function tokenize(string $text): array;

    /**
     * Detectors. conf / iou <= 0 keep the model's settings.
     *
     * @return array<int, array{label: string, score: float, box: float[], keypoints?: array<string, float[]>}>
     */
    public function detect(mixed $image, float $conf, float $iou): array;

    /** @return array<int, array{label: string, score: float}> best first */
    public function classify(mixed $image, int $topK): array;

    /** @return array{text: string, confidence: float} */
    public function ocr(mixed $image): array;

    /**
     * Text-line detectors: lines of printed text, top to bottom.
     * @return array<int, array{box: float[], score: float}>
     */
    public function textLines(mixed $image): array;
}
