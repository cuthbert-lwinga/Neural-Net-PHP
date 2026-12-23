<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\Backend;
use NeuralNetPHP\NeuralNetException;

/** The pure-PHP engine: runs anywhere PHP 8.1+ runs, nothing to install. */
final class PhpBackend implements Backend
{
    private Graph $graph;
    private ?Tokenizer $tokenizer = null;
    private array $header;

    public function __construct(string $path)
    {
        $file = NnpFile::open($path);
        $this->graph = new Graph($file);
        $this->header = $file->header;
        if (isset($file->header['tokenizer'])) {
            $this->tokenizer = new Tokenizer($file->header['tokenizer']);
        }
    }

    public function engine(): string
    {
        return 'php';
    }

    public function info(): array
    {
        return [
            'input_shape' => array_map('intval', $this->header['input_shape'] ?? []),
            'metadata' => $this->header['metadata'] ?? [],
            'tokenizer' => isset($this->header['tokenizer']) ? (string) ($this->header['tokenizer']['type'] ?? 'wordpiece') : null,
            'layers' => count($this->header['layers'] ?? []),
            'parameters' => null,
        ];
    }

    public function predict(array $data, array $shape): array
    {
        if (array_product($shape) !== count($data)) {
            throw new NeuralNetException('predict: ' . count($data) . ' values don\'t fill shape [' . implode(', ', $shape) . ']');
        }
        $y = $this->graph->forward(new Tensor(array_map('intval', $shape), array_map('floatval', array_values($data))));
        return ['data' => $y->data, 'shape' => $y->shape];
    }

    public function text(array $texts): array
    {
        $y = $this->graph->forward($this->tokenizerOrFail()->encodeBatch($texts));
        return ['data' => $y->data, 'shape' => $y->shape];
    }

    public function tokenize(string $text): array
    {
        return $this->tokenizerOrFail()->encode($text);
    }

    public function detect(mixed $image, float $conf, float $iou): array
    {
        $cfg = $this->section('detection');
        $img = Image::load($image);
        [$x, $place] = Image::preprocess($img, $cfg['preprocess']);
        $k = (int) ($cfg['keypoints'] ?? 0);
        $dets = Image::decodeDetections(
            $this->graph->forward($x),
            $conf > 0 ? $conf : (float) ($cfg['conf'] ?? 0.3),
            $iou > 0 ? $iou : (float) ($cfg['iou'] ?? 0.5),
            (int) ($cfg['max_det'] ?? 300),
            $k
        );
        $labels = $cfg['labels'] ?? [];
        $names = $cfg['keypoint_names'] ?? [];
        $clip = static fn (float $v, int $hi) => max(0.0, min((float) $hi, $v));
        $out = [];
        foreach ($dets as $d) {
            $o = [
                'label' => (string) ($labels[$d['cls']] ?? $d['cls']),
                'score' => round($d['score'], 4),
                'box' => [
                    round($clip($d['x1'] / $place['sx'], $img->width), 1), round($clip($d['y1'] / $place['sy'], $img->height), 1),
                    round($clip($d['x2'] / $place['sx'], $img->width), 1), round($clip($d['y2'] / $place['sy'], $img->height), 1),
                ],
            ];
            if ($d['kp']) {
                $kp = [];
                for ($i = 0; $i + 1 < count($d['kp']); $i += 2) {
                    $kp[(string) ($names[intdiv($i, 2)] ?? intdiv($i, 2))] = [round($d['kp'][$i] / $place['sx'], 1), round($d['kp'][$i + 1] / $place['sy'], 1)];
                }
                $o['keypoints'] = $kp;
            }
            $out[] = $o;
        }
        return $out;
    }

    public function classify(mixed $image, int $topK): array
    {
        $cfg = $this->section('classify');
        [$x] = Image::preprocess(Image::load($image), $cfg['preprocess']);
        $y = $this->graph->forward($x)->data;
        $labels = $cfg['labels'] ?? [];
        $order = array_keys($y);
        usort($order, static fn ($i, $j) => [$y[$j], $i] <=> [$y[$i], $j]);
        $out = [];
        foreach (array_slice($order, 0, max(1, $topK)) as $i) {
            $out[] = ['label' => (string) ($labels[$i] ?? $i), 'score' => round($y[$i], 4)];
        }
        return $out;
    }

    public function ocr(mixed $image): array
    {
        $s = $this->section('ocr');
        $y = $this->graph->forward(Image::ocrPreprocess(Image::load($image), $s));
        if (count($y->shape) !== 3 || $y->shape[0] !== 1) {
            throw new NeuralNetException('ocr: model output must be [1, steps, classes]');
        }
        $r = Image::ctcDecode($y->data, $y->shape[1], $y->shape[2], $s['charset']);
        return ['text' => $r['text'], 'confidence' => round($r['confidence'], 4)];
    }

    public function textLines(mixed $image): array
    {
        $cfg = $this->section('textlines');
        $img = Image::load($image);
        [$x, $place] = Image::preprocess($img, $cfg['preprocess']);
        $y = $this->graph->forward($x);
        if (count($y->shape) !== 4 || $y->shape[0] !== 1 || $y->shape[1] !== 1) {
            throw new NeuralNetException('text lines: model output must be [1, 1, h, w]');
        }
        $lines = Image::decodeTextLines($y->data, $y->shape[2], $y->shape[3], $cfg, $place['sx'], $place['sy'], $img->width, $img->height);
        foreach ($lines as &$l) {
            $l['box'] = array_map(static fn ($v) => round($v, 1), $l['box']);
            $l['score'] = round($l['score'], 4);
        }
        return $lines;
    }

    private function section(string $key): array
    {
        return $this->header['metadata'][$key] ?? throw new NeuralNetException("this model has no \"$key\" settings (wrong kind of model)");
    }

    private function tokenizerOrFail(): Tokenizer
    {
        return $this->tokenizer ?? throw new NeuralNetException('model has no tokenizer (not a text model)');
    }
}
