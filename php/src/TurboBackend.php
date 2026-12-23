<?php

declare(strict_types=1);

namespace NeuralNetPHP;

use NeuralNetPHP\Php\Image;

/** A model loaded into the C++ turbo through FFI. */
final class TurboBackend implements Backend
{
    private \FFI $ffi;
    private ?\FFI\CData $model;

    public function __construct(string $path)
    {
        $ffi = Turbo::ffi();
        if ($ffi === null) {
            throw new NeuralNetException('turbo is off: ' . Turbo::reason());
        }
        $this->ffi = $ffi;
        $m = $ffi->nn_load($path);
        if ($m === null) {
            throw new NeuralNetException((string) $ffi->nn_last_error());
        }
        $this->model = $m;
    }

    public function __destruct()
    {
        if ($this->model !== null) {
            $this->ffi->nn_free($this->model);
            $this->model = null;
        }
    }

    public function engine(): string
    {
        return 'cpp';
    }

    public function info(): array
    {
        return $this->json($this->ffi->nn_info($this->model));
    }

    public function predict(array $data, array $shape): array
    {
        $n = count($data);
        $nd = count($shape);
        if ($nd < 1 || $nd > 8 || array_product($shape) !== $n) {
            throw new NeuralNetException("predict: $n values don't fill shape [" . implode(', ', $shape) . ']');
        }
        $in = $this->ffi->new('float[' . max(1, $n) . ']');
        if ($n > 0) {
            $bin = pack('g*', ...array_values($data));
            \FFI::memcpy($in, $bin, strlen($bin));
        }
        $s = $this->ffi->new("int64_t[$nd]");
        foreach (array_values($shape) as $k => $d) {
            $s[$k] = (int) $d;
        }
        $outShape = $this->ffi->new('int64_t[8]');
        $outNd = $this->ffi->new('int');
        $p = $this->ffi->nn_predict($this->model, $in, $s, $nd, $outShape, \FFI::addr($outNd));
        return $this->tensor($p, $outShape, $outNd);
    }

    public function text(array $texts): array
    {
        $count = count($texts);
        if ($count < 1) {
            throw new NeuralNetException('text: need at least one text');
        }
        $lengths = $this->ffi->new("int64_t[$count]");
        $buf = '';
        foreach (array_values($texts) as $k => $t) {
            $t = (string) $t;
            $lengths[$k] = strlen($t);
            $buf .= $t;
        }
        $outShape = $this->ffi->new('int64_t[8]');
        $outNd = $this->ffi->new('int');
        $p = $this->ffi->nn_text($this->model, $buf, $lengths, $count, $outShape, \FFI::addr($outNd));
        return $this->tensor($p, $outShape, $outNd);
    }

    public function tokenize(string $text): array
    {
        return $this->json($this->ffi->nn_tokenize($this->model, $text, strlen($text)));
    }

    public function detect(mixed $image, float $conf, float $iou): array
    {
        $bytes = self::imageBytes($image);
        $out = $this->json($this->ffi->nn_detect($this->model, $bytes, strlen($bytes), $conf, $iou));
        foreach ($out as &$d) {   // tidy float noise from the C++ JSON
            $d['score'] = round($d['score'], 4);
            $d['box'] = array_map(static fn ($v) => round($v, 1), $d['box']);
            foreach ($d['keypoints'] ?? [] as $k => $pt) {
                $d['keypoints'][$k] = array_map(static fn ($v) => round($v, 1), $pt);
            }
        }
        return $out;
    }

    public function classify(mixed $image, int $topK): array
    {
        $bytes = self::imageBytes($image);
        $out = $this->json($this->ffi->nn_classify($this->model, $bytes, strlen($bytes), $topK));
        foreach ($out as &$c) {
            $c['score'] = round($c['score'], 4);
        }
        return $out;
    }

    public function ocr(mixed $image): array
    {
        $bytes = self::imageBytes($image);
        $r = $this->json($this->ffi->nn_ocr($this->model, $bytes, strlen($bytes)));
        return ['text' => (string) $r['text'], 'confidence' => round($r['confidence'], 4)];
    }

    public function textLines(mixed $image): array
    {
        $bytes = self::imageBytes($image);
        $out = $this->json($this->ffi->nn_text_lines($this->model, $bytes, strlen($bytes)));
        foreach ($out as &$l) {
            $l['box'] = array_map(static fn ($v) => round($v, 1), $l['box']);
            $l['score'] = round($l['score'], 4);
        }
        return $out;
    }

    /** Encoded image bytes for the C++ decoder (file path, bytes, a GdImage or an Image, saved as PNG). */
    private static function imageBytes(mixed $image): string
    {
        if ($image instanceof Image) {
            return Image::toPng($image);
        }
        if ($image instanceof \GdImage) {
            ob_start();
            imagepng($image);
            return (string) ob_get_clean();
        }
        if (!is_string($image) || $image === '') {
            throw new NeuralNetException('image: expected a file path, image bytes or a GdImage');
        }
        return Image::bytesOf($image);
    }

    private function json(?string $text): array
    {
        if ($text === null) {
            throw new NeuralNetException((string) $this->ffi->nn_last_error());
        }
        return json_decode($text, true, 512, JSON_THROW_ON_ERROR);
    }

    /** @return array{data: float[], shape: int[]} */
    private function tensor(?\FFI\CData $p, \FFI\CData $outShape, \FFI\CData $outNd): array
    {
        if ($p === null) {
            throw new NeuralNetException((string) $this->ffi->nn_last_error());
        }
        $shape = [];
        for ($k = 0; $k < $outNd->cdata; $k++) {
            $shape[] = $outShape[$k];
        }
        $n = (int) array_product($shape);
        $data = $n > 0 ? array_values(unpack('g*', \FFI::string($this->ffi->cast('char*', $p), 4 * $n))) : [];
        return ['data' => $data, 'shape' => $shape];
    }
}
