<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;
use NeuralNetPHP\NeuralNetException;
use NeuralNetPHP\Php\Image;

/**
 * Reads printed text. read() takes a crop of one line; readPage() finds the lines first
 * (text-line detector) and reads each one.
 *
 *   NeuralNet::ocr()->read('label.png');        // 'Protein 12.5g'
 *   NeuralNet::ocr()->text('receipt.jpg');      // "TOTAL 43.99\nVISA ****1234\n..."
 *   NeuralNet::ocr()->readPage('receipt.jpg');  // [['text' => 'TOTAL', 'box' => [x1, y1, x2, y2], ...], ...]
 */
final class Ocr
{
    /** @param (\Closure(): Model)|null $lines loads the text-line detector when a page is read */
    public function __construct(private Model $model, private ?\Closure $lines = null)
    {
    }

    public function read(mixed $image): string
    {
        return $this->model->readText($image)['text'];
    }

    /** @return array{text: string, confidence: float} */
    public function readWithConfidence(mixed $image): array
    {
        return $this->model->readText($image);
    }

    /**
     * Every line of text in a page, photo or screenshot, top to bottom. Pieces of one row (a
     * receipt's item and its price) come as separate entries; text() joins them.
     *
     * @return array<int, array{text: string, confidence: float, box: float[], score: float}>
     */
    public function readPage(mixed $image, float $minConfidence = 0.0): array
    {
        $found = $this->detector()->textLines($image);
        if (!$found) {
            return [];
        }
        $source = self::source($image);
        $out = [];
        foreach ($found as $l) {
            [$x1, $y1, $x2, $y2] = $l['box'];
            $pad = 0.12 * ($y2 - $y1);   // the reader was trained on lines with a little margin
            $r = $this->model->readText(self::crop($source, $x1 - $pad, $y1 - $pad, $x2 + $pad, $y2 + $pad));
            if ($r['text'] === '' || $r['confidence'] < $minConfidence) {
                continue;
            }
            $out[] = ['text' => $r['text'], 'confidence' => $r['confidence'], 'box' => $l['box'], 'score' => $l['score']];
        }
        return $out;
    }

    /** All text on the page: pieces on the same row joined by spaces, rows by newlines. */
    public function text(mixed $image, float $minConfidence = 0.3): string
    {
        return implode("\n", array_map(
            static fn (array $row) => implode(' ', array_column($row, 'text')),
            self::rows($this->readPage($image, $minConfidence))
        ));
    }

    /** The text-line boxes alone (no reading). @return array<int, array{box: float[], score: float}> */
    public function findLines(mixed $image): array
    {
        return $this->detector()->textLines($image);
    }

    /**
     * Groups line pieces into rows (vertical centres within half a line height), each row left to right.
     *
     * @param array<int, array{box: float[]}> $lines
     * @return array<int, array<int, array>>
     */
    public static function rows(array $lines): array
    {
        usort($lines, static fn ($a, $b) => ($a['box'][1] + $a['box'][3]) <=> ($b['box'][1] + $b['box'][3]));
        $rows = [];
        $centre = null;
        $height = 0.0;
        foreach ($lines as $l) {
            $c = ($l['box'][1] + $l['box'][3]) / 2;
            $h = $l['box'][3] - $l['box'][1];
            if ($rows && abs($c - $centre) <= 0.5 * min($h, $height)) {
                $rows[count($rows) - 1][] = $l;
                continue;
            }
            $rows[] = [$l];
            $centre = $c;
            $height = $h;
        }
        foreach ($rows as &$row) {
            usort($row, static fn ($a, $b) => $a['box'][0] <=> $b['box'][0]);
        }
        return $rows;
    }

    public function model(): Model
    {
        return $this->model;
    }

    private function detector(): Model
    {
        if ($this->lines === null) {
            throw new NeuralNetException('ocr: no text-line detector set (use NeuralNet::ocr())');
        }
        return ($this->lines)();
    }

    /** Decode once: a GdImage when GD is installed (cheap crops), else the pure-PHP Image. */
    private static function source(mixed $image): \GdImage|Image
    {
        if ($image instanceof \GdImage || $image instanceof Image) {
            return $image;
        }
        if (extension_loaded('gd') && is_string($image)) {
            $gd = @imagecreatefromstring(Image::bytesOf($image));
            if ($gd !== false) {
                return $gd;
            }
        }
        return Image::load($image);
    }

    private static function crop(\GdImage|Image $src, float $x1, float $y1, float $x2, float $y2): \GdImage|Image
    {
        if ($src instanceof Image) {
            return Image::crop($src, $x1, $y1, $x2, $y2);
        }
        $w = imagesx($src);
        $h = imagesy($src);
        $a = max(0, min($w - 1, (int) floor($x1)));
        $b = max(0, min($h - 1, (int) floor($y1)));
        $c = max($a + 1, min($w, (int) ceil($x2)));
        $d = max($b + 1, min($h, (int) ceil($y2)));
        $out = imagecreatetruecolor($c - $a, $d - $b);
        imagecopy($out, $src, 0, 0, $a, $b, $c - $a, $d - $b);
        return $out;
    }
}
