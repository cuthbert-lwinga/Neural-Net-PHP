<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Detection;
use NeuralNetPHP\Model;
use NeuralNetPHP\NeuralNetException;
use NeuralNetPHP\Php\Image;

/**
 * Face detection with 6 landmarks (BlazeFace, front-camera / selfie distance), plus two everyday
 * uses: blurring faces for privacy and cropping thumbnails around faces.
 *
 *   $face = NeuralNet::faces()->detect('selfie.jpg')[0];
 *   $face->box;                    // [x1, y1, x2, y2]
 *   $face->landmarks['left_eye'];  // [x, y]
 *
 *   imagejpeg(NeuralNet::faces()->blur('selfie.jpg'), 'anonymous.jpg');
 *   imagejpeg(NeuralNet::faces()->smartCrop('profile.jpg', 200, 200), 'thumb.jpg');
 *
 * blur() and smartCrop() need the GD extension and return a GdImage.
 */
final class Faces
{
    public function __construct(private Model $model)
    {
    }

    /**
     * @param string|\GdImage $image file path, image bytes, or a GD image
     * @return Detection[] best first
     */
    public function detect(mixed $image, ?float $minScore = null): array
    {
        return $this->model->detect($image, $minScore);
    }

    public function count(mixed $image): int
    {
        return count($this->detect($image));
    }

    /**
     * A copy of the image with every face blurred (or pixelated). The original is not changed.
     *
     * @param string $style 'blur' or 'pixelate'
     * @param float $padding how much to grow each face box (0.25 = 25% on each side, covers hair and chin)
     */
    public function blur(mixed $image, string $style = 'blur', float $padding = 0.25, ?float $minScore = null): \GdImage
    {
        if (!in_array($style, ['blur', 'pixelate'], true)) {
            throw new NeuralNetException("faces: style must be 'blur' or 'pixelate', not \"$style\"");
        }
        $img = self::gd($image);
        $W = imagesx($img);
        $H = imagesy($img);
        foreach ($this->detect($image, $minScore) as $face) {
            [$x1, $y1, $x2, $y2] = $face->box;
            $px = ($x2 - $x1) * $padding;
            $py = ($y2 - $y1) * $padding;
            $x = (int) max(0, floor($x1 - $px));
            $y = (int) max(0, floor($y1 - $py));
            $w = (int) min($W, ceil($x2 + $px)) - $x;
            $h = (int) min($H, ceil($y2 + $py)) - $y;
            if ($w < 2 || $h < 2) {
                continue;
            }
            // Shrink the face region a lot, then scale it back up: pixelate keeps the hard blocks,
            // blur smooths them (resampling plus a few gaussian passes).
            $cell = max(1, intdiv(max($w, $h), $style === 'pixelate' ? 10 : 20));
            $sw = max(1, intdiv($w, $cell));
            $sh = max(1, intdiv($h, $cell));
            $small = imagecreatetruecolor($sw, $sh);
            imagecopyresampled($small, $img, 0, 0, $x, $y, $sw, $sh, $w, $h);
            if ($style === 'pixelate') {
                imagecopyresized($img, $small, $x, $y, 0, 0, $w, $h, $sw, $sh);
            } else {
                $big = imagecreatetruecolor($w, $h);
                imagecopyresampled($big, $small, 0, 0, 0, 0, $w, $h, $sw, $sh);
                // Passes scale with the face so big faces get as unreadable as small ones.
                for ($i = 0, $n = max(8, intdiv(max($w, $h), 12)); $i < $n; $i++) {
                    imagefilter($big, IMG_FILTER_GAUSSIAN_BLUR);
                }
                imagecopy($img, $big, $x, $y, 0, 0, $w, $h);
            }
        }
        return $img;
    }

    /**
     * A $width x $height thumbnail cropped around the faces (all of them if they fit), instead of the
     * dead centre. Without faces it crops the centre, nudged up a little (where subjects usually are).
     */
    public function smartCrop(mixed $image, int $width, int $height, ?float $minScore = null): \GdImage
    {
        if ($width < 1 || $height < 1) {
            throw new NeuralNetException('faces: crop size must be positive');
        }
        $img = self::gd($image);
        $W = imagesx($img);
        $H = imagesy($img);
        // Biggest crop with the target's shape that fits in the image.
        $scale = min($W / $width, $H / $height);
        $cw = max(1, (int) round($width * $scale));
        $ch = max(1, (int) round($height * $scale));

        $faces = $this->detect($image, $minScore);
        if ($faces) {
            $fx1 = min(array_map(static fn (Detection $f) => $f->box[0], $faces));
            $fy1 = min(array_map(static fn (Detection $f) => $f->box[1], $faces));
            $fx2 = max(array_map(static fn (Detection $f) => $f->box[2], $faces));
            $fy2 = max(array_map(static fn (Detection $f) => $f->box[3], $faces));
            $cx = ($fx1 + $fx2) / 2;
            // Centre a little below the faces' middle, so there's room for the chin and shoulders.
            $cy = ($fy1 + $fy2) / 2 + ($fy2 - $fy1) * 0.15;
        } else {
            $cx = $W / 2;
            $cy = $H * 0.42;
        }
        $x = (int) round(min(max($cx - $cw / 2, 0), $W - $cw));
        $y = (int) round(min(max($cy - $ch / 2, 0), $H - $ch));

        $out = imagecreatetruecolor($width, $height);
        imagecopyresampled($out, $img, 0, 0, $x, $y, $width, $height, $cw, $ch);
        return $out;
    }

    public function model(): Model
    {
        return $this->model;
    }

    /** A GD copy of the image (never the caller's own GdImage, so blur() leaves it untouched). */
    private static function gd(mixed $image): \GdImage
    {
        if (!extension_loaded('gd')) {
            throw new NeuralNetException('faces: blur() and smartCrop() need the GD extension');
        }
        if ($image instanceof \GdImage) {
            $copy = imagecreatetruecolor(imagesx($image), imagesy($image));
            imagecopy($copy, $image, 0, 0, 0, 0, imagesx($image), imagesy($image));
            return $copy;
        }
        if (!is_string($image) || $image === '') {
            throw new NeuralNetException('image: expected a file path, image bytes or a GdImage');
        }
        $gd = @imagecreatefromstring(Image::bytesOf($image));
        if ($gd === false) {
            throw new NeuralNetException("image: can't read the image (unsupported or damaged file)");
        }
        if (!imageistruecolor($gd)) {
            imagepalettetotruecolor($gd);
        }
        return $gd;
    }
}
