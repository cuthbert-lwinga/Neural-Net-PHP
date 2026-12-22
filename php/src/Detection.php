<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/** One thing a detector found, in the original image's pixels. */
final class Detection
{
    /** @var array<string, float[]> same as $keypoints (faces call them landmarks) */
    public readonly array $landmarks;

    /**
     * @param float[] $box [x1, y1, x2, y2]
     * @param array<string, float[]> $keypoints name => [x, y], e.g. 'left_eye' => [244.6, 108.6]
     */
    public function __construct(
        public readonly string $label,
        public readonly float $score,
        public readonly array $box,
        public readonly array $keypoints = [],
    ) {
        $this->landmarks = $keypoints;
    }

    public function width(): float
    {
        return $this->box[2] - $this->box[0];
    }

    public function height(): float
    {
        return $this->box[3] - $this->box[1];
    }

    public function toArray(): array
    {
        return ['label' => $this->label, 'score' => $this->score, 'box' => $this->box, 'keypoints' => $this->keypoints];
    }
}
