<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

use NeuralNetPHP\Model;
use NeuralNetPHP\NeuralNetException;

/**
 * Walking, stairs up/down, sitting, standing or lying, from 2.56 s of phone motion
 * (128 samples at 50 Hz of 9 channels: body_acc x/y/z, body_gyro x/y/z, total_acc x/y/z; phone on the waist).
 *
 *   NeuralNet::activity()->predict($window);   // 'walking', 'sitting', 'laying'...
 */
final class Activity
{
    public function __construct(private Model $model)
    {
    }

    /** @param array $window 128 samples of 9 numbers, or 9 channels of 128 numbers */
    public function predict(array $window): string
    {
        return (string) array_key_first($this->scores($window));
    }

    /** @return array<string, float> activity => probability, most likely first */
    public function scores(array $window): array
    {
        $md = $this->model->metadata();
        $C = count($md['channels']);
        $window = array_values($window);
        if (count($window) !== $C && isset($window[0]) && is_array($window[0]) && count($window[0]) === $C) {
            $window = array_map(null, ...$window);   // [time][channel] -> [channel][time]
            if ($C === 1) {
                $window = [$window];
            }
        }
        if (count($window) !== $C) {
            throw new NeuralNetException("activity: expected $C channels (" . implode(', ', $md['channels']) . ')');
        }
        $p = $this->model->predict([$window])[0];
        $scores = array_combine($md['labels'], array_map(static fn ($v) => round((float) $v, 4), $p));
        arsort($scores);
        return $scores;
    }

    public function model(): Model
    {
        return $this->model;
    }
}
