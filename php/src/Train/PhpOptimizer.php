<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;

/** SGD (+momentum), Adagrad, RMSprop, Adam and AdamW: the C++ formulas, in PHP. @internal */
final class PhpOptimizer
{
    public float $learningRate;
    public float $currentLearningRate;
    public int $iterations = 0;
    /** @var array<string, array{0: float[], 1: float[]}> per-parameter state */
    private array $slots = [];

    /** @param array<string, mixed> $c optimizer settings (Optimizer::adam() etc.) */
    public function __construct(private array $c)
    {
        $type = $c['type'] ?? 'adam';
        if (!in_array($type, ['sgd', 'adagrad', 'rmsprop', 'adam', 'adamw'], true)) {
            throw new NeuralNetException("unknown optimizer \"$type\"");
        }
        $this->c['type'] = $type;
        $this->learningRate = (float) ($c['learning_rate'] ?? (in_array($type, ['sgd', 'adagrad'], true) ? 1.0 : 0.001));
        if (!($this->learningRate > 0.0) || (float) ($c['decay'] ?? 0.0) < 0.0) {
            throw new NeuralNetException('optimizer: learning_rate must be > 0 and decay >= 0');
        }
        $this->currentLearningRate = $this->learningRate;
    }

    public function preUpdate(): void
    {
        $decay = (float) ($this->c['decay'] ?? 0.0);
        if ($decay != 0.0) {
            $this->currentLearningRate = $this->learningRate / (1.0 + $decay * $this->iterations);
        }
    }

    public function postUpdate(): void
    {
        $this->iterations++;
    }

    /**
     * @param float[] $value updated in place
     * @param float[] $grad
     */
    public function update(string $key, array &$value, array $grad): void
    {
        $lr = $this->currentLearningRate;
        $n = count($value);
        if (count($grad) !== $n) {
            throw new NeuralNetException("optimizer: parameter \"$key\" has no matching gradient");
        }
        if (!isset($this->slots[$key]) || count($this->slots[$key][0]) !== $n) {
            $this->slots[$key] = [array_fill(0, $n, 0.0), array_fill(0, $n, 0.0)];
        }
        [$a, $b] = $this->slots[$key];
        $eps = (float) ($this->c['epsilon'] ?? 1e-7);
        switch ($this->c['type']) {
            case 'sgd':
                $mom = (float) ($this->c['momentum'] ?? 0.0);
                if ($mom != 0.0) {
                    foreach ($grad as $i => $g) {
                        $a[$i] = $mom * $a[$i] - $lr * $g;
                        $value[$i] += $a[$i];
                    }
                } else {
                    foreach ($grad as $i => $g) {
                        $value[$i] -= $lr * $g;
                    }
                }
                break;
            case 'adagrad':
                foreach ($grad as $i => $g) {
                    $a[$i] += $g * $g;
                    $value[$i] -= $lr * $g / (sqrt($a[$i]) + $eps);
                }
                break;
            case 'rmsprop':
                $rho = (float) ($this->c['rho'] ?? 0.9);
                foreach ($grad as $i => $g) {
                    $a[$i] = $rho * $a[$i] + (1.0 - $rho) * $g * $g;
                    $value[$i] -= $lr * $g / (sqrt($a[$i]) + $eps);
                }
                break;
            default: // adam, adamw
                $b1 = (float) ($this->c['beta_1'] ?? 0.9);
                $b2 = (float) ($this->c['beta_2'] ?? 0.999);
                $wd = (float) ($this->c['weight_decay'] ?? ($this->c['type'] === 'adamw' ? 0.01 : 0.0));
                $t = $this->iterations + 1;
                $mc = 1.0 / (1.0 - $b1 ** $t);
                $vc = 1.0 / (1.0 - $b2 ** $t);
                $shrink = 1.0 - $lr * $wd;
                foreach ($grad as $i => $g) {
                    if ($wd > 0.0) {
                        $value[$i] *= $shrink;
                    }
                    $a[$i] = $b1 * $a[$i] + (1.0 - $b1) * $g;
                    $b[$i] = $b2 * $b[$i] + (1.0 - $b2) * $g * $g;
                    $value[$i] -= $lr * ($a[$i] * $mc) / (sqrt($b[$i] * $vc) + $eps);
                }
        }
        $this->slots[$key] = [$a, $b];
    }
}
