<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;
use NeuralNetPHP\Php\Tensor;

/** Trains in plain PHP: nothing to install, slower than the turbo. @internal */
final class PhpEngine implements Engine
{
    /** @var TrainLayer[] */
    private array $layers = [];
    private ?array $spec = null;
    private ?PhpOptimizer $optimizer = null;
    private ?Metric $metric = null;

    /**
     * @param array<int, array<string, mixed>> $entries the "layers" list of a .nnp header
     * @param array<string, Tensor> $tensors
     */
    public function __construct(array $entries, array $tensors)
    {
        foreach ($entries as $i => $e) {
            $this->layers[] = self::makeLayer($e, $tensors, (int) $i);
        }
    }

    public function name(): string
    {
        return 'php';
    }

    public function compile(array $spec): void
    {
        $this->spec = $spec;
        $this->optimizer = new PhpOptimizer($spec['optimizer']);
        $this->metric = $spec['accuracy'] !== null ? new Metric($spec['accuracy']) : null;
    }

    public function seed(int $seed): void
    {
        mt_srand($seed);
    }

    public function prepare(array $flat, array $shape): mixed
    {
        $rows = (int) $shape[0];
        $per = $rows > 0 ? intdiv(count($flat), $rows) : 0;
        return ['rows' => $rows > 0 ? array_chunk($flat, max(1, $per)) : [], 'shape' => $shape, 'per' => $per, 'flat' => $flat];
    }

    public function trainEpoch(mixed $x, mixed $y, ?array $order, int $batch): array
    {
        if ($this->spec === null) {
            throw new NeuralNetException('call compile() before train()');
        }
        $n = $x['shape'][0];
        if ($n !== $y['shape'][0]) {
            throw new NeuralNetException("X has $n rows but y has {$y['shape'][0]}");
        }
        if ($n === 0) {
            throw new NeuralNetException('no training rows');
        }
        if ($this->metric !== null && !$this->metric->ready()) {
            $this->metric->init($y['flat']);
        }
        $order ??= range(0, $n - 1);
        $batch = ($batch <= 0 || $batch > $n) ? $n : $batch;
        $loss = $this->spec['loss'];
        $softmaxCce = $loss === 'categorical_crossentropy' && end($this->layers) instanceof ActivationLayer && end($this->layers)->kind === 'softmax';
        $last = count($this->layers) - 1;

        $lossSum = 0.0;
        $seen = 0;
        $correct = 0;
        $counted = 0;
        for ($start = 0; $start < $n; $start += $batch) {
            $idx = array_slice($order, $start, $batch);
            $count = count($idx);
            [$bx, $bshape] = $this->gather($x, $idx);
            [$by] = $this->gather($y, $idx);
            [$out] = $this->run($bx, $bshape, true);
            if ($this->metric !== null) {
                [$c, $t] = $this->metric->count($out, $count, $by);
                $correct += $c;
                $counted += $t;
            }
            $grad = null;
            if ($softmaxCce) {
                $dataLoss = Losses::compute($loss, $out, $count, $by);
                $g = Losses::softmaxGradient($out, $count, $by);
                $from = $last - 1;
            } else {
                $dataLoss = Losses::compute($loss, $out, $count, $by, $grad, true);
                $g = $grad;
                $from = $last;
            }
            for ($i = $from; $i >= 0; $i--) {
                $g = $this->layers[$i]->backward($g);
            }
            $lossSum += $dataLoss * $count;
            $seen += $count;

            $opt = $this->optimizer;
            $opt->preUpdate();
            foreach ($this->layers as $i => $l) {
                if ($l instanceof DenseLayer) {
                    $opt->update("$i.weight", $l->weight, $l->dWeight);
                    $opt->update("$i.bias", $l->bias, $l->dBias);
                }
            }
            $opt->postUpdate();
        }
        return $this->metrics($lossSum / max(1, $seen), $counted ? $correct / $counted : null);
    }

    public function evaluate(mixed $x, mixed $y, int $batch): array
    {
        if ($this->spec === null) {
            throw new NeuralNetException('call compile() before evaluate()');
        }
        $n = $x['shape'][0];
        if ($n !== $y['shape'][0]) {
            throw new NeuralNetException('X and y have different row counts');
        }
        $batch = ($batch <= 0 || $batch > $n) ? $n : $batch;
        $lossSum = 0.0;
        $correct = 0;
        $counted = 0;
        for ($start = 0; $start < $n; $start += $batch) {
            $idx = range($start, min($n, $start + $batch) - 1);
            [$bx, $bshape] = $this->gather($x, $idx);
            [$by] = $this->gather($y, $idx);
            [$out] = $this->run($bx, $bshape, false);
            $lossSum += Losses::compute($this->spec['loss'], $out, count($idx), $by) * count($idx);
            if ($this->metric !== null) {
                if (!$this->metric->ready()) {
                    $this->metric->init($y['flat']);
                }
                [$c, $t] = $this->metric->count($out, count($idx), $by);
                $correct += $c;
                $counted += $t;
            }
        }
        return $this->metrics($n ? $lossSum / $n : 0.0, $counted ? $correct / $counted : null);
    }

    public function predict(array $flat, array $shape): array
    {
        [$y, $s] = $this->run(array_map('floatval', $flat), $shape, false);
        return ['data' => $y, 'shape' => $s];
    }

    public function export(): array
    {
        $entries = [];
        $tensors = [];
        foreach ($this->layers as $i => $l) {
            $e = ['type' => $l->type()] + $l->config();
            if ($l instanceof DenseLayer) {
                $e['weight'] = "layer$i.weight";
                $e['bias'] = "layer$i.bias";
                $tensors["layer$i.weight"] = new Tensor([$l->in, $l->out], $l->weight);
                $tensors["layer$i.bias"] = new Tensor([$l->out], $l->bias);
            }
            $entries[] = $e;
        }
        return ['layers' => $entries, 'tensors' => $tensors];
    }

    /** @return array{0: float[], 1: int[]} */
    private function run(array $x, array $shape, bool $training): array
    {
        foreach ($this->layers as $i => $l) {
            try {
                [$x, $shape] = $l->forward($x, $shape, $training);
            } catch (NeuralNetException $e) {
                throw new NeuralNetException("layer $i ({$l->type()}): " . $e->getMessage());
            }
        }
        return [$x, $shape];
    }

    /** @return array{0: float[], 1: int[]} */
    private function gather(array $set, array $idx): array
    {
        $shape = $set['shape'];
        $shape[0] = count($idx);
        if (count($idx) === $set['shape'][0] && $idx === range(0, count($idx) - 1)) {
            return [$set['flat'], $shape];
        }
        $rows = $set['rows'];
        $parts = [];
        foreach ($idx as $r) {
            $parts[] = $rows[$r];
        }
        return [$parts ? array_merge(...$parts) : [], $shape];
    }

    private function metrics(float $dataLoss, ?float $accuracy): array
    {
        $reg = 0.0;
        foreach ($this->layers as $l) {
            $reg += $l->regularizationLoss();
        }
        return ['loss' => $dataLoss + $reg, 'data_loss' => $dataLoss, 'regularization_loss' => $reg, 'accuracy' => $accuracy];
    }

    /** @param array<string, Tensor> $tensors */
    public static function makeLayer(array $e, array $tensors, int $i): TrainLayer
    {
        $type = (string) ($e['type'] ?? '');
        if (isset($e['inputs']) && $e['inputs'] !== [$i - 1]) {
            throw new NeuralNetException("layer $i ($type) reads other layers (a graph model): training those isn't supported yet");
        }
        switch ($type) {
            case 'dense':
                $w = $tensors[$e['weight'] ?? ''] ?? throw new NeuralNetException("layer $i (dense) has no weight tensor");
                $b = $tensors[$e['bias'] ?? ''] ?? throw new NeuralNetException("layer $i (dense) has no bias tensor");
                if (count($w->shape) !== 2) {
                    throw new NeuralNetException("layer $i (dense): weight must be 2-D [in, out]");
                }
                $reg = [];
                foreach (['weight_l1', 'weight_l2', 'bias_l1', 'bias_l2'] as $k) {
                    if (isset($e[$k])) {
                        $reg[$k] = (float) $e[$k];
                    }
                }
                return new DenseLayer($w->shape[0], $w->shape[1], $w->data, $b->data, $reg);
            case 'relu':
            case 'sigmoid':
            case 'tanh':
            case 'linear':
            case 'softmax':
                return new ActivationLayer($type);
            case 'leaky_relu':
                return new ActivationLayer('leaky_relu', (float) ($e['negative_slope'] ?? 0.01));
            case 'dropout':
                return new DropoutLayer((float) ($e['rate'] ?? 0.0));
            case 'flatten':
                return new FlattenLayer((int) ($e['start_dim'] ?? 1), (int) ($e['end_dim'] ?? -1));
            default:
                throw new NeuralNetException("layer $i ($type) can't be trained yet (dense, activations, dropout and flatten can); it still runs with Model::load()");
        }
    }
}
