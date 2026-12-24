<?php

declare(strict_types=1);

namespace NeuralNetPHP;

use NeuralNetPHP\Php\NnpFile;
use NeuralNetPHP\Php\Tensor;
use NeuralNetPHP\Train\DenseLayer;
use NeuralNetPHP\Train\Engine;
use NeuralNetPHP\Train\Losses;
use NeuralNetPHP\Train\PhpEngine;
use NeuralNetPHP\Train\TurboEngine;

/**
 * A neural network you define and train in PHP. Trains on the C++ turbo when it's available and in
 * plain PHP otherwise (same maths, same files), then saves a .nnp file that Model::load(), the C++
 * library and Network::load() all read.
 *
 *   $net = Network::sequential([
 *       Layer::dense(64, 'relu'),
 *       Layer::dense(3, 'softmax'),
 *   ]);
 *   $net->compile('categorical_crossentropy', Optimizer::adam(0.005));
 *   $net->train($X, $y, epochs: 20, batchSize: 32, validation: [$Xval, $yval]);
 *   $net->predict([[0.1, 0.7]]);       // [[0.02, 0.95, 0.03]]
 *   $net->save('spiral.nnp');
 *
 * Trains dense networks today: dense, relu, leaky_relu, sigmoid, tanh, softmax, linear, dropout, flatten.
 */
final class Network
{
    /** @var Layer[] layers still to build (until the input size is known) */
    private array $pending = [];
    private ?Engine $engine = null;
    private ?array $compiled = null;
    /** @var int[] [-1, features...] once built */
    private array $inputShape = [];
    private int $parameters = 0;
    private array $metadata = [];

    private function __construct(private ?int $seed, private ?string $engineChoice)
    {
    }

    /**
     * A chain of layers, each reading the one before it.
     *
     * @param Layer[] $layers
     * @param ?int[] $inputShape features per row, e.g. [2] or [28, 28]; optional, worked out from the first data otherwise
     * @param ?int $seed repeatable starting weights, shuffles and dropout
     * @param ?string $engine 'cpp', 'php', or null for NeuralNet::useEngine()'s choice
     */
    public static function sequential(array $layers, ?array $inputShape = null, ?int $seed = null, ?string $engine = null): self
    {
        if (!$layers) {
            throw new NeuralNetException('a network needs at least one layer');
        }
        foreach ($layers as $i => $l) {
            if (!$l instanceof Layer) {
                throw new NeuralNetException("layer $i is not a Layer (use Layer::dense(...) and friends)");
            }
        }
        self::checkEngine($engine);
        $net = new self($seed, $engine);
        $net->pending = array_values($layers);
        if ($inputShape !== null) {
            $net->build(array_merge([-1], array_map('intval', $inputShape)));
        }
        return $net;
    }

    /**
     * A saved network, to keep training it or to use it. It comes back compiled with the loss and
     * optimizer it was trained with (the optimizer's running state starts fresh).
     */
    public static function load(string $path, ?string $engine = null): self
    {
        self::checkEngine($engine);
        $f = NnpFile::open($path);
        $layers = $f->header['layers'] ?? throw new NeuralNetException("$path has no layers");
        $tensors = [];
        foreach ($layers as $e) {
            foreach (['weight', 'bias'] as $k) {
                if (isset($e[$k]) && is_string($e[$k])) {
                    $tensors[$e[$k]] = $f->tensor($e[$k]);
                }
            }
        }
        $net = new self(null, $engine);
        $net->metadata = $f->header['metadata'] ?? [];
        $training = $net->metadata['training'] ?? null;
        unset($net->metadata['training']);
        $net->inputShape = array_map('intval', $f->header['input_shape'] ?? []);
        $net->start(array_values($layers), $tensors);
        if (is_array($training) && isset($training['loss'], $training['optimizer'])) {
            $net->compiled = ['loss' => $training['loss'], 'optimizer' => $training['optimizer'], 'accuracy' => $training['accuracy'] ?? null];
            $net->engine->compile($net->compiled);
        }
        return $net;
    }

    /**
     * Picks what to minimise and how.
     *
     * @param string $loss categorical_crossentropy (classes, with softmax), binary_crossentropy (yes/no, with sigmoid),
     *                     mean_squared_error / mse or mean_absolute_error / mae (numbers)
     * @param ?array $optimizer Optimizer::adam() (the default), sgd(), rmsprop(), adagrad(), adamw()
     * @param string|false $accuracy 'auto' (categorical for crossentropy, binary for binary_crossentropy, none for
     *                     regression), 'categorical', 'binary', 'regression', or false for none
     */
    public function compile(string $loss = 'categorical_crossentropy', ?array $optimizer = null, string|false $accuracy = 'auto'): self
    {
        $loss = Losses::canonical($loss);
        $optimizer ??= Optimizer::adam();
        if (!isset($optimizer['type'])) {
            throw new NeuralNetException('optimizer must come from Optimizer::adam(), sgd(), rmsprop(), adagrad() or adamw()');
        }
        if ($accuracy === 'auto') {
            $accuracy = match ($loss) {
                'categorical_crossentropy' => 'categorical',
                'binary_crossentropy' => 'binary',
                default => false,
            };
        }
        $this->compiled = ['loss' => $loss, 'optimizer' => $optimizer, 'accuracy' => $accuracy === false ? null : $accuracy];
        $this->engine?->compile($this->compiled);
        return $this;
    }

    /**
     * Trains on rows of X with targets y.
     *
     * @param array $X rows: [[x1, x2], ...] (or deeper, e.g. images [[[...]]])
     * @param array $y class ids [0, 2, 1, ...] or one-hot rows for crossentropy; 0/1 for binary;
     *                 numbers (or rows of numbers) for regression
     * @param ?array $validation [$Xval, $yval], scored after every epoch
     * @param int $batchSize rows per step (0 = all rows at once)
     * @param int $patience stop after this many epochs without improvement (validation loss if given, else
     *                      training loss) and go back to the best weights; 0 = train every epoch
     * @param ?callable $onEpoch fn(int $epoch, array $stats): ?bool, return false to stop
     * @return array<int, array{epoch: int, loss: float, data_loss: float, regularization_loss: float, accuracy: ?float,
     *         val_loss: ?float, val_accuracy: ?float, seconds: float}> one entry per epoch
     */
    public function train(array $X, array $y, int $epochs = 10, int $batchSize = 32, ?array $validation = null, bool $shuffle = true,
        bool $verbose = true, int $patience = 0, ?callable $onEpoch = null): array
    {
        if ($this->compiled === null) {
            throw new NeuralNetException('call compile() before train()');
        }
        if ($epochs < 1 || $batchSize < 0 || $patience < 0) {
            throw new NeuralNetException('epochs must be >= 1, batchSize >= 0 and patience >= 0');
        }
        [$xf, $xs] = self::flatten($X, 'X');
        [$yf, $ys] = $this->targets($y);
        if ($xs[0] !== $ys[0]) {
            throw new NeuralNetException("X has {$xs[0]} rows but y has {$ys[0]}");
        }
        if ($xs[0] === 0) {
            throw new NeuralNetException('no training rows');
        }
        $this->ensureBuilt($xs);
        $engine = $this->engine;
        $tx = $engine->prepare($xf, $xs);
        $ty = $engine->prepare($yf, $ys);
        $tvx = $tvy = null;
        if ($validation !== null) {
            if (count($validation) !== 2) {
                throw new NeuralNetException('validation must be [$Xval, $yval]');
            }
            [$vxf, $vxs] = self::flatten(array_values($validation)[0], 'validation X');
            [$vyf, $vys] = $this->targets(array_values($validation)[1]);
            $tvx = $engine->prepare($vxf, $vxs);
            $tvy = $engine->prepare($vyf, $vys);
        }
        if ($this->seed !== null) {
            mt_srand($this->seed + 1);
            $engine->seed($this->seed + 1);
        }

        $n = $xs[0];
        $batch = ($batchSize === 0 || $batchSize > $n) ? $n : $batchSize;
        $order = range(0, $n - 1);
        $history = [];
        $best = INF;
        $bestState = null;
        $wait = 0;
        for ($epoch = 1; $epoch <= $epochs; $epoch++) {
            $t0 = microtime(true);
            if ($shuffle && $batch < $n) {
                for ($i = $n - 1; $i > 0; $i--) {
                    $j = mt_rand(0, $i);
                    [$order[$i], $order[$j]] = [$order[$j], $order[$i]];
                }
            }
            $m = $engine->trainEpoch($tx, $ty, $shuffle && $batch < $n ? $order : null, $batch);
            $v = $tvx !== null ? $engine->evaluate($tvx, $tvy, $batch) : null;
            $stats = [
                'epoch' => $epoch,
                'loss' => $m['loss'],
                'data_loss' => $m['data_loss'],
                'regularization_loss' => $m['regularization_loss'],
                'accuracy' => $m['accuracy'],
                'val_loss' => $v['data_loss'] ?? null,
                'val_accuracy' => $v['accuracy'] ?? null,
                'seconds' => microtime(true) - $t0,
            ];
            $history[] = $stats;
            if ($verbose) {
                echo self::line($stats, $epochs), "\n";
            }
            if (!is_finite($stats['loss'])) {
                throw new NeuralNetException("the loss became $stats[loss] at epoch $epoch: lower the learning rate (or scale the inputs)");
            }
            if ($onEpoch !== null && $onEpoch($epoch, $stats) === false) {
                break;
            }
            if ($patience > 0) {
                $watch = $stats['val_loss'] ?? $stats['loss'];
                if ($watch < $best - 1e-9) {
                    $best = $watch;
                    $wait = 0;
                    $bestState = $engine->export();
                } elseif (++$wait >= $patience) {
                    if ($verbose) {
                        echo "stopped: no improvement for $patience epochs, keeping the best weights\n";
                    }
                    break;
                }
            }
        }
        if ($bestState !== null && $history && end($history)['epoch'] !== $this->bestEpoch($history)) {
            $this->start($bestState['layers'], $bestState['tensors']);
            $this->engine->compile($this->compiled);
        }
        return $history;
    }

    /** @return array{loss: float, data_loss: float, regularization_loss: float, accuracy: ?float} */
    public function evaluate(array $X, array $y, int $batchSize = 0): array
    {
        if ($this->compiled === null) {
            throw new NeuralNetException('call compile() before evaluate()');
        }
        [$xf, $xs] = self::flatten($X, 'X');
        [$yf, $ys] = $this->targets($y);
        $this->ensureBuilt($xs);
        return $this->engine->evaluate($this->engine->prepare($xf, $xs), $this->engine->prepare($yf, $ys), $batchSize);
    }

    /**
     * The network's outputs for rows of X, as nested arrays.
     *
     * @param array $X e.g. [[0.1, 0.2], [0.3, 0.4]], or a single row [0.1, 0.2] (gives a single output row)
     */
    public function predict(array $X): array
    {
        $single = $X !== [] && !is_array(reset($X)) && $this->rowRank() === 1;
        [$xf, $xs] = self::flatten($single ? [$X] : $X, 'X');
        $this->ensureBuilt($xs);
        $r = $this->engine->predict($xf, $xs);
        $out = Model::nest($r['data'], $r['shape']);
        return $single ? $out[0] : $out;
    }

    /**
     * Class per row: the top output for several outputs, output > 0.5 for one output.
     *
     * @return int[]
     */
    public function predictClass(array $X): array
    {
        $single = $X !== [] && !is_array(reset($X)) && $this->rowRank() === 1;
        $out = $this->predict($single ? [$X] : $X);
        $classes = [];
        foreach ($out as $row) {
            $row = is_array($row) ? $row : [$row];
            if (count($row) === 1) {
                $classes[] = $row[0] > 0.5 ? 1 : 0;
                continue;
            }
            $classes[] = (int) array_keys($row, max($row))[0];
        }
        return $single ? [$classes[0]] : $classes;
    }

    /** Saves the network: weights, layers, and the loss and optimizer to keep training later. */
    public function save(string $path): void
    {
        if ($this->engine === null) {
            throw new NeuralNetException('nothing to save yet: train the network (or give sequential() an inputShape) first');
        }
        $state = $this->engine->export();
        $header = ['format' => 'nnp-model', 'producer' => 'neural-net-php ' . NeuralNet::VERSION];
        if ($this->inputShape) {
            $header['input_shape'] = $this->inputShape;
        }
        $header['layers'] = $state['layers'];
        $metadata = $this->metadata;
        if ($this->compiled !== null) {
            $metadata['training'] = $this->compiled;
        }
        if ($metadata) {
            $header['metadata'] = $metadata;
        }
        NnpFile::write($path, $header, $state['tensors']);
    }

    /** Free-form information saved with the network (labels, notes...); Model::metadata() reads it back. */
    public function setMetadata(array $metadata): self
    {
        unset($metadata['training']);
        $this->metadata = $metadata;
        return $this;
    }

    public function metadata(): array
    {
        return $this->metadata;
    }

    /** "cpp" (turbo) or "php"; null until the network is built (first data, or an inputShape). */
    public function engine(): ?string
    {
        return $this->engine?->name();
    }

    public function parameterCount(): int
    {
        return $this->parameters;
    }

    /** A table of the layers, their output shapes and parameter counts. */
    public function summary(): string
    {
        if ($this->engine === null) {
            return "not built yet (the input size comes from the first data, or sequential(inputShape: [...]))\n";
        }
        $state = $this->engine->export();
        $shape = $this->inputShape;
        $out = sprintf("%-4s %-12s %-18s %s\n", '#', 'layer', 'output', 'parameters');
        foreach ($state['layers'] as $i => $e) {
            $p = 0;
            if ($e['type'] === 'dense') {
                $p = (int) ($e['in_features'] * $e['out_features'] + $e['out_features']);
                $shape[count($shape) - 1] = (int) $e['out_features'];
            } elseif ($e['type'] === 'flatten') {
                $shape = (new Train\FlattenLayer((int) ($e['start_dim'] ?? 1), (int) ($e['end_dim'] ?? -1)))->outputShape($shape);
            }
            $out .= sprintf("%-4d %-12s %-18s %s\n", $i, $e['type'], '[' . implode(', ', array_map(static fn ($d) => $d < 0 ? 'rows' : $d, $shape)) . ']', $p ?: '');
        }
        return $out . sprintf("total parameters: %s, engine: %s\n", number_format($this->parameters), $this->engine->name());
    }

    // ------------------------------------------------------------------ building

    private function ensureBuilt(array $dataShape): void
    {
        if ($this->engine === null) {
            $shape = $dataShape;
            $shape[0] = -1;
            $this->build($shape);
        }
    }

    /** Creates the weights once the input size is known, then the engine. */
    private function build(array $inputShape): void
    {
        if (count($inputShape) < 2) {
            throw new NeuralNetException('each row needs at least one feature (X must be rows: [[...], [...]])');
        }
        if ($this->seed !== null) {
            mt_srand($this->seed);
        }
        $entries = [];
        $tensors = [];
        $shape = $inputShape;
        $add = static function (array $e) use (&$entries): void {
            $entries[] = $e;
        };
        foreach ($this->pending as $k => $l) {
            $c = $l->config;
            switch ($l->type) {
                case 'dense':
                    $in = (int) end($shape);
                    if ($in < 1) {
                        throw new NeuralNetException("layer $k (dense): the input size isn't known (shape [" . implode(', ', $shape) . '])');
                    }
                    $reg = array_filter(['weight_l1' => $c['weight_l1'], 'weight_l2' => $c['weight_l2'], 'bias_l1' => $c['bias_l1'], 'bias_l2' => $c['bias_l2']], static fn ($v) => $v > 0);
                    $d = DenseLayer::create($in, $c['units'], $reg);
                    $i = count($entries);
                    $add(['type' => 'dense'] + $d->config() + ['weight' => "layer$i.weight", 'bias' => "layer$i.bias"]);
                    $tensors["layer$i.weight"] = new Tensor([$in, $c['units']], $d->weight);
                    $tensors["layer$i.bias"] = new Tensor([$c['units']], $d->bias);
                    $shape[count($shape) - 1] = $c['units'];
                    if ($c['activation'] !== null) {
                        $act = Layer::activation($c['activation']);
                        $add(['type' => $act->type] + $act->config);
                    }
                    break;
                case 'flatten':
                    $add(['type' => 'flatten']);
                    $shape = (new Train\FlattenLayer())->outputShape($shape);
                    break;
                default:
                    $add(['type' => $l->type] + $l->config);
            }
        }
        $this->inputShape = $inputShape;
        $this->start($entries, $tensors);
        if ($this->compiled !== null) {
            $this->engine->compile($this->compiled);
        }
    }

    /** @param array<string, Tensor> $tensors */
    private function start(array $entries, array $tensors): void
    {
        $choice = $this->engineChoice ?? NeuralNet::preferredEngine();
        $this->engine = ($choice === 'cpp' || ($choice === 'auto' && Turbo::available()))
            ? new TurboEngine($entries, $tensors, $this->inputShape)
            : new PhpEngine($entries, $tensors);
        $this->parameters = 0;
        foreach ($tensors as $t) {
            $this->parameters += count($t->data);
        }
        $this->pending = [];
    }

    // ------------------------------------------------------------------ data

    /** @return array{0: float[], 1: int[]} */
    private function targets(array $y): array
    {
        [$f, $s] = self::flatten($y, 'y');
        if (count($s) === 1) {
            $s[] = 1;   // one target per row
        }
        return [$f, $s];
    }

    private function rowRank(): int
    {
        return $this->inputShape ? count($this->inputShape) - 1 : 1;
    }

    /** @return array{0: float[], 1: int[]} flat values and shape */
    private static function flatten(array $a, string $what): array
    {
        $shape = [];
        $probe = $a;
        while (is_array($probe)) {
            $shape[] = count($probe);
            $probe = $probe ? reset($probe) : null;
        }
        $flat = [];
        array_walk_recursive($a, static function ($v) use (&$flat, $what): void {
            if (!is_int($v) && !is_float($v) && !(is_string($v) && is_numeric($v)) && !is_bool($v)) {
                throw new NeuralNetException("$what holds a value that isn't a number");
            }
            $flat[] = (float) $v;
        });
        if (count($flat) !== (int) array_product($shape)) {
            throw new NeuralNetException("$what: rows have different lengths");
        }
        return [$flat, $shape];
    }

    private function bestEpoch(array $history): int
    {
        $best = 0;
        $bestV = INF;
        foreach ($history as $h) {
            $v = $h['val_loss'] ?? $h['loss'];
            if ($v < $bestV - 1e-9) {
                $bestV = $v;
                $best = $h['epoch'];
            }
        }
        return $best;
    }

    private static function line(array $s, int $epochs): string
    {
        $line = sprintf('epoch %d/%d  loss %.4f', $s['epoch'], $epochs, $s['loss']);
        if ($s['regularization_loss'] > 0) {
            $line .= sprintf(' (data %.4f, reg %.4f)', $s['data_loss'], $s['regularization_loss']);
        }
        if ($s['accuracy'] !== null) {
            $line .= sprintf('  acc %.3f', $s['accuracy']);
        }
        if ($s['val_loss'] !== null) {
            $line .= sprintf('  | val loss %.4f', $s['val_loss']);
            if ($s['val_accuracy'] !== null) {
                $line .= sprintf('  acc %.3f', $s['val_accuracy']);
            }
        }
        return $line . sprintf('  | %.2fs', $s['seconds']);
    }

    private static function checkEngine(?string $engine): void
    {
        if ($engine !== null && !in_array($engine, ['php', 'cpp', 'auto'], true)) {
            throw new NeuralNetException("engine must be 'php', 'cpp' or 'auto', not '$engine'");
        }
    }
}
