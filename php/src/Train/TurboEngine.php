<?php

declare(strict_types=1);

namespace NeuralNetPHP\Train;

use NeuralNetPHP\NeuralNetException;
use NeuralNetPHP\Php\NnpFile;
use NeuralNetPHP\Php\Tensor;
use NeuralNetPHP\Turbo;

/** Trains in the C++ turbo through FFI. @internal */
final class TurboEngine implements Engine
{
    private \FFI $ffi;
    private ?\FFI\CData $model = null;
    private ?\FFI\CData $order = null;
    private int $orderSize = 0;

    /**
     * @param array<int, array<string, mixed>> $entries
     * @param array<string, Tensor> $tensors
     */
    public function __construct(array $entries, array $tensors, array $inputShape = [])
    {
        $ffi = Turbo::ffi();
        if ($ffi === null) {
            throw new NeuralNetException('turbo is off: ' . Turbo::reason());
        }
        $this->ffi = $ffi;
        foreach ($entries as $i => $e) {
            PhpEngine::makeLayer($e, $tensors, (int) $i);   // same checks and messages as the PHP engine
        }
        $tmp = self::tempPath();
        try {
            $header = ['format' => 'nnp-model', 'producer' => 'neural-net-php', 'layers' => $entries];
            if ($inputShape) {
                $header['input_shape'] = $inputShape;
            }
            NnpFile::write($tmp, $header, $tensors);
            $m = $ffi->nn_load($tmp);
            if ($m === null) {
                throw new NeuralNetException((string) $ffi->nn_last_error());
            }
            $this->model = $m;
        } finally {
            @unlink($tmp);
        }
    }

    public function __destruct()
    {
        if ($this->model !== null) {
            $this->ffi->nn_free($this->model);
            $this->model = null;
        }
    }

    public function name(): string
    {
        return 'cpp';
    }

    public function compile(array $spec): void
    {
        $json = json_encode($spec, JSON_PRESERVE_ZERO_FRACTION | JSON_THROW_ON_ERROR);
        if ($this->ffi->nn_compile($this->model, $json) !== 0) {
            throw new NeuralNetException((string) $this->ffi->nn_last_error());
        }
    }

    public function seed(int $seed): void
    {
        $this->ffi->nn_set_seed($seed);
    }

    public function prepare(array $flat, array $shape): mixed
    {
        $n = count($flat);
        $nd = count($shape);
        if ($nd < 1 || $nd > 8 || (int) array_product($shape) !== $n) {
            throw new NeuralNetException("$n values don't fill shape [" . implode(', ', $shape) . ']');
        }
        $data = $this->ffi->new('float[' . max(1, $n) . ']');
        if ($n > 0) {
            // copy in chunks of 64k values (pack() of millions of values at once uses a lot of memory)
            foreach (array_chunk($flat, 1 << 16) as $k => $chunk) {
                $bin = pack('g*', ...$chunk);
                \FFI::memcpy(\FFI::addr($data[$k << 16]), $bin, strlen($bin));
            }
        }
        $s = $this->ffi->new("int64_t[$nd]");
        foreach (array_values($shape) as $k => $d) {
            $s[$k] = (int) $d;
        }
        return ['data' => $data, 'shape' => $s, 'ndim' => $nd, 'rows' => (int) $shape[0]];
    }

    public function trainEpoch(mixed $x, mixed $y, ?array $order, int $batch): array
    {
        $ord = null;
        if ($order !== null) {
            $n = count($order);
            if ($n !== $x['rows']) {
                throw new NeuralNetException('order must list every row once');
            }
            if ($this->order === null || $this->orderSize !== $n) {
                $this->order = $this->ffi->new('int64_t[' . max(1, $n) . ']');
                $this->orderSize = $n;
            }
            foreach ($order as $k => $r) {
                $this->order[$k] = $r;
            }
            $ord = $this->order;
        }
        $r = $this->ffi->nn_train_epoch($this->model, $x['data'], $x['shape'], $x['ndim'], $y['data'], $y['shape'], $y['ndim'], $ord, $batch);
        return $this->metrics($r);
    }

    public function evaluate(mixed $x, mixed $y, int $batch): array
    {
        return $this->metrics($this->ffi->nn_evaluate($this->model, $x['data'], $x['shape'], $x['ndim'], $y['data'], $y['shape'], $y['ndim'], $batch));
    }

    public function predict(array $flat, array $shape): array
    {
        $n = count($flat);
        $nd = count($shape);
        if ($nd < 1 || $nd > 8 || (int) array_product($shape) !== $n) {
            throw new NeuralNetException("predict: $n values don't fill shape [" . implode(', ', $shape) . ']');
        }
        $in = $this->prepare($flat, $shape);
        $outShape = $this->ffi->new('int64_t[8]');
        $outNdim = $this->ffi->new('int');
        $p = $this->ffi->nn_predict($this->model, $in['data'], $in['shape'], $nd, $outShape, \FFI::addr($outNdim));
        if ($p === null) {
            throw new NeuralNetException((string) $this->ffi->nn_last_error());
        }
        $s = [];
        for ($i = 0; $i < $outNdim->cdata; $i++) {
            $s[] = (int) $outShape[$i];
        }
        $count = (int) array_product($s);
        $data = $count > 0 ? array_values(unpack('g*', \FFI::string($p, 4 * $count))) : [];
        return ['data' => $data, 'shape' => $s];
    }

    public function export(): array
    {
        $tmp = self::tempPath();
        try {
            if ($this->ffi->nn_save($this->model, $tmp) !== 0) {
                throw new NeuralNetException((string) $this->ffi->nn_last_error());
            }
            $f = NnpFile::open($tmp);
            $tensors = [];
            foreach ($f->header['layers'] as $e) {
                foreach (['weight', 'bias'] as $k) {
                    if (isset($e[$k]) && is_string($e[$k])) {
                        $tensors[$e[$k]] = $f->tensor($e[$k]);
                    }
                }
            }
            return ['layers' => $f->header['layers'], 'tensors' => $tensors];
        } finally {
            @unlink($tmp);
        }
    }

    private function metrics(?string $json): array
    {
        if ($json === null) {
            throw new NeuralNetException((string) $this->ffi->nn_last_error());
        }
        $m = json_decode($json, true, 8, JSON_THROW_ON_ERROR);
        return [
            // JSON has no inf/nan: the library writes null for them
            'loss' => $m['loss'] === null ? NAN : (float) $m['loss'],
            'data_loss' => $m['data_loss'] === null ? NAN : (float) $m['data_loss'],
            'regularization_loss' => $m['regularization_loss'] === null ? NAN : (float) $m['regularization_loss'],
            'accuracy' => $m['accuracy'] === null ? null : (float) $m['accuracy'],
        ];
    }

    private static function tempPath(): string
    {
        return sys_get_temp_dir() . '/neuralnet-' . bin2hex(random_bytes(6)) . '.nnp';
    }
}
