<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * A model's layers, loaded from a .nnp file, run by the pure-PHP engine.
 * Each layer reads the previous one unless its "inputs" name earlier layers (-1 = the model input).
 */
final class Graph
{
    /** @var array<int, array<string, mixed>> */
    private array $layers = [];
    /** @var array<int, int[]|null> */
    private array $inputs = [];
    /** @var array<int, int> layer index => last layer that reads it */
    private array $lastUse = [];

    public array $header;

    public function __construct(NnpFile $f)
    {
        $fmt = $f->header['format'] ?? '';
        if ($fmt !== 'nnp-model' && $fmt !== 'glnn-model') {
            throw new NeuralNetException('nnp: not a model file');
        }
        $this->header = $f->header;
        foreach ($f->header['layers'] as $i => $e) {
            try {
                $this->layers[] = self::make($e, $f);
            } catch (NeuralNetException $ex) {
                throw new NeuralNetException("layer $i: " . $ex->getMessage(), 0, $ex);
            }
            $in = null;
            if (isset($e['inputs'])) {
                $in = [];
                foreach ($e['inputs'] as $k) {
                    $k = (int) $k;
                    if ($k < -1 || $k >= $i) {
                        throw new NeuralNetException("layer $i: input $k is not an earlier layer");
                    }
                    $in[] = $k;
                }
            }
            $this->inputs[] = $in;
        }
        foreach ($this->inputs as $i => $in) {
            foreach ($in ?? [$i - 1] as $k) {
                $this->lastUse[$k] = $i;
            }
        }
    }

    public function forward(Tensor $x): Tensor
    {
        $acts = [-1 => $x];
        $last = count($this->layers) - 1;
        foreach ($this->layers as $i => $L) {
            $srcs = $this->inputs[$i] ?? [$i - 1];
            $in = [];
            foreach ($srcs as $k) {
                $in[] = $acts[$k];
            }
            $acts[$i] = self::run($L, $in);
            foreach ($srcs as $k) {
                if (($this->lastUse[$k] ?? -2) === $i && $k !== $last) {
                    unset($acts[$k]);   // free what nothing later reads
                }
            }
        }
        return $acts[$last] ?? $x;
    }

    /** @param Tensor[] $in */
    private static function run(array $L, array $in): Tensor
    {
        $type = $L['type'];
        $x = $in[0];
        switch ($type) {
            case 'dense':
                return Ops::dense($x, $L['w'], $L['b'], $L['in'], $L['out']);
            case 'conv1d':
            case 'conv2d':
                return Conv::conv($x, $L);
            case 'max_pool1d':
            case 'max_pool2d':
            case 'avg_pool1d':
            case 'avg_pool2d':
                return Conv::pool($x, $L);
            case 'adaptive_avg_pool1d':
            case 'adaptive_avg_pool2d':
            case 'adaptive_max_pool1d':
            case 'adaptive_max_pool2d':
                return Conv::adaptivePool($x, $L);
            case 'softmax':
                return Ops::softmax($x);
            case 'leaky_relu':
                return Ops::activation($type, $x, $L['slope']);
            case 'add':
                $y = Ops::binary('add', $in[0], $in[1]);
                for ($k = 2; $k < count($in); $k++) {
                    $y = Ops::binary('add', $y, $in[$k]);
                }
                return $y;
            case 'sub':
            case 'mul':
            case 'div':
                if (count($in) !== 2) {
                    throw new NeuralNetException("$type: takes 2 inputs");
                }
                return Ops::binary($type, $in[0], $in[1]);
            case 'affine':
                return Ops::affine($x, $L['scale'], $L['shift']);
            case 'concat':
                return Ops::concat($in, $L['axis']);
            case 'slice':
                return Ops::slice($x, $L['axis'], $L['start'], $L['end'], $L['step']);
            case 'reshape':
                return Ops::reshape($x, $L['shape']);
            case 'permute':
                return Ops::permute($x, $L['dims']);
            case 'flatten':
                return Ops::flatten($x, $L['start'], $L['end']);
            case 'mean':
                return Ops::mean($x, $L['dims'], $L['keepdim']);
            case 'pad':
                return Ops::pad($x, $L['pads'], $L['value']);
            case 'upsample':
                return Ops::upsample($x, $L['mode'], $L['sh'], $L['sw'], $L['size_h'], $L['size_w'], $L['align_corners']);
            case 'constant':
                return $L['value'];
            case 'embedding':
                return Ops::embedding($x, $L['w'], $L['num'], $L['dim']);
            case 'layer_norm':
                return Ops::layerNorm($x, $L['w'], $L['b'], $L['eps']);
            case 'batch_norm':
                return Ops::batchNorm($x, $L['scale'], $L['shift']);
            case 'lstm':
            case 'gru':
            case 'rnn':
                return Recurrent::forward($x, $L);
            case 'last_step':
                return Ops::lastStep($x);
            case 'bert':
                return $L['bert']->forward($x);
            default:
                return Ops::activation($type, $x);
        }
    }

    /** Turns one layer's JSON into what run() needs, loading its tensors. */
    private static function make(array $e, NnpFile $f): array
    {
        $type = (string) $e['type'];
        $L = ['type' => $type];
        switch ($type) {
            case 'dense':
                $shape = $f->shape($e['weight']);
                return $L + ['w' => $f->floats($e['weight']), 'b' => $f->floats($e['bias']), 'in' => $shape[0], 'out' => $shape[1]];
            case 'conv1d':
            case 'conv2d':
                $dims = $type === 'conv1d' ? 1 : 2;
                return $L + [
                    'dims' => $dims, 'cin' => (int) $e['in_channels'], 'cout' => (int) $e['out_channels'],
                    'groups' => (int) ($e['groups'] ?? 1), 'win' => Conv::window($e, $dims, false),
                    'w' => $f->floats($e['weight']), 'b' => $f->floats($e['bias']),
                ];
            case 'max_pool1d':
            case 'max_pool2d':
            case 'avg_pool1d':
            case 'avg_pool2d':
                $dims = str_ends_with($type, '1d') ? 1 : 2;
                return $L + [
                    'dims' => $dims, 'max' => str_starts_with($type, 'max'), 'win' => Conv::window($e, $dims, true),
                    'ceil_mode' => (bool) ($e['ceil_mode'] ?? false), 'count_include_pad' => (bool) ($e['count_include_pad'] ?? true),
                ];
            case 'adaptive_avg_pool1d':
            case 'adaptive_avg_pool2d':
            case 'adaptive_max_pool1d':
            case 'adaptive_max_pool2d':
                $dims = str_ends_with($type, '1d') ? 1 : 2;
                $os = $e['output_size'];
                if (!is_array($os)) {
                    $oh = $ow = (int) $os;
                } elseif ($dims === 1) {
                    $oh = 1;
                    $ow = (int) $os[0];
                } else {
                    [$oh, $ow] = array_map('intval', $os);
                }
                return $L + ['dims' => $dims, 'max' => str_contains($type, 'max'), 'oh' => $oh, 'ow' => $ow];
            case 'leaky_relu':
                return $L + ['slope' => (float) ($e['negative_slope'] ?? 0.01)];
            case 'affine':
                return $L + ['scale' => (float) ($e['scale'] ?? 1.0), 'shift' => (float) ($e['shift'] ?? 0.0)];
            case 'concat':
                return $L + ['axis' => (int) $e['axis']];
            case 'slice':
                return $L + ['axis' => (int) $e['axis'], 'start' => (int) ($e['start'] ?? 0),
                    'end' => isset($e['end']) ? (int) $e['end'] : null, 'step' => max(1, (int) ($e['step'] ?? 1))];
            case 'reshape':
                return $L + ['shape' => array_map('intval', $e['shape'])];
            case 'permute':
                return $L + ['dims' => array_map('intval', $e['dims'])];
            case 'flatten':
                return $L + ['start' => (int) ($e['start_dim'] ?? 1), 'end' => (int) ($e['end_dim'] ?? -1)];
            case 'mean':
                return $L + ['dims' => array_map('intval', $e['dims']), 'keepdim' => (bool) ($e['keepdim'] ?? false)];
            case 'pad':
                $pads = [];
                foreach ($e['pads'] as $p) {
                    $pads[] = [(int) $p[0], (int) $p[1]];
                }
                return $L + ['pads' => $pads, 'value' => (float) ($e['value'] ?? 0.0)];
            case 'upsample':
                $size = $e['size'] ?? null;
                $sf = $e['scale_factor'] ?? [0, 0];
                return $L + ['mode' => (string) ($e['mode'] ?? 'nearest'), 'align_corners' => (bool) ($e['align_corners'] ?? false),
                    'size_h' => $size ? (int) $size[0] : 0, 'size_w' => $size ? (int) $size[1] : 0,
                    'sh' => (float) $sf[0], 'sw' => (float) $sf[1]];
            case 'constant':
                return $L + ['value' => $f->tensor($e['value'])];
            case 'embedding':
                return $L + ['w' => $f->floats($e['weight']), 'num' => (int) $e['num_embeddings'], 'dim' => (int) $e['embedding_dim']];
            case 'layer_norm':
                return $L + ['w' => $f->floats($e['weight']), 'b' => $f->floats($e['bias']), 'eps' => (float) ($e['eps'] ?? 1e-5)];
            case 'batch_norm':
                return $L + ['scale' => $f->floats($e['scale']), 'shift' => $f->floats($e['shift'])];
            case 'lstm':
            case 'gru':
            case 'rnn':
                $cell = $type === 'rnn' ? 'rnn_' . ($e['nonlinearity'] ?? 'tanh') : $type;
                $layers = (int) ($e['num_layers'] ?? 1);
                $dirs = ($e['bidirectional'] ?? false) ? 2 : 1;
                $w = [];
                for ($l = 0; $l < $layers; $l++) {
                    for ($d = 0; $d < $dirs; $d++) {
                        $sfx = "_l$l" . ($d === 1 ? '_reverse' : '');
                        $w[] = [$f->floats($e["weight_ih$sfx"]), $f->floats($e["weight_hh$sfx"]),
                            $f->floats($e["bias_ih$sfx"]), $f->floats($e["bias_hh$sfx"])];
                    }
                }
                return $L + ['cell' => $cell, 'in' => (int) $e['input_size'], 'hidden' => (int) $e['hidden_size'],
                    'layers' => $layers, 'dirs' => $dirs, 'w' => $w];
            case 'bert':
                return $L + ['bert' => new Bert($e, $f)];
            case 'relu': case 'relu6': case 'sigmoid': case 'tanh': case 'silu': case 'gelu': case 'gelu_tanh':
            case 'hardsigmoid': case 'hardswish': case 'exp': case 'softmax': case 'linear': case 'dropout':
            case 'add': case 'sub': case 'mul': case 'div': case 'last_step':
                return $L;
            default:
                throw new NeuralNetException("layer type \"$type\" is not supported by this version of Neural-Net-PHP");
        }
    }
}
