<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * BERT / MiniLM / DistilBERT encoder (post-LayerNorm), the same maths as src/transformer.cpp.
 *
 * Big weights stay as packed float32 strings (4 bytes per number instead of PHP's 16) and each row
 * is unpacked when it's used, so a 90 MB model needs about 90 MB of memory, not 360 MB.
 */
final class Bert
{
    private array $cfg;
    private string $wordEmb;
    private string $posEmb;
    /** @var float[] */
    private array $typeEmb = [];
    /** @var float[] */
    private array $embLnW;
    /** @var float[] */
    private array $embLnB;
    /** @var array<int, array<string, mixed>> */
    private array $blocks = [];

    public function __construct(array $e, NnpFile $f)
    {
        $this->cfg = [
            'vocab' => (int) $e['vocab_size'],
            'hidden' => (int) $e['hidden_size'],
            'layers' => (int) $e['num_layers'],
            'heads' => (int) $e['num_heads'],
            'inter' => (int) $e['intermediate_size'],
            'max_pos' => (int) ($e['max_positions'] ?? 512),
            'type_vocab' => (int) ($e['type_vocab_size'] ?? 2),
            'eps' => (float) ($e['layer_norm_eps'] ?? 1e-12),
            'act' => (string) ($e['activation'] ?? 'gelu'),
            'pad' => (int) ($e['pad_id'] ?? 0),
            'pooling' => (string) ($e['pooling'] ?? 'none'),
            'normalize' => (bool) ($e['normalize'] ?? false),
        ];
        if ($this->cfg['hidden'] % $this->cfg['heads'] !== 0) {
            throw new NeuralNetException('bert: hidden size must divide evenly into heads');
        }
        $this->wordEmb = $f->bytes($e['word_embeddings']);
        $this->posEmb = $f->bytes($e['position_embeddings']);
        if ($this->cfg['type_vocab'] > 0) {
            $this->typeEmb = array_values(unpack('g' . $this->cfg['hidden'], $f->bytes($e['token_type_embeddings'])));
        }
        $this->embLnW = $f->floats($e['emb_ln_weight']);
        $this->embLnB = $f->floats($e['emb_ln_bias']);
        for ($i = 0; $i < $this->cfg['layers']; $i++) {
            $p = "l$i.";
            $t = static fn (string $k) => $e[$p . $k] ?? throw new NeuralNetException("bert: missing tensor $p$k");
            $this->blocks[] = [
                'q' => [$f->bytes($t('q_weight')), $f->floats($t('q_bias'))],
                'k' => [$f->bytes($t('k_weight')), $f->floats($t('k_bias'))],
                'v' => [$f->bytes($t('v_weight')), $f->floats($t('v_bias'))],
                'o' => [$f->bytes($t('o_weight')), $f->floats($t('o_bias'))],
                'ln1' => [$f->floats($t('ln1_weight')), $f->floats($t('ln1_bias'))],
                'ffn1' => [$f->bytes($t('ffn1_weight')), $f->floats($t('ffn1_bias'))],
                'ffn2' => [$f->bytes($t('ffn2_weight')), $f->floats($t('ffn2_bias'))],
                'ln2' => [$f->floats($t('ln2_weight')), $f->floats($t('ln2_bias'))],
            ];
        }
    }

    public function forward(Tensor $ids): Tensor
    {
        if (count($ids->shape) !== 2) {
            throw new NeuralNetException('bert: expects token ids [batch, tokens]');
        }
        [$N, $T] = $ids->shape;
        $c = $this->cfg;
        $H = $c['hidden'];
        $NH = $c['heads'];
        $dh = intdiv($H, $NH);
        if ($T > $c['max_pos']) {
            throw new NeuralNetException("bert: $T tokens is more than the model's {$c['max_pos']}");
        }
        if ($T < 1) {
            throw new NeuralNetException('bert: no tokens');
        }
        $out = [];
        $rowBytes = 4 * $H;
        for ($n = 0; $n < $N; $n++) {
            // Embeddings: word + position + token type 0, then LayerNorm.
            $x = [];
            $real = [];
            for ($t = 0; $t < $T; $t++) {
                $v = $ids->data[$n * $T + $t];
                $id = (int) $v;
                if (!($v >= 0.0) || (float) $id != $v || $id >= $c['vocab']) {
                    throw new NeuralNetException("bert: $v is not a token id in [0, {$c['vocab']})");
                }
                $real[] = $id !== $c['pad'];
                $we = unpack("g$H", $this->wordEmb, $id * $rowBytes);
                $pe = unpack("g$H", $this->posEmb, $t * $rowBytes);
                for ($i = 0; $i < $H; $i++) {
                    $x[] = $we[$i + 1] + $pe[$i + 1] + ($this->typeEmb ? $this->typeEmb[$i] : 0.0);
                }
            }
            $x = Ops::layerNormRows($x, $this->embLnW, $this->embLnB, $c['eps']);
            $scale = 1.0 / sqrt($dh);
            foreach ($this->blocks as $b) {
                $q = self::linear($x, $T, $H, $b['q']);
                $k = self::linear($x, $T, $H, $b['k']);
                $vv = self::linear($x, $T, $H, $b['v']);
                $ctx = array_fill(0, $T * $H, 0.0);
                for ($hd = 0; $hd < $NH; $hd++) {
                    $off = $hd * $dh;
                    for ($i = 0; $i < $T; $i++) {
                        $scores = [];
                        $mx = -INF;
                        $qi = $i * $H + $off;
                        for ($j = 0; $j < $T; $j++) {
                            if (!$real[$j]) {
                                $scores[] = null;
                                continue;
                            }
                            $kj = $j * $H + $off;
                            $s = 0.0;
                            for ($e = 0; $e < $dh; $e++) {
                                $s += $q[$qi + $e] * $k[$kj + $e];
                            }
                            $s *= $scale;
                            $scores[] = $s;
                            if ($s > $mx) {
                                $mx = $s;
                            }
                        }
                        $sum = 0.0;
                        foreach ($scores as $j => $s) {
                            $p = $s === null ? 0.0 : exp($s - $mx);
                            $scores[$j] = $p;
                            $sum += $p;
                        }
                        $ci = $i * $H + $off;
                        foreach ($scores as $j => $p) {
                            if ($p == 0.0) {
                                continue;
                            }
                            $p /= $sum;
                            $vj = $j * $H + $off;
                            for ($e = 0; $e < $dh; $e++) {
                                $ctx[$ci + $e] += $p * $vv[$vj + $e];
                            }
                        }
                    }
                }
                $attn = self::linear($ctx, $T, $H, $b['o']);
                foreach ($attn as $i => $a) {
                    $attn[$i] = $a + $x[$i];
                }
                $x = Ops::layerNormRows($attn, $b['ln1'][0], $b['ln1'][1], $c['eps']);
                $h1 = self::linear($x, $T, $H, $b['ffn1']);
                $h1 = Ops::activation($c['act'], new Tensor([count($h1)], $h1))->data;
                $h2 = self::linear($h1, $T, $c['inter'], $b['ffn2']);
                foreach ($h2 as $i => $a) {
                    $h2[$i] = $a + $x[$i];
                }
                $x = Ops::layerNormRows($h2, $b['ln2'][0], $b['ln2'][1], $c['eps']);
            }
            if ($c['pooling'] === 'none') {
                foreach ($x as $v) {
                    $out[] = $v;
                }
                continue;
            }
            $pooled = array_fill(0, $H, 0.0);
            if ($c['pooling'] === 'cls') {
                $pooled = array_slice($x, 0, $H);
            } else {
                $count = 0;
                for ($t = 0; $t < $T; $t++) {
                    if (!$real[$t]) {
                        continue;
                    }
                    $count++;
                    for ($i = 0; $i < $H; $i++) {
                        $pooled[$i] += $x[$t * $H + $i];
                    }
                }
                $div = max($count, 1e-9);
                foreach ($pooled as $i => $v) {
                    $pooled[$i] = $v / $div;
                }
            }
            if ($c['normalize']) {
                $norm = 0.0;
                foreach ($pooled as $v) {
                    $norm += $v * $v;
                }
                $inv = 1.0 / max(sqrt($norm), 1e-12);
                foreach ($pooled as $i => $v) {
                    $pooled[$i] = $v * $inv;
                }
            }
            foreach ($pooled as $v) {
                $out[] = $v;
            }
        }
        return new Tensor($c['pooling'] === 'none' ? [$N, $T, $H] : [$N, $H], $out);
    }

    /**
     * rows x n_in times W^T + b, with W [out, in] packed; each weight row is unpacked once and used
     * for every token.
     *
     * @param float[] $in
     * @param array{0: string, 1: float[]} $wb
     * @return float[]
     */
    private static function linear(array $in, int $rows, int $nIn, array $wb): array
    {
        [$w, $b] = $wb;
        $nOut = count($b);
        $out = array_fill(0, $rows * $nOut, 0.0);
        $fmt = "g$nIn";
        $rowBytes = 4 * $nIn;
        for ($o = 0; $o < $nOut; $o++) {
            $wr = array_values(unpack($fmt, $w, $o * $rowBytes));
            $bo = $b[$o];
            for ($r = 0; $r < $rows; $r++) {
                $base = $r * $nIn;
                $s = $bo;
                for ($i = 0; $i < $nIn; $i++) {
                    $s += $in[$base + $i] * $wr[$i];
                }
                $out[$r * $nOut + $o] = $s;
            }
        }
        return $out;
    }
}
