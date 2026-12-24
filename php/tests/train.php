<?php

declare(strict_types=1);

/*
 * Training tests: gradients checked against finite differences, the PHP and C++ engines checked
 * against each other (and against PyTorch, from a stored fixture), real datasets learned, files
 * saved and loaded across engines, early stopping, and the error messages.
 *
 *   php php/tests/train.php [--engine=php|cpp|both]
 *
 * Exit code 1 on any failure. Needs no downloads.
 */

require __DIR__ . '/../autoload.php';

use NeuralNetPHP\Layer;
use NeuralNetPHP\Model;
use NeuralNetPHP\Network;
use NeuralNetPHP\NeuralNetException;
use NeuralNetPHP\Optimizer;
use NeuralNetPHP\Php\NnpFile;
use NeuralNetPHP\Php\Tensor;
use NeuralNetPHP\Train\PhpEngine;
use NeuralNetPHP\Train\TurboEngine;
use NeuralNetPHP\Turbo;

$opts = getopt('', ['engine:']);
$turbo = Turbo::available();
$engines = match ($opts['engine'] ?? 'both') {
    'php' => ['php'],
    'cpp' => ['cpp'],
    default => $turbo ? ['cpp', 'php'] : ['php'],
};
if (in_array('cpp', $engines, true) && !$turbo) {
    echo 'turbo was requested but is off: ' . Turbo::reason() . "\n";
    exit(1);
}
printf("training tests, PHP %s, turbo: %s\n\n", PHP_VERSION, $turbo ? 'on' : 'off (' . Turbo::reason() . ')');

$failures = 0;
$check = static function (bool $ok, string $what) use (&$failures): void {
    if (!$ok) {
        $failures++;
    }
    echo ($ok ? '  ok    ' : '  FAIL  ') . $what . "\n";
};
$throws = static function (callable $f, string $needle): string {
    try {
        $f();
    } catch (NeuralNetException $e) {
        return str_contains($e->getMessage(), $needle) ? '' : 'wrong message: ' . $e->getMessage();
    }
    return 'no exception';
};
$tmp = sys_get_temp_dir() . '/nn-train-test-' . getmypid();
@mkdir($tmp);

// ------------------------------------------------------------------ data

function spiral(int $per, int $classes, int $seed): array
{
    mt_srand($seed);
    $X = [];
    $y = [];
    for ($c = 0; $c < $classes; $c++) {
        for ($i = 0; $i < $per; $i++) {
            $r = $i / $per;
            $t = $c * 4 + $r * 4 + (mt_rand() / mt_getrandmax() - 0.5) * 0.4;
            $X[] = [$r * sin($t * 2.5), $r * cos($t * 2.5)];
            $y[] = $c;
        }
    }
    return [$X, $y];
}

function moons(int $n, int $seed): array
{
    mt_srand($seed);
    $X = [];
    $y = [];
    for ($i = 0; $i < $n; $i++) {
        $c = $i % 2;
        $a = M_PI * mt_rand() / mt_getrandmax();
        $noise = static fn () => (mt_rand() / mt_getrandmax() - 0.5) * 0.3;
        $X[] = $c === 0 ? [cos($a) + $noise(), sin($a) + $noise()] : [1 - cos($a) + $noise(), 0.5 - sin($a) + $noise()];
        $y[] = $c;
    }
    return [$X, $y];
}

function sine(int $n, int $seed): array
{
    mt_srand($seed);
    $X = [];
    $y = [];
    for ($i = 0; $i < $n; $i++) {
        $x = $i / $n * 2 * M_PI;
        $X[] = [$x / M_PI - 1];
        $y[] = [sin($x)];
    }
    return [$X, $y];
}

/** A small layer list plus random starting weights, as a file would hold them. */
function makeState(array $sizes, array $acts, int $seed, array $reg = []): array
{
    mt_srand($seed);
    $entries = [];
    $tensors = [];
    foreach ($sizes as $k => [$in, $out]) {
        $i = count($entries);
        $w = [];
        for ($j = 0; $j < $in * $out; $j++) {
            $w[] = (mt_rand() / mt_getrandmax() - 0.5) * 1.2;
        }
        $b = [];
        for ($j = 0; $j < $out; $j++) {
            $b[] = (mt_rand() / mt_getrandmax() - 0.5) * 0.2;
        }
        $entries[] = ['type' => 'dense', 'in_features' => $in, 'out_features' => $out, 'weight' => "layer$i.weight", 'bias' => "layer$i.bias"] + $reg;
        $tensors["layer$i.weight"] = new Tensor([$in, $out], $w);
        $tensors["layer$i.bias"] = new Tensor([$out], $b);
        if (($acts[$k] ?? null) !== null) {
            $entries[] = ['type' => $acts[$k]] + ($acts[$k] === 'leaky_relu' ? ['negative_slope' => 0.1] : []);
        }
    }
    return [$entries, $tensors];
}

function flat(array $a): array
{
    $out = [];
    array_walk_recursive($a, static function ($v) use (&$out) {
        $out[] = (float) $v;
    });
    return $out;
}

function maxDiff(array $a, array $b): float
{
    $d = 0.0;
    foreach ($a as $i => $v) {
        $d = max($d, abs($v - ($b[$i] ?? INF)));
    }
    return count($a) === count($b) ? $d : INF;
}

/** All weights of an engine as one flat list, in file order. */
function weights($engine): array
{
    $out = [];
    foreach ($engine->export()['tensors'] as $t) {
        array_push($out, ...$t->data);
    }
    return $out;
}

// ------------------------------------------------------------------ 1. gradients vs finite differences (PHP engine, float64)

echo "gradients (analytic vs finite differences)\n";
$cases = [
    'softmax + crossentropy (ids)' => [[[3, 5], [5, 4]], ['tanh', 'softmax'], 'categorical_crossentropy', 'ids', []],
    'softmax + crossentropy (one-hot)' => [[[3, 5], [5, 4]], ['sigmoid', 'softmax'], 'categorical_crossentropy', 'onehot', []],
    'sigmoid + binary crossentropy' => [[[3, 6], [6, 2]], ['leaky_relu', 'sigmoid'], 'binary_crossentropy', 'binary', []],
    'linear + mean squared error, L1/L2' => [[[3, 6], [6, 2]], ['relu', 'linear'], 'mean_squared_error', 'real', ['weight_l1' => 0.01, 'weight_l2' => 0.02, 'bias_l1' => 0.003, 'bias_l2' => 0.004]],
    'mean absolute error' => [[[3, 4], [4, 2]], ['tanh', null], 'mean_absolute_error', 'real', []],
];
mt_srand(99);
$X = [];
for ($i = 0; $i < 7 * 3; $i++) {
    $X[] = (mt_rand() / mt_getrandmax() - 0.5) * 2;
}
foreach ($cases as $label => [$sizes, $acts, $loss, $kind, $reg]) {
    [$entries, $tensors] = makeState($sizes, $acts, 5, $reg);
    $outs = end($sizes)[1];
    $y = [];
    $yshape = [7, $kind === 'ids' ? 1 : $outs];
    for ($r = 0; $r < 7; $r++) {
        if ($kind === 'ids') {
            $y[] = (float) ($r % $outs);
        } else {
            for ($c = 0; $c < $outs; $c++) {
                $y[] = match ($kind) {
                    'onehot' => $c === $r % $outs ? 1.0 : 0.0,
                    'binary' => (float) (($r + $c) % 2),
                    default => sin($r + 2 * $c),
                };
            }
        }
    }
    $lossAt = static function (array $tensors) use ($entries, $loss, $X, $y, $yshape): float {
        $e = new PhpEngine($entries, $tensors);
        $e->compile(['loss' => $loss, 'optimizer' => ['type' => 'sgd', 'learning_rate' => 1.0], 'accuracy' => null]);
        return $e->evaluate($e->prepare($X, [7, 3]), $e->prepare($y, $yshape), 0)['loss'];
    };
    // analytic: one full-batch SGD step with lr 1 moves each weight by -gradient
    $e = new PhpEngine($entries, $tensors);
    $e->compile(['loss' => $loss, 'optimizer' => ['type' => 'sgd', 'learning_rate' => 1.0], 'accuracy' => null]);
    $before = weights($e);
    $e->trainEpoch($e->prepare($X, [7, 3]), $e->prepare($y, $yshape), null, 0);
    $after = weights($e);
    $worst = 0.0;
    $pos = 0;
    $h = 1e-6;
    foreach ($tensors as $name => $t) {
        foreach ($t->data as $k => $v) {
            $plus = $tensors;
            $minus = $tensors;
            $plus[$name] = new Tensor($t->shape, array_replace($t->data, [$k => $v + $h]));
            $minus[$name] = new Tensor($t->shape, array_replace($t->data, [$k => $v - $h]));
            $numeric = ($lossAt($plus) - $lossAt($minus)) / (2 * $h);
            $analytic = $before[$pos] - $after[$pos];
            $worst = max($worst, abs($numeric - $analytic) / max(1e-3, abs($numeric) + abs($analytic)));
            $pos++;
        }
    }
    $check($worst < ($loss === 'mean_absolute_error' ? 1e-3 : 1e-5), sprintf('%s: %d weights, worst relative error %.1e', $label, $pos, $worst));
}

// ------------------------------------------------------------------ 2. PHP vs C++ engines from the same start

if ($turbo) {
    echo "\nPHP engine vs C++ engine (same starting weights, same batches)\n";
    [$X, $y] = spiral(40, 3, 3);
    $Xf = flat($X);
    $optimizers = [
        'sgd' => ['type' => 'sgd', 'learning_rate' => 0.5],
        'sgd + momentum + decay' => ['type' => 'sgd', 'learning_rate' => 0.3, 'momentum' => 0.9, 'decay' => 0.01],
        'adagrad' => ['type' => 'adagrad', 'learning_rate' => 0.2],
        'rmsprop' => ['type' => 'rmsprop', 'learning_rate' => 0.005],
        'adam' => ['type' => 'adam', 'learning_rate' => 0.01],
        'adamw' => ['type' => 'adamw', 'learning_rate' => 0.01, 'weight_decay' => 0.05],
    ];
    [$entries, $tensors] = makeState([[2, 16], [16, 16], [16, 3]], ['relu', 'tanh', 'softmax'], 11, ['weight_l2' => 0.001]);
    mt_srand(4);
    $order = range(0, count($X) - 1);
    shuffle($order);
    foreach ($optimizers as $label => $opt) {
        $spec = ['loss' => 'categorical_crossentropy', 'optimizer' => $opt, 'accuracy' => 'categorical'];
        $p = new PhpEngine($entries, $tensors);
        $c = new TurboEngine($entries, $tensors, [-1, 2]);
        $p->compile($spec);
        $c->compile($spec);
        $px = $p->prepare($Xf, [count($X), 2]);
        $py = $p->prepare($y, [count($y), 1]);
        $cx = $c->prepare($Xf, [count($X), 2]);
        $cy = $c->prepare($y, [count($y), 1]);
        $lossDiff = 0.0;
        for ($ep = 0; $ep < 5; $ep++) {
            $mp = $p->trainEpoch($px, $py, $order, 16);
            $mc = $c->trainEpoch($cx, $cy, $order, 16);
            $lossDiff = max($lossDiff, abs($mp['loss'] - $mc['loss']));
        }
        $wd = maxDiff(weights($p), weights($c));
        $check($wd < 2e-4 && $lossDiff < 1e-4, sprintf('%s: 5 epochs, max weight diff %.1e, max loss diff %.1e', $label, $wd, $lossDiff));
    }
    foreach (['binary_crossentropy' => ['sigmoid', 'binary'], 'mean_squared_error' => ['linear', null], 'mean_absolute_error' => ['linear', 'regression']] as $loss => [$act, $acc]) {
        [$entries, $tensors] = makeState([[2, 8], [8, 1]], ['leaky_relu', $act], 13, ['bias_l1' => 0.001]);
        [$mX, $my] = moons(60, 2);
        $spec = ['loss' => $loss, 'optimizer' => ['type' => 'adam', 'learning_rate' => 0.02], 'accuracy' => $acc];
        $p = new PhpEngine($entries, $tensors);
        $c = new TurboEngine($entries, $tensors);
        $p->compile($spec);
        $c->compile($spec);
        $args = [flat($mX), [60, 2], array_map('floatval', $my), [60, 1]];
        $px = $p->prepare($args[0], $args[1]);
        $py = $p->prepare($args[2], $args[3]);
        $cx = $c->prepare($args[0], $args[1]);
        $cy = $c->prepare($args[2], $args[3]);
        for ($ep = 0; $ep < 5; $ep++) {
            $mp = $p->trainEpoch($px, $py, null, 20);
            $mc = $c->trainEpoch($cx, $cy, null, 20);
        }
        $ev = abs($p->evaluate($px, $py, 0)['loss'] - $c->evaluate($cx, $cy, 0)['loss']);
        $accOk = ($mp['accuracy'] === null) === ($mc['accuracy'] === null) && abs(($mp['accuracy'] ?? 0) - ($mc['accuracy'] ?? 0)) < 0.02;
        $check(maxDiff(weights($p), weights($c)) < 2e-4 && $ev < 1e-4 && $accOk, sprintf('%s: weights match (%.1e), evaluate matches (%.1e), accuracy %s vs %s', $loss,
            maxDiff(weights($p), weights($c)), $ev, var_export($mp['accuracy'], true), var_export($mc['accuracy'], true)));
    }
}

// ------------------------------------------------------------------ 3. PyTorch fixture

$fixture = __DIR__ . '/fixtures/torch_training.nnp';
if (is_file($fixture)) {
    echo "\nPyTorch (stored results of tools/make_training_fixture.py)\n";
    $f = NnpFile::open($fixture);
    foreach ($f->header['cases'] as $case) {
        $layers = $case['layers'];
        $tensors = [];
        foreach ($layers as $e) {
            foreach (['weight', 'bias'] as $k) {
                if (isset($e[$k])) {
                    $tensors[$e[$k]] = $f->tensor($e[$k]);
                }
            }
        }
        $x = $f->tensor($case['x']);
        $y = $f->tensor($case['y']);
        $expected = $f->tensor($case['expected'])->data;
        foreach ($engines as $engine) {
            $e = $engine === 'cpp' ? new TurboEngine($layers, $tensors) : new PhpEngine($layers, $tensors);
            $e->compile($case['spec']);
            $px = $e->prepare($x->data, $x->shape);
            $py = $e->prepare($y->data, $y->shape);
            for ($s = 0; $s < $case['epochs']; $s++) {
                $e->trainEpoch($px, $py, null, (int) $case['batch']);
            }
            $d = maxDiff(weights($e), $expected);
            $check($d < 1e-4, sprintf('%s [%s]: %d epochs, max weight diff vs PyTorch %.1e', $case['name'], $engine, $case['epochs'], $d));
        }
    }
} else {
    // the fixture is committed; on CI a missing file means the PyTorch check silently stopped running
    $check(getenv('CI') === false, 'PyTorch fixture php/tests/fixtures/torch_training.nnp is missing (run tools/make_training_fixture.py)');
}

// ------------------------------------------------------------------ 4. learning real problems

foreach ($engines as $engine) {
    echo "\nlearning [$engine]\n";
    [$X, $y] = spiral(100, 3, 1);
    $net = Network::sequential([Layer::dense(64, 'relu'), Layer::dense(64, 'relu'), Layer::dense(3, 'softmax')], seed: 7, engine: $engine);
    $net->compile('categorical_crossentropy', Optimizer::adam(0.01));
    $h = $net->train($X, $y, epochs: 80, batchSize: 32, verbose: false);
    $acc = end($h)['accuracy'];
    $check($acc > 0.9 && $h[0]['loss'] > end($h)['loss'], sprintf('spiral, 3 classes: loss %.3f -> %.3f, accuracy %.3f', $h[0]['loss'], end($h)['loss'], $acc));
    $pc = $net->predictClass($X);
    $right = count(array_filter(array_map(static fn ($a, $b) => $a === $b, $pc, $y)));
    $check($right / count($y) > 0.9, sprintf('predictClass agrees with the labels on %.1f%% of rows', 100 * $right / count($y)));

    [$mX, $my] = moons(200, 5);
    [$vX, $vy] = moons(100, 6);
    $net = Network::sequential([Layer::dense(16, 'tanh'), Layer::dropout(0.1), Layer::dense(1, 'sigmoid')], seed: 3, engine: $engine);
    $net->compile('binary_crossentropy', Optimizer::adam(0.03));
    $h = $net->train($mX, $my, epochs: 60, batchSize: 20, validation: [$vX, $vy], verbose: false);
    $check(end($h)['val_accuracy'] > 0.9, sprintf('moons, yes/no with dropout: validation accuracy %.3f', end($h)['val_accuracy']));

    [$sX, $sy] = sine(200, 1);
    $net = Network::sequential([Layer::dense(32, 'tanh'), Layer::dense(32, 'tanh'), Layer::dense(1)], seed: 2, engine: $engine);
    $net->compile('mse', Optimizer::adam(0.01));
    $h = $net->train($sX, $sy, epochs: 150, batchSize: 16, verbose: false);
    $p = $net->predict([0.0])[0];
    $check(end($h)['loss'] < 0.01 && abs($p - sin(M_PI)) < 0.15, sprintf('sine regression: mse %.4f, f(pi) = %.3f (want 0)', end($h)['loss'], $p));

    // the same seed gives the same run
    $run = static function () use ($engine, $mX, $my): array {
        $n = Network::sequential([Layer::dense(8, 'relu'), Layer::dropout(0.2), Layer::dense(1, 'sigmoid')], seed: 42, engine: $engine);
        $n->compile('binary_crossentropy', Optimizer::sgd(0.1, 0.9));
        $n->train($mX, $my, epochs: 3, batchSize: 10, verbose: false);
        return flat($n->predict(array_slice($mX, 0, 5)));
    };
    $check(maxDiff($run(), $run()) === 0.0, 'a seed makes a run repeatable (weights, shuffles, dropout)');
}

// ------------------------------------------------------------------ 5. files

echo "\nfiles\n";
[$X, $y] = spiral(30, 3, 9);
foreach ($engines as $engine) {
    $net = Network::sequential([Layer::dense(12, 'leaky_relu', l2: 1e-4), Layer::dropout(0.1), Layer::dense(3, 'softmax')], seed: 1, engine: $engine);
    $net->compile('categorical_crossentropy', Optimizer::rmsprop(0.01));
    $net->setMetadata(['labels' => ['a', 'b', 'c']]);
    $net->train($X, $y, epochs: 5, verbose: false);
    $path = "$tmp/net_$engine.nnp";
    $net->save($path);
    $want = flat($net->predict($X));
    foreach (array_unique(array_merge($engines, ['php'])) as $other) {
        $d1 = maxDiff(flat(Model::load($path, $other)->predict($X)), $want);
        $back = Network::load($path, $other);
        $d2 = maxDiff(flat($back->predict($X)), $want);
        $check($d1 < 1e-5 && $d2 < 1e-5 && $back->metadata() === ['labels' => ['a', 'b', 'c']],
            sprintf('trained on %s, loaded on %s: Model::load diff %.1e, Network::load diff %.1e, metadata kept', $engine, $other, $d1, $d2));
    }
    $back = Network::load($path, $engine);
    $h = $back->train($X, $y, epochs: 3, verbose: false);   // compiled from the file
    $check(count($h) === 3 && end($h)['accuracy'] !== null, 'a loaded network keeps training with its saved loss and optimizer');
}

// ------------------------------------------------------------------ 5b. data bigger than one copy chunk

echo "\nbig data (more than 65,536 values, copied to C++ in chunks)\n";
mt_srand(21);
$bigX = $bigY = [];
for ($i = 0; $i < 400; $i++) {
    $row = [];
    for ($j = 0; $j < 300; $j++) {
        $row[] = mt_rand() / mt_getrandmax() - 0.5;
    }
    $bigX[] = $row;
    $bigY[] = ($row[0] + $row[299] > 0 ? 1 : 0) + ($row[150] > 0 ? 2 : 0);   // needs the first, middle and last values
}
$outs = [];
foreach ($engines as $engine) {
    $net = Network::sequential([Layer::dense(16, 'relu'), Layer::dense(4, 'softmax')], seed: 4, engine: $engine);
    $net->compile('categorical_crossentropy', Optimizer::adam(0.01));
    $h = $net->train($bigX, $bigY, epochs: 3, batchSize: 50, shuffle: false, verbose: false);
    $outs[$engine] = $net->predict([$bigX[0], $bigX[399]]);
    $check(is_finite(end($h)['loss']), sprintf('[%s] 120,000 values train (loss %.4f)', $engine, end($h)['loss']));
}
if (count($outs) === 2) {
    $d = 0.0;
    foreach ($outs['cpp'] as $i => $row) {
        foreach ($row as $j => $v) {
            $d = max($d, abs($v - $outs['php'][$i][$j]));
        }
    }
    $check($d < 1e-4, sprintf('both engines see the same data, last chunk included (max difference %.1e)', $d));
}

// ------------------------------------------------------------------ 6. early stopping, callbacks, shapes

echo "\nearly stopping and callbacks\n";
foreach ($engines as $engine) {
    [$X, $y] = spiral(30, 3, 2);
    [$vX, $vy] = spiral(30, 3, 8);
    $net = Network::sequential([Layer::dense(64, 'relu'), Layer::dense(3, 'softmax')], seed: 5, engine: $engine);
    $net->compile('categorical_crossentropy', Optimizer::adam(0.02));
    $h = $net->train($X, $y, epochs: 300, batchSize: 8, validation: [$vX, $vy], verbose: false, patience: 8);
    $best = min(array_column($h, 'val_loss'));
    $now = $net->evaluate($vX, $vy)['data_loss'];
    $check(count($h) < 300 && abs($now - $best) < 1e-5, sprintf('[%s] stopped after %d epochs, back on the best weights (val loss %.4f = best %.4f)', $engine, count($h), $now, $best));
    $seen = [];
    $net->train($X, $y, epochs: 10, verbose: false, onEpoch: static function (int $e, array $s) use (&$seen) {
        $seen[] = $e;
        return $e < 3 ? null : false;
    });
    $check($seen === [1, 2, 3], "[$engine] onEpoch sees every epoch and can stop training");
}
$net = Network::sequential([Layer::flatten(), Layer::dense(4, 'relu'), Layer::dense(2, 'softmax')], seed: 1);
$img = [[[0, 1], [1, 0]], [[1, 0], [0, 1]]];
$net->compile();
$net->train($img, [0, 1], epochs: 2, verbose: false);
$check(count($net->predict($img)) === 2 && $net->parameterCount() === 4 * 4 + 4 + 4 * 2 + 2, 'flatten feeds 2x2 "images" into dense layers');
$plain = Network::sequential([Layer::dense(3, 'softmax')], inputShape: [2], seed: 1);
$check(count($plain->predict([0.1, 0.2])) === 3 && count($plain->predict([[0.1, 0.2]])) === 1, 'a single row in gives a single row out');

// ------------------------------------------------------------------ 7. errors

echo "\nerror messages\n";
[$X, $y] = spiral(5, 3, 1);
$net = Network::sequential([Layer::dense(4, 'relu'), Layer::dense(3, 'softmax')]);
$check(($m = $throws(static fn () => $net->train($X, $y), 'compile()')) === '', 'train before compile: ' . ($m ?: 'says to call compile()'));
$net->compile();
$check(($m = $throws(static fn () => $net->train($X, array_slice($y, 1), verbose: false), 'rows')) === '', 'X and y row counts differ: ' . ($m ?: 'clear message'));
$check(($m = $throws(static fn () => $net->train($X, array_fill(0, count($X), 7), verbose: false), 'out of range')) === '', 'class id beyond the outputs: ' . ($m ?: 'clear message'));
$check(($m = $throws(static fn () => $net->train([[1, 2], [3]], [0, 1], verbose: false), 'different lengths')) === '', 'ragged rows: ' . ($m ?: 'clear message'));
$check(($m = $throws(static fn () => Network::sequential([Layer::dense(2)])->compile('hinge'), 'unknown loss')) === '', 'unknown loss: ' . ($m ?: 'clear message'));
$check(($m = $throws(static fn () => Layer::dense(4, 'swish'), 'unknown activation')) === '', 'unknown activation: ' . ($m ?: 'clear message'));
NnpFile::write("$tmp/conv.nnp", ['format' => 'nnp-model', 'layers' => [['type' => 'conv2d']]], []);
$check(($m = $throws(static fn () => Network::load("$tmp/conv.nnp", 'php'), "can't be trained yet")) === '', 'a layer that can\'t train yet: ' . ($m ?: 'says so'));
foreach ($engines as $engine) {
    $huge = Network::sequential([Layer::dense(4), Layer::dense(1)], seed: 1, engine: $engine);
    $huge->compile('mse', Optimizer::sgd(10.0));
    $check(($m = $throws(static fn () => $huge->train([[1e3, -1e3], [2e3, 1e3]], [1e4, -1e4], epochs: 50, verbose: false), 'learning rate')) === '', "[$engine] a loss that blows up: " . ($m ?: 'suggests a lower learning rate'));
}

// ------------------------------------------------------------------ 8. the v1 (2024) class names

echo "\nv1 class names (php/legacy.php)\n";
require __DIR__ . '/../legacy.php';
[$X, $y] = spiral(100, 3, 1);
$old = new \Model();
$old->add(new \Layer_Dense(2, 64));
$old->add(new \Activation_Relu());
$old->add(new \Layer_Dropout(0.05));
$old->add(new \Layer_Dense(64, 64));
$old->add(new \Activation_Relu());
$old->add(new \Layer_Dense(64, 3));
$old->add(new \Activation_Softmax());
$old->set(new \Loss_CategoricalCrossentropy(), new \Optimizer_Adam(0.01, 1e-4), new \Accuracy_Categorical());
mt_srand(3);   // v1 had no seed option; this makes the starting weights repeatable
$old->finalize();
ob_start();
$h = $old->train($X, $y, epochs: 60, batch_size: 32, print_every: 0);
ob_end_clean();
$old->save("$tmp/v1.nnp");
$check(end($h)['accuracy'] > 0.85 && count(\Model::load("$tmp/v1.nnp")->predict([[0.1, 0.2]])) === 1,
    sprintf('a v1-style script trains (accuracy %.3f), saves a .nnp and loads it back', end($h)['accuracy']));

array_map('unlink', glob("$tmp/*") ?: []);
@rmdir($tmp);
echo $failures ? "\nFAILED: $failures\n" : "\nall training tests passed\n";
exit($failures ? 1 : 0);
