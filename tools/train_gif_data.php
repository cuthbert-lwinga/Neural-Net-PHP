<?php

declare(strict_types=1);

/*
 * Trains the three networks shown in docs/training.gif and prints what the GIF draws, as JSON:
 * the data, and at chosen epochs the network's answer on a grid (or along a line), plus loss and
 * accuracy. Run by tools/make_training_gif.py; every pixel of the GIF comes from this.
 *
 *   php tools/train_gif_data.php > data.json
 */

require __DIR__ . '/../php/autoload.php';

use NeuralNetPHP\Layer;
use NeuralNetPHP\Network;
use NeuralNetPHP\Optimizer;

const GRID = 72;

function snapshots(int $epochs, int $count): array
{
    // more snapshots early, where the picture changes fastest
    $out = [];
    for ($i = 0; $i < $count; $i++) {
        $out[] = max(1, (int) round($epochs * (($i + 1) / $count) ** 1.8));
    }
    return array_values(array_unique($out));
}

function grid(array $box): array
{
    [$x0, $x1, $y0, $y1] = $box;
    $pts = [];
    for ($r = 0; $r < GRID; $r++) {
        for ($c = 0; $c < GRID; $c++) {
            $pts[] = [$x0 + ($c + 0.5) / GRID * ($x1 - $x0), $y1 - ($r + 0.5) / GRID * ($y1 - $y0)];
        }
    }
    return $pts;
}

function run(string $name, array $code, Network $net, array $X, array $y, int $epochs, int $batch, callable $answer): array
{
    $want = snapshots($epochs, 18);
    $frames = [];
    $net->train($X, $y, epochs: $epochs, batchSize: $batch, verbose: false, onEpoch: function (int $e, array $s) use (&$frames, $want, $net, $answer) {
        if (in_array($e, $want, true)) {
            $frames[] = ['epoch' => $e, 'loss' => round($s['loss'], 4), 'accuracy' => $s['accuracy'] === null ? null : round($s['accuracy'], 4), 'answer' => $answer($net)];
        }
        return null;
    });
    return ['name' => $name, 'code' => $code, 'epochs' => $epochs, 'X' => $X, 'y' => $y, 'frames' => $frames, 'engine' => $net->engine(),
        'parameters' => $net->parameterCount()];
}

$tasks = [];

// 1. spiral: 3 classes
mt_srand(1);
$X = $y = [];
for ($c = 0; $c < 3; $c++) {
    for ($i = 0; $i < 100; $i++) {
        $r = $i / 100;
        $t = $c * 4 + $r * 4 + (mt_rand() / mt_getrandmax() - 0.5) * 0.4;
        $X[] = [round($r * sin($t * 2.5), 4), round($r * cos($t * 2.5), 4)];
        $y[] = $c;
    }
}
$box = [-1.05, 1.05, -1.05, 1.05];
$g = grid($box);
$net = Network::sequential([Layer::dense(64, 'relu'), Layer::dense(64, 'relu'), Layer::dense(3, 'softmax')], seed: 7);
$net->compile('categorical_crossentropy', Optimizer::adam(0.01));
$tasks[] = run('3 classes, softmax', [
    '$net = Network::sequential([',
    "    Layer::dense(64, 'relu'),",
    "    Layer::dense(64, 'relu'),",
    "    Layer::dense(3, 'softmax'),",
    ']);',
    "\$net->compile('categorical_crossentropy',",
    '              Optimizer::adam(0.01));',
    '$net->train($X, $y, epochs: 80);',
], $net, $X, $y, 80, 32, static fn (Network $n) => array_map(static fn ($p) => array_map(static fn ($v) => round($v, 3), $p), $n->predict($g))) + ['box' => $box, 'kind' => 'classes'];

// 2. moons: yes / no
mt_srand(5);
$X = $y = [];
for ($i = 0; $i < 240; $i++) {
    $c = $i % 2;
    $a = M_PI * mt_rand() / mt_getrandmax();
    $n1 = (mt_rand() / mt_getrandmax() - 0.5) * 0.35;
    $n2 = (mt_rand() / mt_getrandmax() - 0.5) * 0.35;
    $X[] = $c === 0 ? [round(cos($a) + $n1, 4), round(sin($a) + $n2, 4)] : [round(1 - cos($a) + $n1, 4), round(0.5 - sin($a) + $n2, 4)];
    $y[] = $c;
}
$box = [-1.4, 2.4, -0.95, 1.45];
$g = grid($box);
$net = Network::sequential([Layer::dense(16, 'tanh'), Layer::dropout(0.1), Layer::dense(16, 'tanh'), Layer::dense(1, 'sigmoid')], seed: 3);
$net->compile('binary_crossentropy', Optimizer::adam(0.02));
$tasks[] = run('yes / no, sigmoid + dropout', [
    '$net = Network::sequential([',
    "    Layer::dense(16, 'tanh'),",
    '    Layer::dropout(0.1),',
    "    Layer::dense(16, 'tanh'),",
    "    Layer::dense(1, 'sigmoid'),",
    ']);',
    "\$net->compile('binary_crossentropy');",
    '$net->train($X, $y, epochs: 60);',
], $net, $X, $y, 60, 16, static fn (Network $n) => array_map(static fn ($p) => round($p[0], 3), $n->predict($g))) + ['box' => $box, 'kind' => 'binary'];

// 3. regression: a noisy wave
mt_srand(2);
$X = $y = [];
for ($i = 0; $i < 120; $i++) {
    $x = -1 + 2 * mt_rand() / mt_getrandmax();
    $X[] = [round($x, 4)];
    $y[] = [round(sin(3 * $x) * 0.8 + 0.3 * $x + (mt_rand() / mt_getrandmax() - 0.5) * 0.25, 4)];
}
$line = [];
for ($i = 0; $i <= 160; $i++) {
    $line[] = [-1.05 + 2.1 * $i / 160];
}
$net = Network::sequential([Layer::dense(32, 'tanh'), Layer::dense(32, 'tanh'), Layer::dense(1)], seed: 2);
$net->compile('mse', Optimizer::adam(0.01));
$tasks[] = run('numbers, regression', [
    '$net = Network::sequential([',
    "    Layer::dense(32, 'tanh'),",
    "    Layer::dense(32, 'tanh'),",
    '    Layer::dense(1),',
    ']);',
    "\$net->compile('mse');",
    '$net->train($X, $y, epochs: 150);',
], $net, $X, $y, 150, 16, static fn (Network $n) => array_map(static fn ($p) => round($p[0], 4), $n->predict($line))) + ['box' => [-1.05, 1.05, -1.5, 1.5], 'kind' => 'regression', 'line' => array_column($line, 0)];

echo json_encode(['tasks' => $tasks, 'php' => PHP_VERSION]);
