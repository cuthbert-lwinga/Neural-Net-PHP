<?php

declare(strict_types=1);

/*
 * Trains one of each network shown in docs/networks.gif and prints, as JSON, its layer sizes,
 * parameter count and loss/accuracy before and after training. Run by tools/make_networks_gif.py.
 *
 *   php tools/networks_gif_data.php > networks.json
 */

require __DIR__ . '/../php/autoload.php';

use NeuralNetPHP\Layer;
use NeuralNetPHP\Network;
use NeuralNetPHP\Optimizer;
use NeuralNetPHP\TextClassifier;

function rnd(): float
{
    return mt_rand() / mt_getrandmax();
}

function result(Network $net, array $X, $y, int $epochs, int $batch = 32): array
{
    $before = $net->evaluate($X, $y);
    $net->train($X, $y, epochs: $epochs, batchSize: $batch, verbose: false);
    $after = $net->evaluate($X, $y);   // the finished network (dropout off)
    return ['parameters' => $net->parameterCount(), 'epochs' => $epochs, 'engine' => $net->engine(),
        'loss_before' => round($before['loss'], 4), 'loss_after' => round($after['loss'], 4),
        'acc_before' => isset($before['accuracy']) ? round($before['accuracy'], 3) : null,
        'acc_after' => isset($after['accuracy']) ? round($after['accuracy'], 3) : null];
}

$out = [];

// perceptron: one sigmoid neuron, a straight yes/no line
mt_srand(1);
$X = $y = [];
for ($i = 0; $i < 200; $i++) {
    $a = rnd() * 2 - 1;
    $b = rnd() * 2 - 1;
    $X[] = [$a, $b];
    $y[] = $a + 0.5 * $b > 0.1 ? 1 : 0;
}
$net = Network::sequential([Layer::dense(1, 'sigmoid')], seed: 1);
$net->compile('binary_crossentropy', Optimizer::adam(0.05));
$out['perceptron'] = result($net, $X, $y, 40);

// deep feed-forward classifier (spiral)
mt_srand(1);
$X = $y = [];
for ($c = 0; $c < 3; $c++) {
    for ($i = 0; $i < 100; $i++) {
        $r = $i / 100;
        $t = $c * 4 + $r * 4 + (rnd() - 0.5) * 0.4;
        $X[] = [$r * sin($t * 2.5), $r * cos($t * 2.5)];
        $y[] = $c;
    }
}
[$sx, $sy] = [$X, $y];
$net = Network::sequential([Layer::dense(64, 'relu'), Layer::dense(64, 'relu'), Layer::dense(3, 'softmax')], seed: 7);
$net->compile('categorical_crossentropy', Optimizer::adam(0.01));
$out['deep'] = result($net, $X, $y, 80);

// with dropout and L2
$net = Network::sequential([Layer::dense(64, 'relu', l2: 1e-4), Layer::dropout(0.1), Layer::dense(64, 'relu', l2: 1e-4), Layer::dropout(0.1),
    Layer::dense(3, 'softmax')], seed: 7);
$net->compile('categorical_crossentropy', Optimizer::adamw(0.01));
$out['dropout'] = result($net, $sx, $sy, 100);

// regression
mt_srand(2);
$X = $y = [];
for ($i = 0; $i < 200; $i++) {
    $x = rnd() * 2 - 1;
    $X[] = [$x];
    $y[] = [sin(3 * $x) * 0.8 + 0.3 * $x + (rnd() - 0.5) * 0.2];
}
$net = Network::sequential([Layer::dense(32, 'tanh'), Layer::dense(32, 'tanh'), Layer::dense(1)], seed: 2);
$net->compile('mse', Optimizer::adam(0.01));
$out['regression'] = result($net, $X, $y, 150, 16);

// autoencoder: 8 numbers squeezed through 2 and rebuilt (the target is the input)
mt_srand(3);
$X = [];
for ($i = 0; $i < 400; $i++) {
    $u = rnd() * 2 - 1;
    $v = rnd() * 2 - 1;
    $X[] = [$u, $v, $u + $v, $u - $v, sin($u * 2), cos($v * 2), $u * $v, ($u + 1) * 0.5];
}
$net = Network::sequential([Layer::dense(16, 'tanh'), Layer::dense(2), Layer::dense(16, 'tanh'), Layer::dense(8)], seed: 3);
$net->compile('mse', Optimizer::adam(0.01));
$out['autoencoder'] = result($net, $X, $X, 150);

// transfer learning: pretrained embeddings + a trained head
$texts = ['I was charged twice', 'refund my payment', 'my card was billed after cancelling', 'the invoice is wrong', 'stop charging me',
    'the app crashes on start', 'login button does nothing', 'blank page after the update', 'error 500 when saving', 'uploads fail',
    'love the new design', 'fantastic app', 'thanks for the quick fix', 'best tool ever', 'great update'];
$labels = array_merge(array_fill(0, 5, 'billing'), array_fill(0, 5, 'bug'), array_fill(0, 5, 'praise'));
$clf = TextClassifier::train($texts, $labels, seed: 1, epochs: 60);
$test = ['why did you take my money twice?' => 'billing', 'it shows a white screen and closes' => 'bug', 'brilliant work, thank you' => 'praise',
    'I need a refund for last month' => 'billing', 'the search returns nothing' => 'bug', 'really happy with it' => 'praise'];
$right = 0;
foreach ($test as $t => $want) {
    $right += $clf->label($t) === $want ? 1 : 0;
}
$out['transfer'] = ['parameters' => $clf->network()->parameterCount(), 'examples' => count($texts), 'unseen_right' => $right, 'unseen' => count($test),
    'engine' => $clf->network()->engine()];

echo json_encode($out, JSON_PRETTY_PRINT), "\n";
