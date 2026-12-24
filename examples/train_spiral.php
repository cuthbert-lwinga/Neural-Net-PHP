<?php
// Define, train, save and reload a network in PHP (the classic spiral: 3 classes that wind around each other).
//   php examples/train_spiral.php
require __DIR__ . '/../php/autoload.php';   // or vendor/autoload.php

use NeuralNetPHP\{Layer, Model, Network, Optimizer};

// 300 points on 3 spiral arms
mt_srand(1);
$X = $y = [];
for ($class = 0; $class < 3; $class++) {
    for ($i = 0; $i < 100; $i++) {
        $r = $i / 100;
        $t = $class * 4 + $r * 4 + (mt_rand() / mt_getrandmax() - 0.5) * 0.4;
        $X[] = [$r * sin($t * 2.5), $r * cos($t * 2.5)];
        $y[] = $class;
    }
}

$net = Network::sequential([
    Layer::dense(64, 'relu'),
    Layer::dense(64, 'relu'),
    Layer::dense(3, 'softmax'),
], seed: 7);
$net->compile('categorical_crossentropy', Optimizer::adam(0.01));
$history = $net->train($X, $y, epochs: 80, batchSize: 32);

echo $net->summary();
printf("trained on the %s engine, final accuracy %.1f%%\n", $net->engine(), 100 * end($history)['accuracy']);
print_r($net->predict([0.2, -0.5]));    // probabilities of the 3 classes for one point

$net->save(sys_get_temp_dir() . '/spiral.nnp');
$again = Model::load(sys_get_temp_dir() . '/spiral.nnp');   // any engine, or the C++ library, or Network::load() to train more
print_r($again->predict([[0.2, -0.5]]));
