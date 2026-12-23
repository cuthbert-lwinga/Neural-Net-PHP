<?php
// Real outputs for tools/make_php_gifs.py: runs the PHP package on the demo inputs in DIR and
// prints them as JSON (plus face blur / smart-crop images saved into DIR). Nothing here is faked.
//
//   php tools/php_gif_data.php DIR > DIR/data.json      (NEURALNET_LIB=... for the turbo)

declare(strict_types=1);

spl_autoload_register(static function (string $c): void {
    $f = dirname(__DIR__) . '/php/src/' . str_replace(['NeuralNetPHP\\', '\\'], ['', '/'], $c) . '.php';
    if (is_file($f)) {
        require $f;
    }
});

use NeuralNetPHP\NeuralNet;

$dir = $argv[1] ?? die("usage: php tools/php_gif_data.php DIR\n");
$ms = static function (callable $fn, &$out): float {
    $fn();   // warm: the first call loads the model
    $t = microtime(true);
    $out = $fn();
    return round((microtime(true) - $t) * 1000, 1);
};
$data = ['engine' => NeuralNet::engineInfo()['engine']];

$t = $ms(fn () => NeuralNet::ocr()->readPage("$dir/receipt.png"), $lines);
$data['receipt'] = ['lines' => $lines, 'text' => NeuralNet::ocr()->text("$dir/receipt.png"), 'ms' => $t];

$t = $ms(fn () => NeuralNet::mrz()->read("$dir/passport.png"), $mrz);
$data['passport'] = ['mrz' => $mrz, 'lines' => NeuralNet::ocr()->findLines("$dir/passport.png"), 'ms' => $t];

$faces = NeuralNet::faces();
$t = $ms(fn () => $faces->detect("$dir/astronaut.png"), $found);
$data['faces'] = ['found' => array_map(static fn ($d) => $d->toArray(), $found), 'ms' => $t];
imagepng($faces->blur("$dir/astronaut.png"), "$dir/astronaut_blur.png");
imagepng($faces->blur("$dir/astronaut.png", 'pixelate'), "$dir/astronaut_pixelate.png");
imagepng($faces->smartCrop("$dir/astronaut.png", 160, 160), "$dir/astronaut_crop.png");

$labels = [
    'billing' => 'a question about payment, charges, invoices or my credit card',
    'bug'     => 'the app is broken, crashes, shows an error or does not work',
    'feature' => 'please add a new feature or option I would like',
    'account' => 'trouble logging in, password reset or changing my email',
    'praise'  => 'I love the app, thank you, it is great',
];
$messages = ['I was charged twice this month', 'app keeps closing when I open the camera', 'could you add a dark mode?',
             "can't get into my account after the reset", 'the new coach is brilliant, thanks!', 'hello'];
$tagger = NeuralNet::tagger($labels);
$t = $ms(fn () => $tagger->tagMany($messages), $tags);
$data['tagger'] = ['labels' => $labels, 'messages' => $messages, 'tags' => $tags, 'ms' => $t];

$docs = ['How do I cancel my subscription?', 'Resetting a forgotten password', 'Changing your daily calorie target',
         'Logging a workout without a plan', 'Exporting your data as CSV', 'Why is my step count missing?',
         'Scanning a barcode to log food', 'Deleting your account and data'];
$emb = NeuralNet::embeddings();
$data['search'] = ['docs' => $docs, 'queries' => []];
foreach (['i forgot my login', 'stop paying', 'track lunch from the package'] as $q) {
    $t = $ms(fn () => $emb->search($q, $docs, 3), $hits);
    $data['search']['queries'][] = ['q' => $q, 'hits' => $hits, 'ms' => $t];
}

echo json_encode($data, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE), "\n";
