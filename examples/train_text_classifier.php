<?php
// Your own text categories from a few examples: pretrained embeddings + a small network trained here.
//   php examples/train_text_classifier.php
require __DIR__ . '/../php/autoload.php';   // or vendor/autoload.php

use NeuralNetPHP\TextClassifier;

$examples = [
    'billing' => ['I was charged twice this month', 'please refund my last payment', 'my card was billed after I cancelled',
        'how do I update my credit card', 'the invoice amount is wrong', 'stop charging me', 'I want my money back',
        'why is there a fee on my statement', 'cancel my subscription and refund me', 'payment went through twice'],
    'bug' => ['the app crashes when I open it', 'login button does nothing', 'the page is blank after the update',
        'I get an error 500 when saving', 'pictures will not upload', 'it freezes on the loading screen',
        'notifications stopped working', 'the search returns nothing', 'dark mode makes the text invisible', 'sync keeps failing'],
    'praise' => ['love the new design', 'this app is fantastic', 'thank you for the quick fix', 'best tool I have used',
        'great job on the update', 'your support team is amazing', 'works perfectly now', 'so much faster than before',
        'really happy with it', 'five stars from me'],
];
$texts = $labels = [];
foreach ($examples as $label => $list) {
    foreach ($list as $t) {
        $texts[] = $t;
        $labels[] = $label;
    }
}

$clf = TextClassifier::train($texts, $labels, seed: 1);
foreach (['why did you take my money twice?', 'it shows a white screen and then closes', 'brilliant work, thanks!'] as $t) {
    $p = $clf->classify($t);
    printf("%-42s -> %-8s (%.0f%%)\n", $t, array_key_first($p), 100 * reset($p));
}
$clf->save(sys_get_temp_dir() . '/tickets.nnp');
echo 'saved; TextClassifier::load(...)->label("refund please") = ', TextClassifier::load(sys_get_temp_dir() . '/tickets.nnp')->label('refund please'), "\n";
