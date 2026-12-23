<?php

declare(strict_types=1);

/*
 * Neural-Net-PHP tests: every zoo model's test vectors (made by PyTorch) on both engines.
 *
 *   php php/tests/run.php [--small] [--engine=php|cpp|both] [--php-samples=2]
 *
 * Models and test files come from NEURALNET_MODELS (or the default model folder) and are downloaded
 * if missing. --small skips the three big text encoders (700 MB). Exit code 1 on any failure.
 */

require __DIR__ . '/../autoload.php';

use NeuralNetPHP\Model;
use NeuralNetPHP\NeuralNet;
use NeuralNetPHP\Php\Image;
use NeuralNetPHP\Php\NnpFile;
use NeuralNetPHP\Php\Tensor;
use NeuralNetPHP\Turbo;
use NeuralNetPHP\Zoo;

$opts = getopt('', ['small', 'engine:', 'php-samples:', 'only:']);
$small = isset($opts['small']);
$phpSamples = (int) ($opts['php-samples'] ?? 2);
$only = isset($opts['only']) ? explode(',', $opts['only']) : null;
$engines = match ($opts['engine'] ?? 'both') {
    'php' => ['php'],
    'cpp' => ['cpp'],
    default => Turbo::available() ? ['cpp', 'php'] : ['php'],
};
$big = ['toxicity', 'minilm_l6', 'bge_small_en'];

$failures = 0;
$report = static function (bool $ok, string $what) use (&$failures): void {
    if (!$ok) {
        $failures++;
    }
    echo ($ok ? '  ok    ' : '  FAIL  ') . $what . "\n";
};

$info = NeuralNet::engineInfo();
printf("Neural-Net-PHP %s, PHP %s, %s, turbo: %s, JIT: %s\nmodels: %s\n\n", NeuralNet::VERSION, PHP_VERSION, $info['platform'],
    $info['library'] ? 'on (' . basename(dirname($info['library'])) . ')' : 'off (' . $info['reason'] . ')', $info['jit'] ? 'on' : 'off', Zoo::modelDir());
if (in_array('cpp', $engines, true) && !Turbo::available()) {
    echo "turbo was requested but is off: " . Turbo::reason() . "\n";
    exit(1);
}

// Downloads a model plus its test files if they're missing.
$fetch = static function (string $name): string {
    $m = Zoo::entry($name);
    $model = Zoo::path($name);
    foreach ($m['tests'] ?? [] as $t) {
        $p = Zoo::modelDir() . '/' . $t['file'];
        if (!is_file($p) || filesize($p) !== (int) $t['size']) {
            Zoo::download($t['url'], $p, $t['sha256'], (int) $t['size']);
        }
    }
    return $model;
};

$maxDiff = static function (array $a, array $b): float {
    $d = 0.0;
    foreach ($a as $i => $v) {
        $d = max($d, abs($v - ($b[$i] ?? INF)));
    }
    return $d;
};

$rows = static function (Tensor $t, int $n): Tensor {
    $per = intdiv(count($t->data), max(1, $t->shape[0]));
    $s = $t->shape;
    $s[0] = min($n, $t->shape[0]);
    return new Tensor($s, array_slice($t->data, 0, $s[0] * $per));
};

foreach (array_keys(Zoo::models()) as $name) {
    if (($small && in_array($name, $big, true)) || ($only && !in_array($name, $only, true))) {
        continue;
    }
    $path = $fetch($name);
    $dir = dirname($path);
    $entry = Zoo::entry($name);
    foreach ($engines as $engine) {
        echo "$name [$engine]\n";
        $t0 = microtime(true);
        $model = Model::load($path, $engine);
        $limit = $engine === 'php' ? $phpSamples : PHP_INT_MAX;
        foreach ($entry['tests'] ?? [] as $t) {
            if (!str_ends_with($t['file'], '.nnp')) {
                continue;
            }
            $tv = NnpFile::open($dir . '/' . $t['file']);
            $h = $tv->header;
            $tol = (float) ($h['tolerance'] ?? 1e-4);
            $kind = $h['kind'] ?? (isset($h['texts']) ? 'text' : 'plain');
            $label = basename($t['file']);
            switch ($kind) {
                case 'plain':
                    $x = $rows($tv->tensor($h['input']), $limit);
                    $exp = $tv->tensor($h['expected'] ?? 'expected');
                    $y = $model->predictFlat($x->data, $x->shape);
                    $d = $maxDiff($y['data'], $exp->data);
                    $report($d <= $tol, sprintf('%s: %d samples, max diff %.2e (tolerance %.0e)', $label, $x->shape[0], $d, $tol));
                    break;
                case 'text':
                    $texts = $h['texts'];
                    if ($tv->has('expected_ids')) {
                        $want = $tv->tensor('expected_ids');
                        $ids = (new \NeuralNetPHP\Php\Tokenizer(NnpFile::open($path, false)->header['tokenizer']))->encodeBatch($texts);
                        $same = $ids->shape === $want->shape && array_map('intval', $ids->data) === array_map('intval', $want->data);
                        if ($engine === 'cpp') {   // the C++ tokenizer, through the turbo
                            foreach ($texts as $i => $text) {
                                $row = array_map('intval', array_slice($want->data, $i * $want->shape[1], $want->shape[1]));
                                $mine = $model->tokenize($text);
                                $same = $same && $mine === array_slice($row, 0, count($mine));
                            }
                        }
                        $report($same, "$label: token ids of " . count($texts) . ' texts identical to Python');
                    }
                    $n = min($limit, count($texts));
                    $y = $model->backend()->text(array_slice($texts, 0, $n));
                    $exp = $tv->tensor($h['expected'] ?? 'expected');
                    $per = intdiv(count($exp->data), $exp->shape[0]);
                    $d = $maxDiff($y['data'], array_slice($exp->data, 0, $n * $per));
                    $report(count($y['data']) === $n * $per && $d <= $tol, sprintf('%s: %d texts, max diff %.2e (tolerance %.0e)', $label, $n, $d, $tol));
                    break;
                case 'detections':
                    $x = $rows($tv->tensor($h['input']), $limit);
                    $y = $model->predictFlat($x->data, $x->shape);
                    $expOut = $tv->tensor('expected_output');
                    $d = $maxDiff($y['data'], $expOut->data);
                    $report($d <= $tol, sprintf('%s: raw outputs of %d images, max diff %.2e (tolerance %.0e)', $label, $x->shape[0], $d, $tol));
                    $K = (int) ($h['keypoints'] ?? 0);
                    $want = $tv->tensor('expected_detections');
                    $width = 7 + 2 * $K;
                    $per = intdiv(count($y['data']), $y['shape'][0]);
                    $got = [];
                    for ($img = 0; $img < $x->shape[0]; $img++) {
                        $out = new Tensor([1, $y['shape'][1], $y['shape'][2]], array_slice($y['data'], $img * $per, $per));
                        foreach (Image::decodeDetections($out, (float) $h['conf'], (float) $h['iou'], (int) ($h['max_det'] ?? 300), $K) as $e) {
                            $got[] = array_merge([$img, $e['x1'], $e['y1'], $e['x2'], $e['y2'], $e['score'], $e['cls']], $e['kp']);
                        }
                    }
                    $wantRows = [];
                    for ($r = 0; $r < $want->shape[0]; $r++) {
                        $row = array_slice($want->data, $r * $width, $width);
                        if ((int) $row[0] < $x->shape[0]) {
                            $wantRows[] = $row;
                        }
                    }
                    $same = count($got) === count($wantRows);
                    $worst = 0.0;
                    foreach ($wantRows as $k => $w) {
                        if (!$same) {
                            break;
                        }
                        $same = (int) $got[$k][0] === (int) $w[0] && (int) $got[$k][6] === (int) $w[6];
                        for ($c = 1; $c < $width; $c++) {
                            if ($c !== 6) {
                                $worst = max($worst, abs($got[$k][$c] - $w[$c]));
                            }
                        }
                    }
                    $boxTol = (float) ($h['box_tolerance'] ?? 0.01);
                    $report($same && $worst <= $boxTol, sprintf('%s: %d boxes after NMS (Python: %d), max diff %.2e (tolerance %.0e)', $label, count($got), count($wantRows), $worst, $boxTol));
                    break;
                case 'preprocess':
                    if ($engine !== 'php') {
                        break;   // the C++ side is covered by `neuralnet check`
                    }
                    $md = $model->metadata();
                    $cfg = ($md['detection'] ?? $md['classify'] ?? $md['textlines'])['preprocess'];
                    [$x] = Image::preprocess(Image::load($dir . '/' . $h['image']), $cfg);
                    $exp = $tv->tensor($h['expected'] ?? 'expected');
                    $d = $maxDiff($x->data, $exp->data);
                    $report($x->shape === $exp->shape && $d <= $tol, sprintf('%s: image -> [%s], max diff %.2e (tolerance %.0e)', $label, implode(', ', $x->shape), $d, $tol));
                    break;
                case 'ocr':
                    $bad = 0;
                    $images = array_slice($h['images'], 0, $engine === 'php' ? max(2, $limit) : PHP_INT_MAX);
                    foreach ($images as $i => $file) {
                        $r = $model->readText($dir . '/' . $file);
                        if ($r['text'] !== $h['expected_texts'][$i] || abs($r['confidence'] - $h['expected_confidence'][$i]) > (float) ($h['confidence_tolerance'] ?? 1e-3) + 1e-4) {
                            $bad++;
                            echo "        read \"{$r['text']}\" ({$r['confidence']}), expected \"{$h['expected_texts'][$i]}\" ({$h['expected_confidence'][$i]})\n";
                        }
                    }
                    $report($bad === 0, "$label: " . count($images) . " images, $bad texts differ from Python");
                    break;
                case 'textlines':
                    $bad = 0;
                    $worstBox = $worstScore = 0.0;
                    $images = array_slice($h['images'], 0, $engine === 'php' ? max(1, min($limit, 2)) : PHP_INT_MAX);
                    foreach ($images as $i => $file) {
                        $got = $model->textLines($dir . '/' . $file);
                        $want = $h['expected_boxes'][$i];
                        if (count($got) !== count($want)) {
                            $bad++;
                            echo "        $file: found " . count($got) . ' lines, Python found ' . count($want) . "\n";
                            continue;
                        }
                        foreach ($want as $k => $w) {
                            for ($c = 0; $c < 4; $c++) {
                                $worstBox = max($worstBox, abs($got[$k]['box'][$c] - $w[$c]));
                            }
                            $worstScore = max($worstScore, abs($got[$k]['score'] - $w[4]));
                        }
                    }
                    $boxTol = (float) ($h['box_tolerance'] ?? 0.5) + 0.05;   // + rounding to 0.1 px
                    $scoreTol = (float) ($h['score_tolerance'] ?? 1e-3) + 1e-4;
                    $report($bad === 0 && $worstBox <= $boxTol && $worstScore <= $scoreTol, sprintf('%s: %d images, %d line counts differ, max box diff %.2f px, max score diff %.1e',
                        $label, count($images), $bad, $worstBox, $worstScore));
                    break;
            }
        }
        printf("        (%.1f s)\n", microtime(true) - $t0);
    }
}

// Both engines must give the same answers through the public API.
if (count($engines) === 2) {
    echo "engines agree\n";
    NeuralNet::setModelDir(Zoo::modelDir());
    $dir = Zoo::modelDir();
    $answers = [];
    foreach ($engines as $engine) {
        NeuralNet::useEngine($engine);
        $a = [];
        if (!$only || in_array('spam', $only, true)) {
            $a['spam'] = NeuralNet::spam()->score(['WINNER! You have won a 1000 cash prize. Call 09061701461 to claim now', 'see you at lunch']);
        }
        if (!$only || in_array('lang_id', $only, true)) {
            $a['language'] = NeuralNet::language()->scores('Wo ist der Bahnhof?', 3);
        }
        if (!$only || in_array('blazeface', $only, true)) {
            $a['faces'] = array_map(static fn ($d) => $d->toArray(), NeuralNet::faces()->detect("$dir/blazeface_astronaut.png"));
        }
        if (!$only || in_array('doodle', $only, true)) {
            $a['doodle'] = NeuralNet::doodle()->guess("$dir/doodle_sample.png");
        }
        if (!$only || in_array('photo_quality', $only, true)) {
            $a['photo'] = NeuralNet::photoQuality()->scores("$dir/photo_quality_coffee.png");
        }
        if (!$only || in_array('ocr_line', $only, true)) {
            $a['ocr'] = NeuralNet::ocr()->read("$dir/ocr_line_sample_1.png");
        }
        if ((!$only || in_array('textlines', $only, true)) && is_file("$dir/textlines_sample_0.png") && is_file("$dir/textlines.nnp")) {
            $a['lines'] = NeuralNet::ocr()->findLines("$dir/textlines_sample_0.png");
        }
        $answers[$engine] = $a;
    }
    $close = static function ($x, $y) use (&$close): bool {
        if (is_array($x) && is_array($y)) {
            if (array_keys($x) !== array_keys($y)) {
                return false;
            }
            foreach ($x as $k => $v) {
                if (!$close($v, $y[$k])) {
                    return false;
                }
            }
            return true;
        }
        return is_float($x) || is_float($y) ? abs((float) $x - (float) $y) <= 0.15 + 1e-3 * abs((float) $x) : $x === $y;
    };
    foreach ($answers['cpp'] as $task => $v) {
        $report($close($v, $answers['php'][$task]), "$task: " . json_encode($v, JSON_UNESCAPED_UNICODE));
    }
}

// Helpers built on the models: tagger, duplicates, vector index, face blur / smart crop.
$want = static fn (string $m) => !($small && in_array($m, $big, true)) && (!$only || in_array($m, $only, true));
NeuralNet::setModelDir(Zoo::modelDir());
NeuralNet::useEngine($engines[0]);
if ($want('minilm_l6')) {
    echo "helpers [{$engines[0]}]\n";
    $t = NeuralNet::tagger([
        'billing' => 'a question about payment, charges, invoices or my credit card',
        'bug' => 'the app is broken, crashes, shows an error or does not work',
        'refund' => 'I want my money back or to cancel and get a refund',
        'account' => 'trouble logging in, password reset or changing my email',
    ]);
    $tags = array_column($t->tagMany(['you charged me twice this month??', 'app keeps closing when I open the camera',
        'I forgot my password and the reset email never came', 'please cancel my subscription and return the money']), 'tag');
    $report($tags === ['billing', 'bug', 'account', 'refund'] && $t->tag('hello')['unsure'], 'tagger: 4 tickets tagged right, "hello" unsure');
    $d = NeuralNet::embeddings()->duplicates(['a' => 'How do I reset my password?', 'b' => 'how can I reset my password', 'c' => 'What time is it?'], 0.9);
    $report(count($d) === 1 && $d[0][0] === 'a' && $d[0][1] === 'b', 'duplicates: finds the one repeated question');
    $ix = NeuralNet::embeddings()->index();
    $ix->addMany(['pw' => 'How do I reset my password?', 'inv' => 'Where can I download my invoice?']);
    $ix->add('mail', 'Can I change my email address?', ['url' => '/help/email']);
    $file = tempnam(sys_get_temp_dir(), 'nnvi');
    $ix->save($file);
    $ix2 = \NeuralNetPHP\VectorIndex::open($file, NeuralNet::embeddings());
    @unlink($file);
    $hit = $ix2->searchWithPayload('update my e-mail', 1)[0] ?? [];
    $report($ix2->count() === 3 && array_key_first($ix2->search('forgot my login', 1)) === 'pw' && ($hit['payload']['url'] ?? '') === '/help/email',
        'vector index: save, open, search, payloads');
}
if ($want('blazeface') && extension_loaded('gd')) {
    $dir = Zoo::modelDir();
    $faces = NeuralNet::faces();
    $orig = imagecreatefrompng("$dir/blazeface_astronaut.png");
    $blurred = $faces->blur($orig);
    $box = $faces->detect($orig)[0]->box;
    // Detail = mean difference between neighbouring pixels inside the face box (edges, eyes, mouth).
    $detail = static function (\GdImage $im) use ($box): float {
        $sum = 0;
        $n = 0;
        for ($y = (int) $box[1]; $y < (int) $box[3]; $y++) {
            for ($x = (int) $box[0]; $x < (int) $box[2] - 1; $x++) {
                $sum += abs((imagecolorat($im, $x, $y) >> 8 & 255) - (imagecolorat($im, $x + 1, $y) >> 8 & 255));
                $n++;
            }
        }
        return $sum / max(1, $n);
    };
    $before = $detail($orig);
    $after = $detail($blurred);
    $report($after < 0.5 * $before && imagecolorat($blurred, 5, 500) === imagecolorat($orig, 5, 500),
        sprintf('faces: blur removes %d%% of the face detail, rest of the image untouched', 100 - (int) round(100 * $after / $before)));
    $crop = $faces->smartCrop($orig, 200, 300);
    $report(imagesx($crop) === 200 && imagesy($crop) === 300 && count($faces->detect($crop)) === 1, 'faces: smart crop keeps the face in frame');
}

// MRZ parsing (no model): the ICAO 9303 specimens, plus OCR-style damage.
if (!$only || in_array('mrz', $only, true)) {
    echo "mrz\n";
    $Mrz = \NeuralNetPHP\Tasks\Mrz::class;
    $td3 = ['P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<', 'L898902C36UTO7408122F1204159ZE184226B<<<<<10'];
    $r = $Mrz::parse($td3);
    $report($r['format'] === 'TD3' && $r['valid'] && $r['surname'] === 'ERIKSSON' && $r['given_names'] === 'ANNA MARIA'
        && $r['document_number'] === 'L898902C3' && $r['birth_date'] === '1974-08-12' && $r['expiry_date'] === '2012-04-15' && $r['sex'] === 'F',
        'TD3 passport specimen parses, all check digits pass');
    $r = $Mrz::parse(['I<UTOD231458907<<<<<<<<<<<<<<<', '7408122F1204159UTO<<<<<<<<<<<6', 'ERIKSSON<<ANNA<MARIA<<<<<<<<<<']);
    $report($r['format'] === 'TD1' && $r['valid'] && $r['document_number'] === 'D23145890', 'TD1 ID card specimen parses');
    $r = $Mrz::parse(['I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<', 'D231458907UTO7408122F1204159<<<<<<<6']);
    $report($r['format'] === 'TD2' && $r['valid'], 'TD2 specimen parses');
    $r = $Mrz::find(['Some header', 'P<UT0ERIKSS0N<<ANNA<MARIA<<<<<<<<<<<<<<<', 'l898902C36UT074O8122F12O4159ZE184226B<<<<<1O', 'footer']);
    $report($r !== null && $r['valid'] && $r['surname'] === 'ERIKSSON' && $r['issuer'] === 'UTO', 'misreads (0/O, dropped fillers, lowercase) are repaired');
    $r = $Mrz::parse([$td3[0], 'L898902C36UTO7408122F1204169ZE184226B<<<<<10']);
    $report(!$r['valid'] && !$r['checks']['expiry_date'], 'a wrong digit fails its check digit');
    $r = $Mrz::parse([$td3[0], 'L898902C36UTO7408122F1204159ZE184226B<<<<<19']);
    $report($r['valid'] && ($r['repaired']['composite_digit']['expected'] ?? '') === '0', 'TD3: a misread final digit is repaired when every field checks');
    $rows = \NeuralNetPHP\Tasks\Ocr::rows([['box' => [200, 10, 260, 30], 't' => 'b'], ['box' => [0, 12, 120, 31], 't' => 'a'], ['box' => [0, 50, 90, 70], 't' => 'c']]);
    $report(array_map(static fn ($r) => implode('', array_column($r, 't')), $rows) === ['ab', 'c'], 'ocr rows: pieces on one row are joined left to right');
}

// LightGBM in PHP vs LightGBM itself (expected.json was made by lightgbm 4.6 predict()).
if (!$only || in_array('lightgbm', $only, true)) {
    echo "lightgbm\n";
    $cases = json_decode((string) file_get_contents(__DIR__ . '/lightgbm/expected.json'), true);
    foreach ($cases as $name => $c) {
        $m = \NeuralNetPHP\Trees\LightGbm::load(__DIR__ . "/lightgbm/$name.txt");
        $d = 0.0;
        foreach ($m->predictMany($c['X']) as $i => $p) {
            foreach ((array) $p as $k => $v) {
                $d = max($d, abs($v - ((array) $c['y'][$i])[$k]));
            }
        }
        $report($d < 1e-9, sprintf('%s (%s, %d trees): %d rows, max diff %.1e', $name, $m->objective(), $m->numTrees(), count($c['X']), $d));
    }
}

echo $failures === 0 ? "\nPASSED\n" : "\nFAILED: $failures check(s)\n";
exit($failures === 0 ? 0 : 1);
