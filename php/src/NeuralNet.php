<?php

declare(strict_types=1);

namespace NeuralNetPHP;

use NeuralNetPHP\Tasks\Activity;
use NeuralNetPHP\Tasks\Doodle;
use NeuralNetPHP\Tasks\Embeddings;
use NeuralNetPHP\Tasks\Faces;
use NeuralNetPHP\Tasks\Language;
use NeuralNetPHP\Tasks\Ocr;
use NeuralNetPHP\Tasks\PhotoQuality;
use NeuralNetPHP\Tasks\Spam;
use NeuralNetPHP\Tasks\Mrz;
use NeuralNetPHP\Tasks\Tagger;
use NeuralNetPHP\Tasks\Toxicity;

/**
 * Neural-Net-PHP: pretrained neural networks in plain PHP, with an optional C++ turbo.
 *
 *   use NeuralNetPHP\NeuralNet;
 *
 *   NeuralNet::toxicity()->check('you are an idiot');      // ['toxicity' => 0.99, ...]
 *   NeuralNet::language()->detect('Wo ist der Bahnhof?');  // 'German'
 *   NeuralNet::faces()->detect('selfie.jpg');              // [Detection, ...]
 *   NeuralNet::engine();                                   // 'cpp' (turbo) or 'php'
 *
 * Models download on first use (checked with SHA-256) into NeuralNet::modelDir(), and each one is
 * loaded once per PHP process.
 */
final class NeuralNet
{
    public const VERSION = '0.5.0';

    /** @var array<string, Model> */
    private static array $loaded = [];
    private static string $engine = 'auto';

    // ------------------------------------------------------------------ the pretrained models

    public static function toxicity(): Toxicity
    {
        return new Toxicity(self::model('toxicity'));
    }

    public static function language(): Language
    {
        return new Language(self::model('lang_id'));
    }

    public static function spam(): Spam
    {
        return new Spam(self::model('spam'));
    }

    /** @param string $which 'minilm' (all-MiniLM-L6-v2, fast) or 'bge' (BGE small, better for search) */
    public static function embeddings(string $which = 'minilm'): Embeddings
    {
        $name = match ($which) {
            'minilm', 'minilm_l6' => 'minilm_l6',
            'bge', 'bge_small_en' => 'bge_small_en',
            default => throw new NeuralNetException("embeddings: unknown model \"$which\" (minilm, bge)"),
        };
        return new Embeddings(self::model($name));
    }

    /**
     * Sorts texts into your own tags without training: describe each tag in a few words.
     *
     * @param array<string, string>|string[] $labels tag => description (or a plain list of tags)
     * @param string $which embeddings model: 'minilm' or 'bge'
     */
    public static function tagger(array $labels, string $which = 'minilm'): Tagger
    {
        // The two models score on different scales: BGE bunches everything between ~0.45 and 0.85,
        // MiniLM spreads it from ~0 to 0.8, so the "unsure" cut-offs differ.
        $bge = str_starts_with($which, 'bge');
        return new Tagger(self::embeddings($which), $labels, $bge ? 0.02 : 0.05, $bge ? 0.55 : 0.2);
    }

    public static function faces(): Faces
    {
        return new Faces(self::model('blazeface'));
    }

    public static function ocr(): Ocr
    {
        return new Ocr(self::model('ocr_line'), static fn () => self::model('textlines'));
    }

    /** Passport / ID card machine-readable zone: names, numbers, dates, checked with the check digits. */
    public static function mrz(): Mrz
    {
        return new Mrz(self::ocr());
    }

    public static function photoQuality(): PhotoQuality
    {
        return new PhotoQuality(self::model('photo_quality'));
    }

    public static function doodle(): Doodle
    {
        return new Doodle(self::model('doodle'));
    }

    public static function activity(): Activity
    {
        return new Activity(self::model('har'));
    }

    /** A zoo model by its catalog name (models/zoo.json), loaded once and kept. */
    public static function model(string $name): Model
    {
        $key = $name . '@' . self::$engine;
        return self::$loaded[$key] ??= Model::load(Zoo::path($name));
    }

    /** Your own .nnp model (not cached; keep the object). */
    public static function load(string $path): Model
    {
        return Model::load($path);
    }

    // ------------------------------------------------------------------ engine

    /** The engine new models will use: "cpp" (turbo) or "php". */
    public static function engine(): string
    {
        return self::$engine === 'php' ? 'php' : (self::$engine === 'cpp' || Turbo::available() ? 'cpp' : 'php');
    }

    /**
     * 'auto' (default: turbo when available), 'cpp' (turbo or an error), or 'php' (always pure PHP).
     * Affects models loaded after the call.
     */
    public static function useEngine(string $engine): void
    {
        if (!in_array($engine, ['auto', 'cpp', 'php'], true)) {
            throw new NeuralNetException("engine must be auto, cpp or php, not \"$engine\"");
        }
        if ($engine === 'cpp' && !Turbo::available()) {
            throw new NeuralNetException('turbo is off: ' . Turbo::reason());
        }
        self::$engine = $engine;
    }

    /** @internal */
    public static function preferredEngine(): string
    {
        return self::$engine;
    }

    /** @return array{engine: string, library: ?string, platform: string, reason: string, jit: bool} */
    public static function engineInfo(): array
    {
        $jit = function_exists('opcache_get_status') && (opcache_get_status(false)['jit']['on'] ?? false);
        return [
            'engine' => self::engine(),
            'library' => Turbo::library(),
            'platform' => Turbo::platform(),
            'reason' => Turbo::reason(),
            'jit' => (bool) $jit,
        ];
    }

    /** Use the C++ library at this path (also: NEURALNET_LIB environment variable). */
    public static function setLibrary(?string $path): void
    {
        Turbo::setLibrary($path);
    }

    // ------------------------------------------------------------------ models on disk

    public static function setModelDir(string $dir): void
    {
        Zoo::setModelDir($dir);
    }

    public static function modelDir(): string
    {
        return Zoo::modelDir();
    }

    /** Download models ahead of time (for deploys, or servers without internet at request time). */
    public static function download(string ...$names): void
    {
        foreach ($names ?: array_keys(Zoo::models()) as $n) {
            Zoo::path($n);
        }
    }

    /** Turn off downloads during requests: a missing model then throws instead. */
    public static function autoDownload(bool $on): void
    {
        Zoo::setAutoDownload($on);
    }

    /** Catalog entry: title, license, attribution, source, size... */
    public static function about(string $name): array
    {
        return Zoo::entry($name);
    }

    /** Forget loaded models (frees their memory). */
    public static function unloadAll(): void
    {
        self::$loaded = [];
    }
}
