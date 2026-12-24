<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/**
 * The C++ turbo: Neural-Net-PHP's C++ library, called through PHP's built-in FFI.
 * No PHP extension to compile, no php-cpp. If the library or FFI isn't available, everything still
 * works on the pure-PHP engine; reason() says why turbo is off.
 *
 * Where the library is looked for, first match wins:
 *   1. NeuralNet::setLibrary($path) or the NEURALNET_LIB environment variable
 *   2. php/lib/<platform>/ inside the package (a build from source: `make php-turbo`)
 *   3. <model dir>/lib/<version>/<platform>/ (what `vendor/bin/neuralnet turbo` downloads)
 * On PHP-FPM with ffi.enable=preload, add php/preload.php to opcache.preload (see README).
 */
final class Turbo
{
    /** Library version this PHP code is written against (major.minor must match). */
    public const VERSION = '0.6.0';
    public const SCOPE = 'NEURALNET';

    /** The C declarations PHP needs (a copy of include/neuralnet/c_api.h without comments). */
    public const CDEF = <<<'C'
        typedef struct nn_model nn_model;
        const char* nn_version(void);
        const char* nn_last_error(void);
        void nn_set_threads(int threads);
        nn_model* nn_load(const char* path);
        void nn_free(nn_model* model);
        const char* nn_info(nn_model* model);
        const float* nn_predict(nn_model* model, const float* input, const int64_t* shape, int ndim, int64_t* out_shape, int* out_ndim);
        const float* nn_text(nn_model* model, const char* texts, const int64_t* lengths, int count, int64_t* out_shape, int* out_ndim);
        const char* nn_tokenize(nn_model* model, const char* text, int64_t length);
        const char* nn_detect(nn_model* model, const char* image, size_t size, float conf, float iou);
        const char* nn_classify(nn_model* model, const char* image, size_t size, int top_k);
        const char* nn_ocr(nn_model* model, const char* image, size_t size);
        const char* nn_text_lines(nn_model* model, const char* image, size_t size);
        int nn_compile(nn_model* model, const char* spec_json);
        void nn_set_seed(uint64_t seed);
        const char* nn_train_epoch(nn_model* model, const float* x, const int64_t* xshape, int xndim, const float* y, const int64_t* yshape, int yndim, const int64_t* order, int64_t batch);
        const char* nn_evaluate(nn_model* model, const float* x, const int64_t* xshape, int xndim, const float* y, const int64_t* yshape, int yndim, int64_t batch);
        int nn_save(nn_model* model, const char* path);
        C;

    private static ?\FFI $ffi = null;
    private static bool $tried = false;
    private static string $reason = '';
    private static ?string $library = null;
    private static ?string $explicit = null;

    public static function setLibrary(?string $path): void
    {
        self::$explicit = $path;
        self::reset();
    }

    public static function reset(): void
    {
        self::$ffi = null;
        self::$tried = false;
        self::$reason = '';
        self::$library = null;
    }

    public static function available(): bool
    {
        return self::ffi() !== null;
    }

    /** Why turbo is off ('' when it's on). */
    public static function reason(): string
    {
        self::ffi();
        return self::$reason;
    }

    /** Path of the loaded library, or null. */
    public static function library(): ?string
    {
        self::ffi();
        return self::$library;
    }

    public static function ffi(): ?\FFI
    {
        if (self::$tried) {
            return self::$ffi;
        }
        self::$tried = true;
        if (!extension_loaded('ffi')) {
            self::$reason = 'the FFI extension is not installed (it ships with PHP 7.4+; enable ext-ffi)';
            return null;
        }
        $enable = strtolower((string) ini_get('ffi.enable'));
        if ($enable === '0' || $enable === 'off' || $enable === 'false' || $enable === '') {
            self::$reason = 'FFI is disabled (ffi.enable=0 in php.ini)';
            return null;
        }
        // Preloaded scope (PHP-FPM with ffi.enable=preload and php/preload.php in opcache.preload).
        try {
            $ffi = \FFI::scope(self::SCOPE);
            return self::accept($ffi, '(preloaded)');
        } catch (\Throwable) {
            // not preloaded; try loading directly below
        }
        if (in_array($enable, ['preload'], true) && PHP_SAPI !== 'cli') {
            self::$reason = 'ffi.enable=preload: add php/preload.php to opcache.preload, or set ffi.enable=1';
            return null;
        }
        $path = self::findLibrary();
        if ($path === null) {
            $explicit = self::$explicit ?? (getenv('NEURALNET_LIB') ?: null);
            self::$reason = $explicit !== null
                ? "library $explicit (from " . (self::$explicit !== null ? 'setLibrary' : 'NEURALNET_LIB') . ') does not exist'
                : 'no C++ library for ' . self::platform() . ' found (run: vendor/bin/neuralnet turbo)';
            return null;
        }
        try {
            $ffi = \FFI::cdef(self::CDEF, $path);
        } catch (\Throwable $e) {
            self::$reason = "couldn't load $path: " . $e->getMessage();
            return null;
        }
        return self::accept($ffi, $path);
    }

    private static function accept(\FFI $ffi, string $path): ?\FFI
    {
        $v = (string) $ffi->nn_version();
        if (self::minor($v) !== self::minor(self::VERSION)) {
            self::$reason = "library $path is version $v, this package needs " . self::VERSION;
            return null;
        }
        self::$library = $path;
        self::$reason = '';
        return self::$ffi = $ffi;
    }

    private static function minor(string $v): string
    {
        return implode('.', array_slice(explode('.', $v), 0, 2));
    }

    public static function findLibrary(): ?string
    {
        $explicit = self::$explicit ?? (getenv('NEURALNET_LIB') ?: null);
        if ($explicit !== null) {
            return is_file($explicit) ? $explicit : null;
        }
        $file = self::fileName();
        foreach (self::platformCandidates() as $platform) {
            foreach ([dirname(__DIR__) . "/lib/$platform/$file", Zoo::modelDir() . '/lib/' . self::VERSION . "/$platform/$file"] as $p) {
                if (is_file($p)) {
                    return $p;
                }
            }
        }
        return null;
    }

    public static function fileName(): string
    {
        return match (PHP_OS_FAMILY) {
            'Windows' => 'neuralnet.dll',
            'Darwin' => 'libneuralnet.dylib',
            default => 'libneuralnet.so',
        };
    }

    /** e.g. linux-x64, linux-musl-arm64, macos-arm64, windows-x64 */
    public static function platform(): string
    {
        $m = strtolower(php_uname('m'));
        $arch = in_array($m, ['x86_64', 'amd64'], true) ? 'x64' : (in_array($m, ['aarch64', 'arm64'], true) ? 'arm64' : $m);
        $os = match (PHP_OS_FAMILY) {
            'Windows' => 'windows',
            'Darwin' => 'macos',
            'Linux' => glob('/lib/ld-musl-*') ? 'linux-musl' : 'linux',
            default => strtolower(PHP_OS_FAMILY),
        };
        return "$os-$arch";
    }

    /** Best build first: the AVX2 build on x64 CPUs that have AVX2 + FMA, then the baseline. */
    public static function platformCandidates(): array
    {
        $p = self::platform();
        return str_ends_with($p, '-x64') && self::cpuHasAvx2() ? ["$p-avx2", $p] : [$p];
    }

    public static function cpuHasAvx2(): bool
    {
        if (PHP_OS_FAMILY === 'Linux' && is_readable('/proc/cpuinfo')) {
            $info = (string) @file_get_contents('/proc/cpuinfo', false, null, 0, 1 << 16);
            return (bool) preg_match('/^flags\s*:.*\bavx2\b/m', $info) && (bool) preg_match('/^flags\s*:.*\bfma\b/m', $info);
        }
        if (PHP_OS_FAMILY === 'Darwin' && function_exists('shell_exec')) {
            $f = strtoupper((string) @shell_exec('sysctl -n machdep.cpu.leaf7_features machdep.cpu.features 2>/dev/null'));
            return str_contains($f, 'AVX2') && str_contains($f, 'FMA');
        }
        return false;   // Windows and unknown: the baseline build is always safe
    }
}
