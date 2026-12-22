<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/**
 * The pretrained models (models/zoo.json) and the turbo libraries (php/turbo.json): where they live
 * on disk, and downloading them with a SHA-256 check before anything is used.
 */
final class Zoo
{
    private static ?string $dir = null;
    private static bool $autoDownload = true;
    private static ?array $catalog = null;

    public static function setModelDir(string $dir): void
    {
        self::$dir = rtrim($dir, '/\\');
    }

    public static function setAutoDownload(bool $on): void
    {
        self::$autoDownload = $on;
    }

    /** Where models (and downloaded turbo libraries) are kept. */
    public static function modelDir(): string
    {
        if (self::$dir !== null) {
            return self::$dir;
        }
        if ($env = getenv('NEURALNET_MODELS')) {
            return rtrim($env, '/\\');
        }
        $candidates = [];
        if (PHP_OS_FAMILY === 'Windows' && ($l = getenv('LOCALAPPDATA'))) {
            $candidates[] = $l . '\\neural-net-php';
        }
        if ($x = getenv('XDG_CACHE_HOME')) {
            $candidates[] = $x . '/neural-net-php';
        }
        if (($h = getenv('HOME')) && is_dir($h)) {
            $candidates[] = $h . '/.cache/neural-net-php';
        }
        foreach ($candidates as $c) {
            if (is_dir($c) ? is_writable($c) : is_writable(self::existingParent($c))) {
                return $c;
            }
        }
        return rtrim(sys_get_temp_dir(), '/\\') . '/neural-net-php';
    }

    private static function existingParent(string $path): string
    {
        while (!is_dir($path) && dirname($path) !== $path) {
            $path = dirname($path);
        }
        return $path;
    }

    /** @return array<string, array> name => catalog entry */
    public static function models(): array
    {
        if (self::$catalog === null) {
            $file = dirname(__DIR__, 2) . '/models/zoo.json';
            $json = is_file($file) ? json_decode((string) file_get_contents($file), true) : null;
            if (!is_array($json) || !isset($json['models'])) {
                throw new NeuralNetException("model catalog $file is missing or damaged");
            }
            foreach ($json['models'] as $name => &$m) {
                $m['url'] ??= $json['base_url'] . $m['file'];
            }
            self::$catalog = $json['models'];
        }
        return self::$catalog;
    }

    public static function entry(string $name): array
    {
        return self::models()[$name] ?? throw new NeuralNetException(
            "no model called \"$name\" (known: " . implode(', ', array_keys(self::models())) . ')'
        );
    }

    /** Local path of a zoo model, downloading it first if needed (and allowed). */
    public static function path(string $name): string
    {
        $m = self::entry($name);
        $path = self::modelDir() . '/' . $m['file'];
        if (is_file($path) && filesize($path) === (int) $m['size']) {
            return $path;
        }
        if (!self::$autoDownload) {
            throw new NeuralNetException("model \"$name\" isn't downloaded; run: vendor/bin/neuralnet download $name");
        }
        self::download($m['url'], $path, $m['sha256'], (int) $m['size']);
        return $path;
    }

    /** Downloads the turbo library for this machine. Returns its path. */
    public static function downloadTurbo(): string
    {
        $manifest = dirname(__DIR__) . '/turbo.json';
        $json = is_file($manifest) ? json_decode((string) file_get_contents($manifest), true) : null;
        if (!is_array($json) || empty($json['builds'])) {
            throw new NeuralNetException('no prebuilt turbo libraries are listed in php/turbo.json; build from source with `make php-turbo`');
        }
        foreach (Turbo::platformCandidates() as $platform) {
            if (!isset($json['builds'][$platform])) {
                continue;
            }
            $b = $json['builds'][$platform];
            $path = self::modelDir() . '/lib/' . Turbo::VERSION . "/$platform/" . Turbo::fileName();
            if (!is_file($path) || hash_file('sha256', $path) !== $b['sha256']) {
                self::download($json['base_url'] . $b['file'], $path, $b['sha256'], (int) $b['size']);
            }
            Turbo::reset();
            return $path;
        }
        throw new NeuralNetException('no prebuilt turbo library for ' . Turbo::platform() . '; build from source with `make php-turbo`');
    }

    /** Streams $url to $dest, checking size and SHA-256 before moving it into place. */
    public static function download(string $url, string $dest, string $sha256, int $size, ?callable $progress = null): void
    {
        $dir = dirname($dest);
        if (!is_dir($dir) && !@mkdir($dir, 0775, true) && !is_dir($dir)) {
            throw new NeuralNetException("can't create $dir (set another folder with NeuralNet::setModelDir())");
        }
        $lock = fopen($dest . '.lock', 'c');
        if ($lock === false) {
            throw new NeuralNetException("can't write in $dir (set another folder with NeuralNet::setModelDir())");
        }
        flock($lock, LOCK_EX);   // another process may be downloading the same file
        try {
            if (is_file($dest) && filesize($dest) === $size && hash_file('sha256', $dest) === $sha256) {
                return;
            }
            $tmp = $dest . '.part';
            $out = fopen($tmp, 'wb');
            if ($out === false) {
                throw new NeuralNetException("can't write $tmp");
            }
            $ctx = hash_init('sha256');
            $done = 0;
            $write = static function (string $chunk) use ($out, $ctx, &$done, $size, $progress): int {
                fwrite($out, $chunk);
                hash_update($ctx, $chunk);
                $done += strlen($chunk);
                if ($progress) {
                    $progress($done, $size);
                }
                return strlen($chunk);
            };
            try {
                if (extension_loaded('curl')) {
                    $ch = curl_init($url);
                    curl_setopt_array($ch, [
                        CURLOPT_FOLLOWLOCATION => true,
                        CURLOPT_MAXREDIRS => 5,
                        CURLOPT_FAILONERROR => true,
                        CURLOPT_CONNECTTIMEOUT => 20,
                        CURLOPT_USERAGENT => 'neural-net-php',
                        CURLOPT_WRITEFUNCTION => static fn ($ch, string $chunk) => $write($chunk),
                    ]);
                    $ok = curl_exec($ch);
                    $err = curl_error($ch);
                    curl_close($ch);
                    if ($ok === false) {
                        throw new NeuralNetException("download failed: $url: $err");
                    }
                } else {
                    $in = @fopen($url, 'rb', false, stream_context_create(['http' => [
                        'follow_location' => 1, 'max_redirects' => 5, 'user_agent' => 'neural-net-php', 'timeout' => 60,
                    ]]));
                    if ($in === false) {
                        throw new NeuralNetException("download failed: $url (install the curl extension or enable allow_url_fopen)");
                    }
                    while (!feof($in)) {
                        $chunk = fread($in, 1 << 20);
                        if ($chunk === false) {
                            throw new NeuralNetException("download failed: $url");
                        }
                        $write($chunk);
                    }
                    fclose($in);
                }
            } finally {
                fclose($out);
            }
            $got = hash_final($ctx);
            if ($done !== $size || $got !== $sha256) {
                @unlink($tmp);
                throw new NeuralNetException("download of $url failed its check (size $done, expected $size; or SHA-256 mismatch)");
            }
            if (!@rename($tmp, $dest)) {
                @unlink($tmp);
                throw new NeuralNetException("can't move the download to $dest");
            }
        } finally {
            flock($lock, LOCK_UN);
            fclose($lock);
            @unlink($dest . '.lock');
        }
    }
}
