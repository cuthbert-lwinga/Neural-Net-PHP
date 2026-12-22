<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * Reads .nnp files (docs/FORMAT.md): a JSON header plus named float32 tensors.
 * Checks the magic, version, sizes and the blob's CRC-32 before anything is used, like the C++ reader.
 */
final class NnpFile
{
    private const MAGIC = 'NNPF';
    private const LEGACY_MAGIC = 'GLNN';   // files from before the rename
    private const VERSION = 1;
    private const MAX_HEADER = 1 << 30;

    /** @var array<string, mixed> header without the tensor table */
    public array $header;
    /** @var array<string, array{shape: int[], offset: int, nbytes: int}> */
    private array $table = [];
    private string $path;
    private int $blobStart;

    private function __construct()
    {
    }

    public static function open(string $path, bool $verify = true): self
    {
        if (PHP_INT_SIZE < 8) {
            throw new NeuralNetException('Neural-Net-PHP needs 64-bit PHP');
        }
        $f = @fopen($path, 'rb');
        if ($f === false) {
            throw new NeuralNetException("nnp: $path: cannot open");
        }
        try {
            $size = fstat($f)['size'];
            $pre = fread($f, 16);
            if ($pre === false || strlen($pre) < 16) {
                throw new NeuralNetException("nnp: $path: too short to be a .nnp file");
            }
            $magic = substr($pre, 0, 4);
            if ($magic !== self::MAGIC && $magic !== self::LEGACY_MAGIC) {
                throw new NeuralNetException("nnp: $path: not a .nnp file (bad magic)");
            }
            $version = unpack('V', $pre, 4)[1];
            if ($version < 1 || $version > self::VERSION) {
                throw new NeuralNetException("nnp: $path: format version $version is newer than this reader (" . self::VERSION . ')');
            }
            $headerLen = unpack('P', $pre, 8)[1];
            if ($headerLen < 2 || $headerLen > self::MAX_HEADER || 16 + $headerLen > $size) {
                throw new NeuralNetException("nnp: $path: header length is invalid");
            }
            $text = fread($f, $headerLen);
            try {
                $header = json_decode((string) $text, true, 512, JSON_THROW_ON_ERROR);
            } catch (\JsonException $e) {
                throw new NeuralNetException("nnp: $path: header is not valid JSON: " . $e->getMessage());
            }
            if (!is_array($header) || !isset($header['tensors'], $header['blob_size'])) {
                throw new NeuralNetException("nnp: $path: header has no tensor table");
            }
            $file = new self();
            $file->path = $path;
            $file->blobStart = (16 + $headerLen + 63) & ~63;
            $blobSize = (int) $header['blob_size'];
            if ($file->blobStart + $blobSize !== $size) {
                throw new NeuralNetException("nnp: $path: file size doesn't match the header (truncated or damaged)");
            }
            foreach ($header['tensors'] as $name => $t) {
                $shape = array_map('intval', $t['shape']);
                $count = array_product($shape);
                $offset = (int) $t['offset'];
                $nbytes = (int) $t['nbytes'];
                if (($t['dtype'] ?? 'float32') !== 'float32' || $nbytes !== 4 * $count || $offset < 0 || $offset + $nbytes > $blobSize) {
                    throw new NeuralNetException("nnp: $path: tensor \"$name\" has a bad entry");
                }
                $file->table[$name] = ['shape' => $shape, 'offset' => $offset, 'nbytes' => $nbytes];
            }
            if ($verify && isset($header['blob_crc32'])) {
                fseek($f, $file->blobStart);
                $ctx = hash_init('crc32b');
                $left = $blobSize;
                while ($left > 0) {
                    $chunk = fread($f, min($left, 1 << 22));
                    if ($chunk === false || $chunk === '') {
                        throw new NeuralNetException("nnp: $path: read failed");
                    }
                    hash_update($ctx, $chunk);
                    $left -= strlen($chunk);
                }
                if (hexdec(hash_final($ctx)) !== (int) $header['blob_crc32']) {
                    throw new NeuralNetException("nnp: $path: checksum mismatch (the file is damaged)");
                }
            }
            unset($header['tensors'], $header['blob_size'], $header['blob_crc32']);
            $file->header = $header;
            return $file;
        } finally {
            fclose($f);
        }
    }

    public function has(string $name): bool
    {
        return isset($this->table[$name]);
    }

    /** @return int[] */
    public function shape(string $name): array
    {
        return $this->entry($name)['shape'];
    }

    /** Raw little-endian float32 bytes of a tensor. */
    public function bytes(string $name): string
    {
        $e = $this->entry($name);
        if ($e['nbytes'] === 0) {
            return '';
        }
        $data = file_get_contents($this->path, false, null, $this->blobStart + $e['offset'], $e['nbytes']);
        if ($data === false || strlen($data) !== $e['nbytes']) {
            throw new NeuralNetException("nnp: {$this->path}: read failed");
        }
        return $data;
    }

    /** @return float[] the tensor's values, 0-indexed */
    public function floats(string $name): array
    {
        $bytes = $this->bytes($name);
        return $bytes === '' ? [] : array_values(unpack('g*', $bytes));
    }

    public function tensor(string $name): Tensor
    {
        return new Tensor($this->shape($name), $this->floats($name));
    }

    /** @return array{shape: int[], offset: int, nbytes: int} */
    private function entry(string $name): array
    {
        if (!isset($this->table[$name])) {
            throw new NeuralNetException("nnp: {$this->path}: file has no tensor \"$name\"");
        }
        return $this->table[$name];
    }
}
