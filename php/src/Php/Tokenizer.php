<?php

declare(strict_types=1);

namespace NeuralNetPHP\Php;

use NeuralNetPHP\NeuralNetException;

/**
 * Text -> token ids, from a model file's "tokenizer" section. Same rules as src/tokenizer.cpp:
 *  - "wordpiece": Hugging Face's BertTokenizer (clean-up, CJK spacing, accent stripping, lower-casing,
 *    punctuation splits, greedy longest-match WordPiece with ## continuations);
 *  - "bytes": each UTF-8 byte becomes id byte + 1 (0 is padding).
 */
final class Tokenizer
{
    private string $type;
    public int $padId = 0;
    private int $minLength = 1;
    private int $maxLength;
    private bool $lowercase;
    // wordpiece only
    /** @var array<string, int> */
    private array $vocab = [];
    private bool $stripAccents = true;
    private bool $chinese = true;
    private string $unk = '[UNK]';
    private int $unkId = 0;
    private int $clsId = 0;
    private int $sepId = 0;

    public function __construct(array $cfg)
    {
        $this->type = (string) ($cfg['type'] ?? 'wordpiece');
        if ($this->type === 'bytes') {
            $this->maxLength = (int) ($cfg['max_length'] ?? 256);
            $this->minLength = (int) ($cfg['min_length'] ?? 1);
            $this->lowercase = (bool) ($cfg['lowercase'] ?? false);
            return;
        }
        if ($this->type !== 'wordpiece') {
            throw new NeuralNetException("tokenizer: unknown type \"{$this->type}\" (wordpiece, bytes)");
        }
        foreach ($cfg['vocab'] as $i => $piece) {
            $this->vocab[(string) $piece] ??= $i;
        }
        $this->lowercase = (bool) ($cfg['lowercase'] ?? true);
        $sa = $cfg['strip_accents'] ?? null;
        $this->stripAccents = $sa === null ? $this->lowercase : (bool) $sa;
        $this->chinese = (bool) ($cfg['tokenize_chinese_chars'] ?? true);
        $this->maxLength = (int) ($cfg['max_length'] ?? 512);
        $id = function (string $key, string $fallback) use ($cfg): int {
            $tok = (string) ($cfg[$key] ?? $fallback);
            return $this->vocab[$tok] ?? throw new NeuralNetException("tokenizer: $key \"$tok\" is not in the vocabulary");
        };
        $this->unk = (string) ($cfg['unk_token'] ?? '[UNK]');
        $this->unkId = $id('unk_token', '[UNK]');
        $this->clsId = $id('cls_token', '[CLS]');
        $this->sepId = $id('sep_token', '[SEP]');
        $this->padId = $id('pad_token', '[PAD]');
        if ($this->maxLength < 2) {
            throw new NeuralNetException('tokenizer: max_length must be >= 2');
        }
    }

    /** @return int[] token ids of one text ([CLS] pieces [SEP] for wordpiece) */
    public function encode(string $text): array
    {
        if ($this->type === 'bytes') {
            $ids = [];
            $n = min(strlen($text), $this->maxLength);
            for ($i = 0; $i < $n; $i++) {
                $c = ord($text[$i]);
                if ($this->lowercase && $c >= 65 && $c <= 90) {
                    $c += 32;
                }
                $ids[] = $c + 1;
            }
            return $ids;
        }
        $ids = [$this->clsId];
        foreach ($this->tokenize($text) as $p) {
            if (count($ids) + 1 >= $this->maxLength) {
                break;
            }
            $ids[] = $this->vocab[$p] ?? $this->unkId;
        }
        $ids[] = $this->sepId;
        return $ids;
    }

    /**
     * Several texts as one [batch, longest] tensor padded with the pad id.
     *
     * @param string[] $texts
     */
    public function encodeBatch(array $texts): Tensor
    {
        $all = [];
        $longest = $this->minLength;
        foreach ($texts as $t) {
            $ids = $this->encode((string) $t);
            $all[] = $ids;
            $longest = max($longest, count($ids));
        }
        $data = [];
        foreach ($all as $ids) {
            foreach ($ids as $id) {
                $data[] = (float) $id;
            }
            for ($j = count($ids); $j < $longest; $j++) {
                $data[] = (float) $this->padId;
            }
        }
        return new Tensor([count($texts), $longest], $data);
    }

    /** @return string[] word pieces (no [CLS]/[SEP]) */
    public function tokenize(string $text): array
    {
        $words = [];
        $cur = '';
        foreach (self::decodeUtf8($text) as $c) {
            if ($c === 0 || $c === 0xFFFD || self::isControl($c)) {
                continue;
            }
            if (self::isWhitespace($c)) {
                if ($cur !== '') {
                    $words[] = $cur;
                    $cur = '';
                }
                continue;
            }
            if ($this->chinese && self::isChinese($c)) {
                if ($cur !== '') {
                    $words[] = $cur;
                    $cur = '';
                }
                $words[] = self::utf8($c);
                continue;
            }
            if ($this->stripAccents) {
                if (self::isCombiningMark($c)) {
                    continue;
                }
                if ($c >= 0xAC00 && $c <= 0xD7A3) {   // Hangul syllable -> jamo, as NFD does
                    $i = $c - 0xAC00;
                    $cur .= self::utf8(0x1100 + intdiv($i, 588)) . self::utf8(0x1161 + intdiv($i % 588, 28));
                    if ($i % 28) {
                        $cur .= self::utf8(0x11A7 + $i % 28);
                    }
                    continue;
                }
                $base = self::stripAccent($c);
                if ($base !== 0) {
                    $c = $base;
                }
            }
            if ($this->lowercase) {
                $c = self::toLower($c);
            }
            if (self::isPunctuation($c)) {
                if ($cur !== '') {
                    $words[] = $cur;
                    $cur = '';
                }
                $words[] = self::utf8($c);
                continue;
            }
            $cur .= self::utf8($c);
        }
        if ($cur !== '') {
            $words[] = $cur;
        }
        $out = [];
        foreach ($words as $w) {
            foreach ($this->pieces($w) as $p) {
                $out[] = $p;
            }
        }
        return $out;
    }

    /** @return string[] */
    private function pieces(string $word): array
    {
        $chars = array_map(self::utf8(...), self::decodeUtf8($word));
        $n = count($chars);
        if ($n > 100) {
            return [$this->unk];
        }
        $out = [];
        $start = 0;
        while ($start < $n) {
            $end = $n;
            $found = null;
            while ($start < $end) {
                $sub = ($start > 0 ? '##' : '') . implode('', array_slice($chars, $start, $end - $start));
                if (isset($this->vocab[$sub])) {
                    $found = $sub;
                    break;
                }
                $end--;
            }
            if ($found === null) {
                return [$this->unk];
            }
            $out[] = $found;
            $start = $end;
        }
        return $out;
    }

    /**
     * UTF-8 to code points with the C++ reader's rules (bad sequences become U+FFFD).
     *
     * @return int[]
     */
    private static function decodeUtf8(string $s): array
    {
        $out = [];
        $n = strlen($s);
        for ($i = 0; $i < $n;) {
            $c = ord($s[$i]);
            $cp = 0xFFFD;
            $len = 1;
            if ($c < 0x80) {
                $cp = $c;
            } elseif (($c >> 5) === 0x6) {
                $len = 2;
                $cp = $c & 0x1F;
            } elseif (($c >> 4) === 0xE) {
                $len = 3;
                $cp = $c & 0x0F;
            } elseif (($c >> 3) === 0x1E) {
                $len = 4;
                $cp = $c & 0x07;
            }
            if ($len > 1) {
                if ($i + $len > $n) {
                    $cp = 0xFFFD;
                    $len = 1;
                } else {
                    for ($k = 1; $k < $len; $k++) {
                        $cc = ord($s[$i + $k]);
                        if (($cc >> 6) !== 0x2) {
                            $cp = 0xFFFD;
                            $len = $k;
                            break;
                        }
                        $cp = ($cp << 6) | ($cc & 0x3F);
                    }
                }
            }
            $out[] = $cp;
            $i += $len;
        }
        return $out;
    }

    /** One code point as UTF-8, written like the C++ (no validity checks, so it round-trips). */
    private static function utf8(int $cp): string
    {
        if ($cp < 0x80) {
            return chr($cp);
        }
        if ($cp < 0x800) {
            return chr(0xC0 | ($cp >> 6)) . chr(0x80 | ($cp & 0x3F));
        }
        if ($cp < 0x10000) {
            return chr(0xE0 | ($cp >> 12)) . chr(0x80 | (($cp >> 6) & 0x3F)) . chr(0x80 | ($cp & 0x3F));
        }
        return chr(0xF0 | (($cp >> 18) & 0x07)) . chr(0x80 | (($cp >> 12) & 0x3F)) . chr(0x80 | (($cp >> 6) & 0x3F)) . chr(0x80 | ($cp & 0x3F));
    }

    private static function in(int $c, int $a, int $b): bool
    {
        return $c >= $a && $c <= $b;
    }

    private static function isWhitespace(int $c): bool
    {
        return $c === 32 || $c === 9 || $c === 10 || $c === 13 || $c === 0x00A0 || $c === 0x1680 || self::in($c, 0x2000, 0x200A)
            || $c === 0x2028 || $c === 0x2029 || $c === 0x202F || $c === 0x205F || $c === 0x3000;
    }

    private static function isControl(int $c): bool
    {
        if ($c === 9 || $c === 10 || $c === 13) {
            return false;
        }
        return $c < 0x20 || self::in($c, 0x7F, 0x9F) || $c === 0x00AD || self::in($c, 0x0600, 0x0605) || $c === 0x061C || $c === 0x06DD
            || $c === 0x070F || $c === 0x180E || self::in($c, 0x200B, 0x200F) || self::in($c, 0x202A, 0x202E) || self::in($c, 0x2060, 0x2064)
            || self::in($c, 0x2066, 0x206F) || $c === 0xFEFF || self::in($c, 0xFFF9, 0xFFFB) || self::in($c, 0xD800, 0xDFFF) || self::in($c, 0xE000, 0xF8FF)
            || self::in($c, 0xF0000, 0x10FFFF) || self::in($c, 0xE0001, 0xE007F);
    }

    private const PUNCT_RANGES = [
        [0x00A1, 0x00A1], [0x00A7, 0x00A7], [0x00AB, 0x00AB], [0x00B6, 0x00B7], [0x00BB, 0x00BB], [0x00BF, 0x00BF],
        [0x037E, 0x037E], [0x0387, 0x0387], [0x055A, 0x055F], [0x0589, 0x058A], [0x05BE, 0x05BE], [0x05C0, 0x05C0],
        [0x05C3, 0x05C3], [0x05C6, 0x05C6], [0x05F3, 0x05F4], [0x0609, 0x060A], [0x060C, 0x060D], [0x061B, 0x061B],
        [0x061D, 0x061F], [0x066A, 0x066D], [0x06D4, 0x06D4], [0x0964, 0x0965], [0x0970, 0x0970], [0x0E4F, 0x0E4F],
        [0x0E5A, 0x0E5B], [0x2010, 0x2027], [0x2030, 0x2043], [0x2045, 0x2051], [0x2053, 0x205E], [0x207D, 0x207E],
        [0x208D, 0x208E], [0x2308, 0x230B], [0x2329, 0x232A], [0x2768, 0x2775], [0x27C5, 0x27C6], [0x27E6, 0x27EF],
        [0x2983, 0x2998], [0x29D8, 0x29DB], [0x29FC, 0x29FD], [0x2CF9, 0x2CFC], [0x2CFE, 0x2CFF], [0x2E00, 0x2E2E],
        [0x2E30, 0x2E4F], [0x3001, 0x3003], [0x3008, 0x3011], [0x3014, 0x301F], [0x3030, 0x3030], [0x303D, 0x303D],
        [0x30A0, 0x30A0], [0x30FB, 0x30FB], [0xFE10, 0xFE19], [0xFE30, 0xFE52], [0xFE54, 0xFE61], [0xFE63, 0xFE63],
        [0xFE68, 0xFE68], [0xFE6A, 0xFE6B], [0xFF01, 0xFF03], [0xFF05, 0xFF0A], [0xFF0C, 0xFF0F], [0xFF1A, 0xFF1B],
        [0xFF1F, 0xFF20], [0xFF3B, 0xFF3D], [0xFF3F, 0xFF3F], [0xFF5B, 0xFF5B], [0xFF5D, 0xFF5D], [0xFF5F, 0xFF65],
    ];

    private static function isPunctuation(int $c): bool
    {
        if (self::in($c, 33, 47) || self::in($c, 58, 64) || self::in($c, 91, 96) || self::in($c, 123, 126)) {
            return true;
        }
        if ($c < 0x80) {
            return false;
        }
        foreach (self::PUNCT_RANGES as [$a, $b]) {
            if ($c >= $a && $c <= $b) {
                return true;
            }
        }
        return false;
    }

    private static function isChinese(int $c): bool
    {
        return self::in($c, 0x4E00, 0x9FFF) || self::in($c, 0x3400, 0x4DBF) || self::in($c, 0x20000, 0x2A6DF) || self::in($c, 0x2A700, 0x2B73F)
            || self::in($c, 0x2B740, 0x2B81F) || self::in($c, 0x2B820, 0x2CEAF) || self::in($c, 0xF900, 0xFAFF) || self::in($c, 0x2F800, 0x2FA1F);
    }

    private static function isCombiningMark(int $c): bool
    {
        return self::in($c, 0x0300, 0x036F) || self::in($c, 0x0483, 0x0489) || self::in($c, 0x0591, 0x05BD) || $c === 0x05BF || self::in($c, 0x05C1, 0x05C2)
            || self::in($c, 0x05C4, 0x05C5) || $c === 0x05C7 || self::in($c, 0x0610, 0x061A) || self::in($c, 0x064B, 0x065F) || $c === 0x0670
            || self::in($c, 0x06D6, 0x06DC) || self::in($c, 0x06DF, 0x06E4) || self::in($c, 0x06E7, 0x06E8) || self::in($c, 0x06EA, 0x06ED) || $c === 0x0E31
            || self::in($c, 0x0E34, 0x0E3A) || self::in($c, 0x0E47, 0x0E4E) || self::in($c, 0x1AB0, 0x1AFF) || self::in($c, 0x1DC0, 0x1DFF)
            || self::in($c, 0x20D0, 0x20F0) || self::in($c, 0x3099, 0x309A) || self::in($c, 0x0900, 0x0902) || $c === 0x093A || $c === 0x093C
            || self::in($c, 0x0941, 0x0948) || $c === 0x094D || self::in($c, 0x0951, 0x0957) || self::in($c, 0x0962, 0x0963)
            || self::in($c, 0xFE00, 0xFE0F) || self::in($c, 0xFE20, 0xFE2F);
    }

    private const LATIN1 = 'AAAAAA.CEEEEIIII.NOOOOO..UUUUY..aaaaaa.ceeeeiiii.nooooo..uuuuy.y';
    private const EXT_A = 'AaAaAaCcCcCcCcDd..EeEeEeEeEeGgGgGgGgHh..IiIiIiIiI...JjKk.LlLlLl....NnNnNn...OoOoOo..RrRrRrSsSsSsSsTtTt..UuUuUuUuUuUuWwYyYZzZzZz.';
    private const EXT_ADD = 'ABBBCDDDDDEEEEEFGHHHHHIIKKKLLLLMMMNNNNOOOOPPRRRRSSSSSTTTTUUUUUVVWWWWWXXYZZZ';
    private const MAP = [
        0x01A0 => 0x4F, 0x01A1 => 0x6F, 0x01AF => 0x55, 0x01B0 => 0x75,
        0x0386 => 0x0391, 0x0388 => 0x0395, 0x0389 => 0x0397, 0x038A => 0x0399,
        0x038C => 0x039F, 0x038E => 0x03A5, 0x038F => 0x03A9,
        0x03AC => 0x03B1, 0x03AD => 0x03B5, 0x03AE => 0x03B7, 0x03AF => 0x03B9,
        0x03CC => 0x03BF, 0x03CD => 0x03C5, 0x03CE => 0x03C9,
        0x03CA => 0x03B9, 0x0390 => 0x03B9, 0x03CB => 0x03C5, 0x03B0 => 0x03C5,
        0x03AA => 0x0399, 0x03AB => 0x03A5,
        0x0419 => 0x0418, 0x0439 => 0x0438, 0x0401 => 0x0415, 0x0451 => 0x0435,
        0x0407 => 0x0406, 0x0457 => 0x0456, 0x040E => 0x0423, 0x045E => 0x0443,
    ];
    private const MAP2 = [
        0x1E96 => 0x68, 0x1E97 => 0x74, 0x1E98 => 0x77, 0x1E99 => 0x79, 0x01F0 => 0x6A,
        0x01E2 => 0x00C6, 0x01E3 => 0x00E6, 0x01FC => 0x00C6, 0x01FD => 0x00E6, 0x01FE => 0x00D8, 0x01FF => 0x00F8,
        0x0622 => 0x0627, 0x0623 => 0x0627, 0x0625 => 0x0627, 0x0624 => 0x0648, 0x0626 => 0x064A,
        0x06C0 => 0x06D5, 0x06C2 => 0x06C1, 0x06D3 => 0x06D2,
        0x3094 => 0x3046, 0x309E => 0x309D, 0x30F4 => 0x30A6, 0x30FE => 0x30FD,
        0x30F7 => 0x30EF, 0x30F8 => 0x30F0, 0x30F9 => 0x30F1, 0x30FA => 0x30F2,
    ];

    /** Base letter after NFD with the accent dropped, or 0 (src/tokenizer.cpp strip_accent). */
    private static function stripAccent(int $c): int
    {
        if (self::in($c, 0x00C0, 0x00FF)) {
            $b = self::LATIN1[$c - 0x00C0];
            return $b === '.' ? 0 : ord($b);
        }
        if (self::in($c, 0x0100, 0x017F)) {
            $b = self::EXT_A[$c - 0x0100];
            return $b === '.' ? 0 : ord($b);
        }
        if (isset(self::MAP[$c])) {
            return self::MAP[$c];
        }
        if (self::in($c, 0x1E00, 0x1E95)) {
            $b = ord(self::EXT_ADD[intdiv($c - 0x1E00, 2)]);
            return ($c % 2) ? $b + 32 : $b;
        }
        if (isset(self::MAP2[$c])) {
            return self::MAP2[$c];
        }
        if (self::in($c, 0x01CD, 0x01DC)) {
            return ord('AaIiOoUuUuUuUuUu'[$c - 0x01CD]);
        }
        if (self::in($c, 0x01DE, 0x01E1) || self::in($c, 0x01FA, 0x01FB)) {
            return ($c % 2) ? 0x61 : 0x41;
        }
        if (self::in($c, 0x01E6, 0x01ED)) {
            return ord('GgKkOoOo'[$c - 0x01E6]);
        }
        if ($c === 0x01F4 || $c === 0x01F5) {
            return $c === 0x01F4 ? 0x47 : 0x67;
        }
        if ($c === 0x01F8 || $c === 0x01F9) {
            return $c === 0x01F8 ? 0x4E : 0x6E;
        }
        if (self::in($c, 0x0200, 0x021B)) {
            $u = ord('AAEEIIOORRUUST'[intdiv($c - 0x0200, 2)]);
            return ($c % 2) ? $u + 32 : $u;
        }
        if ($c === 0x021E || $c === 0x021F) {
            return $c === 0x021E ? 0x48 : 0x68;
        }
        if (self::in($c, 0x0226, 0x0233)) {
            $u = ord('AEOOOOY'[intdiv($c - 0x0226, 2)]);
            return ($c % 2) ? $u + 32 : $u;
        }
        if (self::in($c, 0x304C, 0x3062) && $c % 2 === 0) {
            return $c - 1;
        }
        if ($c === 0x3065 || $c === 0x3067 || $c === 0x3069) {
            return $c - 1;
        }
        if (self::in($c, 0x3070, 0x307D)) {
            $k = ($c - 0x3070) % 3;
            if ($k !== 2) {
                return $c - 1 - $k;
            }
        }
        if (self::in($c, 0x30AC, 0x30C2) && $c % 2 === 0) {
            return $c - 1;
        }
        if ($c === 0x30C5 || $c === 0x30C7 || $c === 0x30C9) {
            return $c - 1;
        }
        if (self::in($c, 0x30D0, 0x30DD)) {
            $k = ($c - 0x30D0) % 3;
            if ($k !== 2) {
                return $c - 1 - $k;
            }
        }
        if (self::in($c, 0x1EA0, 0x1EF9)) {
            $upper = ($c % 2) === 0;
            $b = $c <= 0x1EB7 ? 'a' : ($c <= 0x1EC7 ? 'e' : ($c <= 0x1ECB ? 'i' : ($c <= 0x1EE3 ? 'o' : ($c <= 0x1EF1 ? 'u' : 'y'))));
            return ord($b) - ($upper ? 32 : 0);
        }
        return 0;
    }

    private static function toLower(int $c): int
    {
        if ($c >= 65 && $c <= 90) {
            return $c + 32;
        }
        if ($c < 0x80) {
            return $c;
        }
        if (self::in($c, 0x00C0, 0x00DE) && $c !== 0x00D7) {
            return $c + 32;
        }
        if (self::in($c, 0x0100, 0x0137) || self::in($c, 0x014A, 0x0177)) {
            return ($c % 2 === 0 && $c !== 0x0130) ? $c + 1 : ($c === 0x0130 ? 0x69 : $c);
        }
        if (self::in($c, 0x0139, 0x0148) || self::in($c, 0x0179, 0x017E)) {
            return ($c % 2 === 1) ? $c + 1 : $c;
        }
        if ($c === 0x0178) {
            return 0x00FF;
        }
        if ($c === 0x01A0 || $c === 0x01AF) {
            return $c + 1;
        }
        if (self::in($c, 0x0391, 0x03A9) && $c !== 0x03A2) {
            return $c + 32;
        }
        if ($c === 0x0386) {
            return 0x03AC;
        }
        if (self::in($c, 0x0388, 0x038A)) {
            return $c + 37;
        }
        if ($c === 0x038C) {
            return 0x03CC;
        }
        if ($c === 0x038E || $c === 0x038F) {
            return $c + 63;
        }
        if ($c === 0x03AA || $c === 0x03AB) {
            return $c + 32;
        }
        if (self::in($c, 0x0410, 0x042F)) {
            return $c + 32;
        }
        if (self::in($c, 0x0400, 0x040F)) {
            return $c + 80;
        }
        if (self::in($c, 0x0460, 0x0481) || self::in($c, 0x048A, 0x04BF) || self::in($c, 0x04D0, 0x052F)) {
            return $c % 2 === 0 ? $c + 1 : $c;
        }
        if (self::in($c, 0x1E00, 0x1E95) || self::in($c, 0x1EA0, 0x1EFF)) {
            return $c % 2 === 0 ? $c + 1 : $c;
        }
        if (self::in($c, 0xFF21, 0xFF3A)) {
            return $c + 32;
        }
        return $c;
    }
}
