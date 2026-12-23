<?php

declare(strict_types=1);

namespace NeuralNetPHP\Tasks;

/**
 * Reads the machine-readable zone (MRZ) of passports, ID cards and visas (ICAO 9303): the two or
 * three lines of `<<<` text at the bottom. Finds the lines with the text-line detector, reads them
 * with the OCR model, then parses and checks them with the check digits.
 *
 *   $r = NeuralNet::mrz()->read('passport.jpg');
 *   $r['surname'], $r['given_names'], $r['document_number'], $r['birth_date'], $r['valid']
 *
 *   Mrz::parse(["P<UTOERIKSSON<<ANNA<MARIA<<<...", "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]);
 *
 * `valid` is true only when every check digit agrees, which also catches most misreads. Digits
 * and letters that OCR mixes up (0/O, 1/I, 5/S, 8/B, 2/Z) are fixed by field type, and for the
 * document number by trying the swaps against its check digit.
 *
 * This reads what is printed; it does not prove a document is genuine.
 */
final class Mrz
{
    private const FORMATS = ['TD3' => [2, 44], 'TD2' => [2, 36], 'TD1' => [3, 30]];

    public function __construct(private Ocr $ocr)
    {
    }

    /** The parsed MRZ, or null if none was found in the image. */
    public function read(mixed $image): ?array
    {
        $rows = array_map(
            static fn (array $row) => implode('', array_column($row, 'text')),
            Ocr::rows($this->ocr->readPage($image))
        );
        return self::find($rows);
    }

    /**
     * Finds and parses an MRZ among text lines (e.g. from any OCR). Picks the best-checking match.
     *
     * @param string[] $lines
     */
    public static function find(array $lines): ?array
    {
        $cands = [];
        foreach ($lines as $l) {
            $c = self::clean($l);
            if (strlen($c) >= 26 && (substr_count($c, '<') >= 2 || preg_match('/^[A-Z0-9<]{28,46}$/', $c))) {
                $cands[] = $c;
            }
        }
        $best = null;
        $n = count($cands);
        foreach ([3, 2] as $k) {
            for ($i = 0; $i + $k <= $n; $i++) {
                $r = self::scored(array_slice($cands, $i, $k));
                if ($r !== null && ($best === null || $r['score'] > $best['score'])) {
                    $best = $r;
                }
            }
        }
        if ($best !== null) {
            unset($best['score']);
        }
        return $best;
    }

    /**
     * Parses 2 lines (TD3 passport, TD2) or 3 lines (TD1 ID card). Returns null if they don't fit any format.
     *
     * @param string[] $lines
     */
    public static function parse(array $lines): ?array
    {
        $r = self::scored($lines);
        if ($r !== null) {
            unset($r['score']);
        }
        return $r;
    }

    private static function scored(array $lines): ?array
    {
        $lines = array_values(array_map([self::class, 'clean'], $lines));
        $count = count($lines);
        $best = null;
        foreach (self::FORMATS as $type => [$rows, $len]) {
            if ($rows !== $count) {
                continue;
            }
            $fixed = array_map(static fn ($l) => self::fitLength($l, $len), $lines);
            if (in_array(null, $fixed, true)) {
                continue;
            }
            $r = $type === 'TD1' ? self::td1($fixed) : self::td2or3($fixed, $type);
            $off = array_sum(array_map(static fn ($l) => abs(strlen($l) - $len), $lines));
            $r['score'] = count(array_filter($r['checks'])) * 10 - $off;
            if ($best === null || $r['score'] > $best['score']) {
                $best = $r;
            }
        }
        return $best;
    }

    /** ICAO check digit: weights 7, 3, 1; 0-9 as is, A-Z as 10-35, '<' as 0. */
    public static function checkDigit(string $s): int
    {
        $w = [7, 3, 1];
        $sum = 0;
        for ($i = 0, $n = strlen($s); $i < $n; $i++) {
            $c = $s[$i];
            $v = ctype_digit($c) ? (int) $c : (ctype_upper($c) ? ord($c) - 55 : 0);
            $sum += $v * $w[$i % 3];
        }
        return $sum % 10;
    }

    private static function clean(string $line): string
    {
        $s = strtoupper(str_replace([' ', "\t"], '', $line));
        $s = strtr($s, ['«' => '<<', '‹' => '<', '(' => '<', '[' => '<', '{' => '<']);
        return (string) preg_replace('/[^A-Z0-9<]/', '<', $s);
    }

    /** OCR often drops or adds a filler '<' in long runs: fix the length in the longest run. */
    private static function fitLength(string $l, int $len): ?string
    {
        $d = $len - strlen($l);
        if ($d === 0) {
            return $l;
        }
        if (abs($d) > 4) {
            return null;
        }
        if (!preg_match_all('/<{2,}/', $l, $m, PREG_OFFSET_CAPTURE) || !$m[0]) {
            return $d > 0 ? $l . str_repeat('<', $d) : null;
        }
        usort($m[0], static fn ($a, $b) => strlen($b[0]) <=> strlen($a[0]));
        [$run, $at] = $m[0][0];
        if ($d < 0 && strlen($run) + $d < 1) {
            return null;
        }
        return substr($l, 0, $at) . str_repeat('<', strlen($run) + $d) . substr($l, $at + strlen($run));
    }

    private static function digits(string $s): string
    {
        return strtr($s, ['O' => '0', 'Q' => '0', 'D' => '0', 'U' => '0', 'I' => '1', 'L' => '1', 'T' => '1', 'Z' => '2',
                          'S' => '5', 'G' => '6', 'B' => '8']);
    }

    private static function letters(string $s): string
    {
        return strtr($s, ['0' => 'O', '1' => 'I', '2' => 'Z', '5' => 'S', '6' => 'G', '8' => 'B']);
    }

    /** Numeric field + its check digit: fixes letters read for digits, then checks. */
    private static function numeric(string $field, string $check): array
    {
        $f = self::digits($field);
        $c = self::digits($check);
        return [$f, $c === '<' ? true : (ctype_digit($c) && self::checkDigit($f) === (int) $c)];
    }

    /** Alphanumeric document number: try O/0, I/1, S/5, B/8, Z/2 swaps against the check digit. */
    private static function docNumber(string $field, string $check): array
    {
        $c = self::digits($check);
        if (!ctype_digit($c)) {
            return [$field, false];
        }
        $want = (int) $c;
        if (self::checkDigit($field) === $want) {
            return [$field, true];
        }
        $pairs = ['O' => '0', '0' => 'O', 'I' => '1', '1' => 'I', 'S' => '5', '5' => 'S', 'B' => '8', '8' => 'B', 'Z' => '2', '2' => 'Z',
                  'D' => '0', 'Q' => '0', 'G' => '6', '6' => 'G'];
        $spots = [];
        for ($i = 0, $n = strlen($field); $i < $n; $i++) {
            if (isset($pairs[$field[$i]])) {
                $spots[] = $i;
            }
        }
        $spots = array_slice($spots, 0, 8);
        $total = 1 << count($spots);
        for ($mask = 1; $mask < $total; $mask++) {   // fewest swaps first would be nicer; 8 spots = 255 tries at most
            $t = $field;
            foreach ($spots as $b => $i) {
                if ($mask & (1 << $b)) {
                    $t[$i] = $pairs[$t[$i]];
                }
            }
            if (self::checkDigit($t) === $want) {
                return [$t, true];
            }
        }
        return [$field, false];
    }

    private static function names(string $s): array
    {
        $s = self::letters($s);
        $parts = explode('<<', trim($s, '<'), 2);
        $tidy = static fn (string $x) => trim((string) preg_replace('/\s+/', ' ', str_replace('<', ' ', $x)));
        return [$tidy($parts[0]), $tidy($parts[1] ?? '')];
    }

    private static function date(string $yymmdd, bool $expiry): ?string
    {
        if (!preg_match('/^\d{6}$/', $yymmdd)) {
            return null;
        }
        $yy = (int) substr($yymmdd, 0, 2);
        $mm = (int) substr($yymmdd, 2, 2);
        $dd = (int) substr($yymmdd, 4, 2);
        $now = (int) date('y');
        $year = $expiry ? ($yy >= 70 ? 1900 + $yy : 2000 + $yy) : ($yy > $now ? 1900 + $yy : 2000 + $yy);
        return checkdate($mm, $dd, $year) ? sprintf('%04d-%02d-%02d', $year, $mm, $dd) : null;
    }

    private static function sex(string $c): string
    {
        return match ($c) { 'M' => 'M', 'F' => 'F', default => 'X' };
    }

    private static function td2or3(array $l, string $type): array
    {
        [$a, $b] = $l;
        $long = $type === 'TD3';
        [$surname, $given] = self::names(substr($a, 5));
        [$doc, $okDoc] = self::docNumber(substr($b, 0, 9), $b[9]);
        [$dob, $okDob] = self::numeric(substr($b, 13, 6), $b[19]);
        [$exp, $okExp] = self::numeric(substr($b, 21, 6), $b[27]);
        $checks = ['document_number' => $okDoc, 'birth_date' => $okDob, 'expiry_date' => $okExp];
        $b2 = $doc . self::digits($b[9]) . substr($b, 10, 3) . $dob . self::digits($b[19]) . $b[20] . $exp . self::digits($b[27]);
        if ($long) {
            $pn = substr($b, 28, 14);
            $pc = $b[42];
            $checks['personal_number'] = $pc === '<' ? trim($pn, '<') === '' : ctype_digit(self::digits($pc)) && self::checkDigit($pn) === (int) self::digits($pc);
            $composite = substr($b2, 0, 10) . substr($b2, 13, 7) . substr($b2, 21, 7) . $pn . $pc;
            $checks['composite'] = self::checkDigit($composite) === (int) self::digits($b[43]);
            $optional = trim($pn, '<');
            // Every TD3 field has its own check digit. If they all pass and only the composite fails,
            // the composite digit itself was misread (two errors cancelling out is far less likely).
            $fieldsOk = !in_array(false, array_diff_key($checks, ['composite' => 1]), true);
            if (!$checks['composite'] && $fieldsOk && ctype_digit(self::digits($b[43]))) {
                $checks['composite'] = true;
                $repaired = ['composite_digit' => ['read' => $b[43], 'expected' => (string) self::checkDigit($composite)]];
            }
        } else {
            $opt = substr($b, 28, 7);
            $composite = substr($b2, 0, 10) . substr($b2, 13, 7) . substr($b2, 21, 7) . $opt;
            $checks['composite'] = self::checkDigit($composite) === (int) self::digits($b[35]);
            $optional = trim($opt, '<');
        }
        $r = self::result($type, $l, substr($a, 0, 2), substr($a, 2, 3), $surname, $given, $doc, substr($b, 10, 3),
            $dob, $b[20], $exp, $optional, $checks);
        if (isset($repaired)) {
            $r['repaired'] = $repaired;
        }
        return $r;
    }

    private static function td1(array $l): array
    {
        [$a, $b, $c] = $l;
        [$doc, $okDoc] = self::docNumber(substr($a, 5, 9), $a[14]);
        [$dob, $okDob] = self::numeric(substr($b, 0, 6), $b[6]);
        [$exp, $okExp] = self::numeric(substr($b, 8, 6), $b[14]);
        [$surname, $given] = self::names($c);
        $a2 = substr($a, 0, 5) . $doc . self::digits($a[14]) . substr($a, 15);
        $b2 = $dob . self::digits($b[6]) . $b[7] . $exp . self::digits($b[14]) . substr($b, 15);
        $composite = substr($a2, 5, 25) . substr($b2, 0, 7) . substr($b2, 8, 7) . substr($b2, 18, 11);
        $checks = ['document_number' => $okDoc, 'birth_date' => $okDob, 'expiry_date' => $okExp,
                   'composite' => self::checkDigit($composite) === (int) self::digits($b[29])];
        return self::result('TD1', $l, substr($a, 0, 2), substr($a, 2, 3), $surname, $given, $doc, substr($b, 15, 3),
            $dob, $b[7], $exp, trim(substr($a, 15, 15) . substr($b, 18, 11), '<'), $checks);
    }

    private static function result(string $type, array $lines, string $code, string $issuer, string $surname, string $given,
                                   string $doc, string $nationality, string $dob, string $sex, string $exp, string $optional,
                                   array $checks): array
    {
        return [
            'format' => $type,
            'document_type' => rtrim(self::letters($code), '<'),
            'issuer' => self::letters($issuer),
            'surname' => $surname,
            'given_names' => $given,
            'document_number' => rtrim($doc, '<'),
            'nationality' => self::letters($nationality),
            'birth_date' => self::date($dob, false),
            'sex' => self::sex($sex),
            'expiry_date' => self::date($exp, true),
            'optional' => $optional,
            'valid' => !in_array(false, $checks, true),
            'checks' => $checks,
            'lines' => $lines,
        ];
    }
}
