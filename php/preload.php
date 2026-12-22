<?php

/*
 * For PHP-FPM / Apache with ffi.enable=preload (the PHP default): loads the C++ turbo once at server
 * start so web requests can use it. In php.ini:
 *
 *   opcache.preload=/path/to/vendor/cuthbert-lwinga/neural-net-php/php/preload.php
 *   opcache.preload_user=www-data
 *
 * Set NEURALNET_LIB in the server's environment if the library isn't in one of the usual places.
 * Without this file the pure-PHP engine still works on the web.
 */

require __DIR__ . '/autoload.php';

$lib = NeuralNetPHP\Turbo::findLibrary();
if ($lib !== null) {
    $h = tempnam(sys_get_temp_dir(), 'nnffi');
    file_put_contents($h, "#define FFI_SCOPE \"" . NeuralNetPHP\Turbo::SCOPE . "\"\n#define FFI_LIB \"" . addslashes($lib) . "\"\n" . NeuralNetPHP\Turbo::CDEF);
    FFI::load($h);
    unlink($h);
}
