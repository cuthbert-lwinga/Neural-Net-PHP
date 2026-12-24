<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/**
 * Layers for Network::sequential(). Sizes coming in are worked out from the data, so a dense layer
 * only needs its number of outputs:
 *
 *   Network::sequential([
 *       Layer::dense(64, 'relu'),
 *       Layer::dropout(0.1),
 *       Layer::dense(3, 'softmax'),
 *   ]);
 */
final class Layer
{
    /** @param array<string, mixed> $config */
    private function __construct(public readonly string $type, public readonly array $config = [])
    {
    }

    /**
     * Fully connected layer, optionally followed by an activation.
     *
     * @param ?string $activation relu, leaky_relu, sigmoid, tanh, softmax, linear, or null for none
     * @param float $l1 L1 penalty on the weights (pushes them to exactly 0)
     * @param float $l2 L2 penalty on the weights (keeps them small)
     * @param float $biasL1 L1 penalty on the biases
     * @param float $biasL2 L2 penalty on the biases
     */
    public static function dense(int $units, ?string $activation = null, float $l1 = 0.0, float $l2 = 0.0, float $biasL1 = 0.0, float $biasL2 = 0.0): self
    {
        if ($units < 1) {
            throw new NeuralNetException('dense: units must be at least 1');
        }
        if ($l1 < 0 || $l2 < 0 || $biasL1 < 0 || $biasL2 < 0) {
            throw new NeuralNetException('dense: penalties must be >= 0');
        }
        if ($activation !== null) {
            self::activation($activation);   // validates the name
        }
        return new self('dense', ['units' => $units, 'activation' => $activation, 'weight_l1' => $l1, 'weight_l2' => $l2, 'bias_l1' => $biasL1, 'bias_l2' => $biasL2]);
    }

    public static function relu(): self
    {
        return new self('relu');
    }

    public static function leakyRelu(float $negativeSlope = 0.01): self
    {
        return new self('leaky_relu', ['negative_slope' => $negativeSlope]);
    }

    public static function sigmoid(): self
    {
        return new self('sigmoid');
    }

    public static function tanh(): self
    {
        return new self('tanh');
    }

    /** Probabilities over the last dimension (use as the last layer for classes). */
    public static function softmax(): self
    {
        return new self('softmax');
    }

    /** Passes values through (a plain number output, for regression). */
    public static function linear(): self
    {
        return new self('linear');
    }

    /** While training, zeroes a `rate` share of values at random (0.1 to 0.5 fights overfitting). */
    public static function dropout(float $rate): self
    {
        if (!($rate >= 0.0 && $rate < 1.0)) {
            throw new NeuralNetException('dropout: rate must be in [0, 1)');
        }
        return new self('dropout', ['rate' => $rate]);
    }

    /** Turns each row into one long list ([rows, 28, 28] -> [rows, 784]) before dense layers. */
    public static function flatten(): self
    {
        return new self('flatten');
    }

    /** An activation by name: relu, leaky_relu, sigmoid, tanh, softmax, linear. */
    public static function activation(string $name): self
    {
        $n = strtolower(trim($name));
        return match ($n) {
            'relu' => self::relu(),
            'leaky_relu', 'leakyrelu' => self::leakyRelu(),
            'sigmoid' => self::sigmoid(),
            'tanh' => self::tanh(),
            'softmax' => self::softmax(),
            'linear', 'none' => self::linear(),
            default => throw new NeuralNetException("unknown activation \"$name\" (use relu, leaky_relu, sigmoid, tanh, softmax or linear)"),
        };
    }
}
