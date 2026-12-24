<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/**
 * Optimizers for Network::compile(). Each returns its settings; Adam is the safe default.
 * `decay` lowers the learning rate over time: lr / (1 + decay * step).
 */
final class Optimizer
{
    public static function adam(float $learningRate = 0.001, float $decay = 0.0, float $beta1 = 0.9, float $beta2 = 0.999, float $epsilon = 1e-7): array
    {
        return ['type' => 'adam', 'learning_rate' => $learningRate, 'decay' => $decay, 'beta_1' => $beta1, 'beta_2' => $beta2, 'epsilon' => $epsilon];
    }

    /** Adam with decoupled weight decay (weights shrink a little every step), like torch.optim.AdamW. */
    public static function adamw(float $learningRate = 0.001, float $weightDecay = 0.01, float $decay = 0.0, float $beta1 = 0.9, float $beta2 = 0.999, float $epsilon = 1e-7): array
    {
        return ['type' => 'adamw', 'learning_rate' => $learningRate, 'weight_decay' => $weightDecay, 'decay' => $decay, 'beta_1' => $beta1, 'beta_2' => $beta2, 'epsilon' => $epsilon];
    }

    public static function sgd(float $learningRate = 0.01, float $momentum = 0.0, float $decay = 0.0): array
    {
        return ['type' => 'sgd', 'learning_rate' => $learningRate, 'momentum' => $momentum, 'decay' => $decay];
    }

    public static function rmsprop(float $learningRate = 0.001, float $rho = 0.9, float $decay = 0.0, float $epsilon = 1e-7): array
    {
        return ['type' => 'rmsprop', 'learning_rate' => $learningRate, 'rho' => $rho, 'decay' => $decay, 'epsilon' => $epsilon];
    }

    public static function adagrad(float $learningRate = 0.01, float $decay = 0.0, float $epsilon = 1e-7): array
    {
        return ['type' => 'adagrad', 'learning_rate' => $learningRate, 'decay' => $decay, 'epsilon' => $epsilon];
    }
}
