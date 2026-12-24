<?php

declare(strict_types=1);

/*
 * The 2024 (v1) class names, on top of the new engines, so old training scripts keep running:
 *
 *   require 'vendor/autoload.php';
 *   require 'vendor/cuthbert-lwinga/neural-net-php/php/legacy.php';
 *
 *   $model = new Model();
 *   $model->add(new Layer_Dense(2, 64));
 *   $model->add(new Activation_Relu());
 *   $model->add(new Layer_Dense(64, 3));
 *   $model->add(new Activation_Softmax());
 *   $model->set(new Loss_CategoricalCrossentropy(), new Optimizer_Adam(0.005, 1e-3), new Accuracy_Categorical());
 *   $model->finalize();
 *   $model->train($X, $y, epochs: 100, batch_size: 64, validation_data: [$Xval, $yval]);
 *   $model->save('spiral.nnp');
 *
 * These are global classes (no namespace), like v1, so this file is opt-in. New code should use
 * NeuralNetPHP\Network, which this wraps. Files saved here are .nnp files; files saved by v1 (PHP
 * serialize(), unsafe to load) can't be opened, so train again and save.
 */

use NeuralNetPHP\Layer;
use NeuralNetPHP\NeuralNetException;
use NeuralNetPHP\Network;
use NeuralNetPHP\Optimizer;

if (!class_exists('Model', false)) {
    /** @internal one v1 layer */
    abstract class NeuralNetLegacyLayer
    {
        abstract public function layer(): Layer;
    }

    class Layer_Dense extends NeuralNetLegacyLayer
    {
        public function __construct(public int $n_inputs, public int $n_neurons, public float $weight_regularizer_l1 = 0, public float $weight_regularizer_l2 = 0,
            public float $bias_regularizer_l1 = 0, public float $bias_regularizer_l2 = 0)
        {
        }

        public function layer(): Layer
        {
            return Layer::dense($this->n_neurons, null, $this->weight_regularizer_l1, $this->weight_regularizer_l2, $this->bias_regularizer_l1, $this->bias_regularizer_l2);
        }
    }

    class Layer_Dropout extends NeuralNetLegacyLayer
    {
        /** @param float $rate share of values to drop, like v1 */
        public function __construct(public float $rate)
        {
        }

        public function layer(): Layer
        {
            return Layer::dropout($this->rate);
        }
    }

    class Activation_Relu extends NeuralNetLegacyLayer
    {
        public function layer(): Layer
        {
            return Layer::relu();
        }
    }

    class Activation_Softmax extends NeuralNetLegacyLayer
    {
        public function layer(): Layer
        {
            return Layer::softmax();
        }
    }

    class Activation_Sigmoid extends NeuralNetLegacyLayer
    {
        public function layer(): Layer
        {
            return Layer::sigmoid();
        }
    }

    class Activation_Linear extends NeuralNetLegacyLayer
    {
        public function layer(): Layer
        {
            return Layer::linear();
        }
    }

    abstract class NeuralNetLegacyLoss
    {
        abstract public function name(): string;
    }

    class Loss_CategoricalCrossentropy extends NeuralNetLegacyLoss
    {
        public function name(): string
        {
            return 'categorical_crossentropy';
        }
    }

    class Loss_BinaryCrossentropy extends NeuralNetLegacyLoss
    {
        public function name(): string
        {
            return 'binary_crossentropy';
        }
    }

    class Loss_MeanSquaredError extends NeuralNetLegacyLoss
    {
        public function name(): string
        {
            return 'mean_squared_error';
        }
    }

    class Loss_MeanAbsoluteError extends NeuralNetLegacyLoss
    {
        public function name(): string
        {
            return 'mean_absolute_error';
        }
    }

    abstract class NeuralNetLegacyOptimizer
    {
        abstract public function spec(): array;
    }

    class Optimizer_SGD extends NeuralNetLegacyOptimizer
    {
        public function __construct(public float $learning_rate = 1.0, public float $decay = 0.0, public float $momentum = 0.0)
        {
        }

        public function spec(): array
        {
            return Optimizer::sgd($this->learning_rate, $this->momentum, $this->decay);
        }
    }

    class Optimizer_Adagrad extends NeuralNetLegacyOptimizer
    {
        public function __construct(public float $learning_rate = 1.0, public float $decay = 0.0, public float $epsilon = 1e-7)
        {
        }

        public function spec(): array
        {
            return Optimizer::adagrad($this->learning_rate, $this->decay, $this->epsilon);
        }
    }

    class Optimizer_RMSprop extends NeuralNetLegacyOptimizer
    {
        public function __construct(public float $learning_rate = 0.001, public float $decay = 0.0, public float $epsilon = 1e-7, public float $rho = 0.9)
        {
        }

        public function spec(): array
        {
            return Optimizer::rmsprop($this->learning_rate, $this->rho, $this->decay, $this->epsilon);
        }
    }

    class Optimizer_Adam extends NeuralNetLegacyOptimizer
    {
        public function __construct(public float $learning_rate = 0.001, public float $decay = 0.0, public float $epsilon = 1e-7, public float $beta_1 = 0.9,
            public float $beta_2 = 0.999)
        {
        }

        public function spec(): array
        {
            return Optimizer::adam($this->learning_rate, $this->decay, $this->beta_1, $this->beta_2, $this->epsilon);
        }
    }

    class Accuracy_Categorical
    {
        public string $kind = 'categorical';
    }

    class Accuracy_Binary
    {
        public string $kind = 'binary';
    }

    class Accuracy_Regression
    {
        public string $kind = 'regression';
    }

    class Model
    {
        /** @var NeuralNetLegacyLayer[] */
        private array $layers = [];
        private ?NeuralNetLegacyLoss $loss = null;
        private ?NeuralNetLegacyOptimizer $optimizer = null;
        private ?object $accuracy = null;
        private ?Network $net = null;

        public function add(NeuralNetLegacyLayer $layer): void
        {
            $this->layers[] = $layer;
            $this->net = null;
        }

        public function set(?NeuralNetLegacyLoss $loss = null, ?NeuralNetLegacyOptimizer $optimizer = null, ?object $accuracy = null): void
        {
            $this->loss = $loss ?? $this->loss;
            $this->optimizer = $optimizer ?? $this->optimizer;
            $this->accuracy = $accuracy ?? $this->accuracy;
            if ($this->net !== null) {
                $this->compile();
            }
        }

        public function finalize(): void
        {
            if (!$this->layers) {
                throw new NeuralNetException('add layers before finalize()');
            }
            $first = null;
            foreach ($this->layers as $l) {
                if ($l instanceof Layer_Dense) {
                    $first = $l;
                    break;
                }
            }
            $this->net = Network::sequential(array_map(static fn (NeuralNetLegacyLayer $l) => $l->layer(), $this->layers),
                inputShape: $first !== null ? [$first->n_inputs] : null);
            if ($this->loss !== null) {
                $this->compile();
            }
        }

        /** @param ?array $validation_data [$X_val, $y_val] */
        public function train(array $X, array $y, int $epochs = 1, ?int $batch_size = null, int $print_every = 1, ?array $validation_data = null): array
        {
            return $this->network()->train($X, $y, epochs: $epochs, batchSize: $batch_size ?? 0, validation: $validation_data, verbose: $print_every > 0);
        }

        public function evaluate(array $X_val, array $y_val, ?int $batch_size = null): array
        {
            $m = $this->network()->evaluate($X_val, $y_val, $batch_size ?? 0);
            printf("validation, acc: %.3f, loss: %.3f\n", $m['accuracy'] ?? 0.0, $m['loss']);
            return $m;
        }

        public function predict(array $X, ?int $batch_size = null): array
        {
            return $this->network()->predict($X);
        }

        public function save(?string $path = null): void
        {
            $this->network()->save($path ?? 'saved_model.nnp');
        }

        public static function load(string $path): self
        {
            $m = new self();
            $m->net = Network::load($path);
            return $m;
        }

        /** The new-style network underneath. */
        public function network(): Network
        {
            if ($this->net === null) {
                $this->finalize();
            }
            return $this->net;
        }

        private function compile(): void
        {
            if ($this->loss === null) {
                throw new NeuralNetException('call set($loss, $optimizer, $accuracy) first');
            }
            $this->net->compile($this->loss->name(), ($this->optimizer ?? new Optimizer_Adam())->spec(), $this->accuracy->kind ?? 'auto');
        }
    }
}
