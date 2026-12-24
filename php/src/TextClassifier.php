<?php

declare(strict_types=1);

namespace NeuralNetPHP;

/**
 * Your own text categories from a few dozen examples (transfer learning): a pretrained embedding
 * model turns each text into numbers, and a small network trained here on your examples sorts them.
 *
 *   $clf = TextClassifier::train(
 *       ['I was charged twice', 'refund please', 'the app crashes', 'login button does nothing', ...],
 *       ['billing',             'billing',       'bug',             'bug',                       ...],
 *   );
 *   $clf->label('why did you take my money twice?');   // "billing"
 *   $clf->classify('it freezes on startup');           // ['bug' => 0.94, 'billing' => 0.06]
 *   $clf->save('tickets.nnp');                         // TextClassifier::load('tickets.nnp') later
 *
 * Needs a handful of examples per label (10+ is better). With no examples at all, see NeuralNet::tagger().
 */
final class TextClassifier
{
    private ?Tasks\Embeddings $embedder = null;

    /** @param string[] $labels */
    private function __construct(private Network $network, private array $labels, private string $embeddings)
    {
    }

    /**
     * @param string[] $texts
     * @param string[] $labels one per text
     * @param string $embeddings 'minilm' (fast) or 'bge' (stronger)
     * @param ?array $validation [$texts, $labels] to score after every epoch (and stop when it stops improving)
     */
    public static function train(array $texts, array $labels, string $embeddings = 'minilm', int $epochs = 100,
        ?array $validation = null, ?int $seed = null, bool $verbose = false): self
    {
        $texts = array_values($texts);
        $labels = array_map('strval', array_values($labels));
        if (count($texts) !== count($labels) || !$texts) {
            throw new NeuralNetException('give one label per text (and at least one text)');
        }
        $names = array_values(array_unique($labels));
        sort($names);
        if (count($names) < 2) {
            throw new NeuralNetException('need at least two different labels');
        }
        $ids = array_flip($names);
        $embedder = NeuralNet::embeddings($embeddings);
        $X = $embedder->embed($texts);
        $y = array_map(static fn (string $l) => $ids[$l], $labels);
        $val = null;
        if ($validation !== null) {
            [$vt, $vl] = array_values($validation);
            $unknown = array_diff(array_map('strval', $vl), $names);
            if ($unknown) {
                throw new NeuralNetException('validation has labels the training data doesn\'t: ' . implode(', ', array_unique($unknown)));
            }
            $val = [$embedder->embed(array_values($vt)), array_map(static fn ($l) => $ids[(string) $l], array_values($vl))];
        }
        $net = Network::sequential([
            Layer::dense(64, 'relu'),
            Layer::dropout(0.1),
            Layer::dense(count($names), 'softmax'),
        ], seed: $seed);
        $net->compile('categorical_crossentropy', Optimizer::adam(0.005));
        $net->train($X, $y, epochs: $epochs, batchSize: 16, validation: $val, verbose: $verbose, patience: $val !== null ? 10 : 0);
        $clf = new self($net, $names, $embeddings);
        $clf->embedder = $embedder;
        return $clf;
    }

    public static function load(string $path): self
    {
        $net = Network::load($path);
        $m = $net->metadata();
        if (($m['kind'] ?? '') !== 'text_classifier' || !isset($m['labels'], $m['embeddings'])) {
            throw new NeuralNetException("$path is not a TextClassifier file");
        }
        return new self($net, $m['labels'], $m['embeddings']);
    }

    public function save(string $path): void
    {
        $this->network->setMetadata(['kind' => 'text_classifier', 'labels' => $this->labels, 'embeddings' => $this->embeddings]);
        $this->network->save($path);
    }

    /**
     * Label probabilities, best first: ['billing' => 0.93, 'bug' => 0.07] for one text, a list of those for several.
     *
     * @param string|string[] $text
     */
    public function classify(string|array $text): array
    {
        $single = is_string($text);
        $rows = $this->network->predict($this->embedder()->embed($single ? [$text] : array_values($text)));
        $out = [];
        foreach ($rows as $row) {
            $p = [];
            foreach ($row as $i => $v) {
                $p[$this->labels[$i]] = round($v, 4);
            }
            arsort($p);
            $out[] = $p;
        }
        return $single ? $out[0] : $out;
    }

    /** The most likely label. */
    public function label(string $text): string
    {
        return (string) array_key_first($this->classify($text));
    }

    /** @return string[] */
    public function labels(): array
    {
        return $this->labels;
    }

    public function network(): Network
    {
        return $this->network;
    }

    private function embedder(): Tasks\Embeddings
    {
        return $this->embedder ??= NeuralNet::embeddings($this->embeddings);
    }
}
