# Self-Pruning Neural Network on CIFAR-10

## Problem

Neural networks often contain redundant weights that contribute little to
the final prediction. This project trains a network that **learns to prune
its own weights** during training—no post-training step required.

## Approach

Each weight matrix in the network is paired with a same-shaped tensor of
*gate scores*. During the forward pass:

```
gates         = sigmoid(gate_scores)   # values in (0, 1)
pruned_weight = weight × gates         # element-wise masking
output        = pruned_weight @ input + bias
```

A **sparsity loss** term penalises large gate values, pushing them toward
zero and effectively removing the corresponding weights from the network.

**Total Loss = CrossEntropyLoss + λ × Σ gates**

The hyperparameter **λ** controls the sparsity–accuracy trade-off.

## How Pruning Works

| Gate value | Effect |
|------------|--------|
| ≈ 1.0 | weight is used normally |
| ≈ 0.0 | weight is effectively zeroed out (pruned) |

The gradient of the sparsity loss pushes `gate_scores` negative, which
drives `sigmoid(gate_scores)` toward 0. A weight whose gate reaches zero
has no effect on the output and is considered *pruned*.

Sparsity is measured as the **percentage of gates below 0.01**.

## Project Structure

```
self_pruning_nn/
├── main.py          # Run experiments for three lambda values
├── model.py         # PrunableLinear and SelfPruningMLP
├── train.py         # Data loading and training loop
├── utils.py         # Sparsity metric and histogram plotting
├── requirements.txt
├── README.md
└── report.md
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all experiments
python main.py
```

CIFAR-10 data (~170 MB) is downloaded automatically on the first run into
`./data/`.

The script trains three models (λ = 0.0001, 0.001, 0.01), prints a summary
table, and saves `gate_histogram.png` for the best model.
