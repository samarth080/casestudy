"""
main.py - Entry point for the Self-Pruning Neural Network experiments.

Trains three models with different sparsity coefficients (lambda), prints a
summary table, and saves analytical figures to outputs/.
"""

import os
from train import train_model
from utils import (
    compute_sparsity,
    per_layer_sparsity,
    plot_training_curves,
    plot_sparsity_progression,
    plot_gate_comparison,
    plot_layer_sparsity,
)

LAMBDAS = [0.0001, 0.001, 0.01]
EPOCHS  = 25


def main():
    os.makedirs("outputs", exist_ok=True)

    results   = []
    histories = []
    models    = []

    for lam in LAMBDAS:
        print(f"\n{'='*55}")
        print(f"  Training with lambda = {lam}")
        print(f"{'='*55}")

        model, test_acc, history = train_model(lam=lam, epochs=EPOCHS)
        sparsity = compute_sparsity(model)

        results.append({"lambda": lam, "accuracy": test_acc, "sparsity": sparsity})
        histories.append(history)
        models.append(model)

        print(f"  -> Test Accuracy : {test_acc:.2f}%")
        print(f"  -> Sparsity      : {sparsity:.2f}%")

    # summary table
    print(f"\n{'='*55}")
    print(f"{'Lambda':>10} | {'Test Accuracy':>15} | {'Sparsity':>12}")
    print(f"{'-'*10}-+-{'-'*15}-+-{'-'*12}")
    for r in results:
        print(f"{r['lambda']:>10} | {r['accuracy']:>14.2f}% | {r['sparsity']:>11.2f}%")
    print(f"{'='*55}\n")

    # cross-run figures
    plot_training_curves(histories, LAMBDAS)
    plot_sparsity_progression(histories, LAMBDAS)
    plot_gate_comparison(models, LAMBDAS)

    # best model deep-dive
    best_idx   = max(range(len(results)), key=lambda i: results[i]["accuracy"])
    best       = results[best_idx]
    best_model = models[best_idx]

    print(f"Best model: lambda = {best['lambda']} "
          f"(Acc={best['accuracy']:.2f}%, Sparsity={best['sparsity']:.2f}%)")
    print("\nPer-layer sparsity (best model):")
    for name, pct in per_layer_sparsity(best_model):
        print(f"  {name:6s}  ->  {pct:.2f}% pruned")

    plot_layer_sparsity(best_model, lam=best["lambda"])
    print("\nAll figures saved to outputs/")


if __name__ == "__main__":
    main()
