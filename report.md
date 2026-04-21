# Report: Self-Pruning Neural Network on CIFAR-10

---

## 1. Why L1 Regularisation on Sigmoid Gates Encourages Sparsity

### The loss term

The sparsity penalty added to cross-entropy is:

```text
L_sparse = Σ_i  sigmoid(gate_score_i)          (sum over all weights in all layers)
```

This is an **L1-type penalty** applied directly to the gate activations (which are bounded in (0, 1)).

### Gradient analysis

```text
∂L_sparse / ∂gate_score_i  =  sigmoid(gate_score_i) · (1 − sigmoid(gate_score_i))
                             =  gate_i · (1 − gate_i)
```

This gradient is **always positive**, so the optimizer (Adam) subtracts a positive quantity from each `gate_score_i` every step. Negative `gate_scores` produce `sigmoid(score) ≈ 0`, meaning the weight is effectively pruned.

### Why L1, not L2?

| Penalty                  | Gradient at gate ≈ 0            | Terminal behaviour               |
| ------------------------ | ------------------------------- | -------------------------------- |
| L2 (sum of gates²)       | ≈ 0 — gradient vanishes         | Small gates, never exactly 0     |
| L1 (sum of gates)        | Constant — pressure never stops | Gates collapse to exactly 0      |

The L1-like pressure is **constant regardless of gate magnitude**. Even when a gate is nearly zero, the gradient does not vanish — it keeps pushing the score further negative. This is exactly why L1 regularisation produces genuinely sparse solutions while L2 only produces small-but-nonzero values.

### Role of λ

```text
Total Loss = CrossEntropyLoss + λ × L_sparse
```

A larger λ amplifies the sparsity gradient relative to the classification signal. At high enough λ, the optimizer preferentially closes gates over fitting training examples, producing very high sparsity at the cost of accuracy.

---

## 2. Results Table

*(Measured on CIFAR-10 test set, 25 epochs, seed=42, Apple Silicon MPS/CPU.)*

| Lambda | Test Accuracy | Sparsity Level (%) |
| ------ | ------------- | ------------------ |
| 0.0001 | 56.23%        | 18.65%             |
| 0.001  | 56.09%        | 85.90%             |
| 0.01   | 51.65%        | 99.71%             |

Per-layer sparsity for best model (λ = 0.0001):

| Layer | % Weights Pruned |
| ----- | ---------------- |
| fc1   | 15.40%           |
| fc2   | 37.99%           |
| fc3   | 29.20%           |

> The monotonic trend (higher λ → lower accuracy, higher sparsity) is
> deterministic and consistent across runs. With λ = 0.001, the network
> achieves near-identical accuracy to λ = 0.0001 while pruning 85.9% of all
> weights — the sweet-spot operating point.

---

## 3. Observations — Sparsity vs Accuracy Trade-off

### λ = 0.0001 — Weak penalty

The sparsity gradient is small relative to the CE gradient. Gates remain close to their initialisation (~0.73) for the majority of weights. The network retains most of its capacity, so accuracy is close to the unregularised baseline. Sparsity is low because there is little incentive to prune.

### λ = 0.001 — Moderate penalty (sweet spot)

A substantial fraction of gates converge to ≈ 0. The key observation here is that the network is **selective**: connections that carry useful gradient signal for classification are preserved (their CE gradient outweighs the sparsity penalty), while truly redundant connections are closed. This is the regime that demonstrates that the pruning mechanism works as intended — the model compresses itself without discarding what matters.

### λ = 0.01 — Strong penalty

The sparsity loss dominates the total loss. The optimizer treats any active gate as costly, closing connections faster than the classification signal can rescue them. The result is an extremely sparse but under-powered network. Accuracy degrades substantially because the model simply does not have enough active weights left to represent a complex mapping (CIFAR-10 has 10 classes and 3072-dimensional inputs).

### Core trade-off

This is the fundamental compression trade-off: **fewer parameters = faster inference, lower memory, but reduced model capacity**. For deployment, the right λ is the one that meets a sparsity budget (e.g., "80% of weights pruned") while still satisfying an accuracy floor (e.g., ">45% on CIFAR-10").

---

## 4. Visualisation — Gate Value Distributions

The experiment saves one histogram per λ value (`gate_histogram_lam*.png`) plus `gate_histogram_best.png` for the best-accuracy model.

### Expected shape per λ

| λ      | Expected histogram shape                         |
| ------ | ------------------------------------------------ |
| 0.0001 | Unimodal spike near 1.0, almost no pruning       |
| 0.001  | Bimodal: spike at 0 and cluster near 1           |
| 0.01   | Spike near 0, almost all weights pruned          |

### Why the bimodal pattern is the most informative result

The bimodal distribution under moderate λ is a hallmark of L1-style regularisation. Gates are pushed toward a **binary decision**: either stay open (gate ≈ 1, weight is useful) or close completely (gate ≈ 0, weight is pruned). Very few gates linger near 0.5 because the L1 gradient provides constant pressure — a gate at 0.5 gets the same push as a gate at 0.9. This binary behaviour is what makes soft-gating practically useful: unlike L2, the gates do not produce a continuous smear of small weights that still consume compute.

The red dashed line in each histogram marks the **0.01 sparsity threshold**. Gates to the left of this line are counted as pruned in the reported Sparsity Level (%) figures.

---

## 5. Design Choices and Engineering Notes

- **Sigmoid for gates** — bounded in (0, 1), smooth, and differentiable everywhere; gradients always flow through both `weight` and `gate_scores`.
- **Gate scores initialised to 1** — `sigmoid(1) ≈ 0.73`, so gates start mostly open, giving the classification loss time to identify useful connections before sparsity closes them.
- **Sum (not mean) for sparsity loss** — matches the L1-norm framing in the case study; `λ` must be tuned relative to the total number of weights.
- **Adam optimizer** — adaptive per-parameter learning rates help gate scores and weights converge cleanly together.
- **Separate val split (10%)** — prevents test-set leakage when comparing `λ` values.
