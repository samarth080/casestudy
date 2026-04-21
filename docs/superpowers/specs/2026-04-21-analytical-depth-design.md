# Analytical Depth Additions — Design Spec

Date: 2026-04-21

## Goal

Elevate the self-pruning NN submission by adding visualizations and per-layer analysis
that prove the pruning mechanism works dynamically, not just at the end of training.

---

## 1. train.py — History Tracking

`train_model` tracks five values per epoch and returns them alongside the model:

```python
history = {
    "total_loss":    [],   # CE + lambda * sparsity (optimizer signal)
    "ce_loss":       [],   # classification loss alone
    "sparsity_loss": [],   # raw gate sum, unscaled by lambda
    "val_acc":       [],   # validation accuracy %
    "sparsity_pct":  [],   # % gates < 1e-2 at end of each epoch
}
return model, test_acc, history
```

`sparsity_pct` is computed via `compute_sparsity(model)` after each validation step — cheap (CPU, detached).

---

## 2. utils.py — Five New Functions

| Function | Output file | What it shows |
| --- | --- | --- |
| `plot_training_curves(histories, lambdas)` | `outputs/training_curves.png` | CE loss + sparsity loss (dual-axis left), val accuracy (right) |
| `plot_sparsity_progression(histories, lambdas)` | `outputs/sparsity_progression.png` | % gates pruned per epoch — proof mechanism works live |
| `plot_gate_comparison(models, lambdas)` | `outputs/gate_comparison.png` | 1x3 subplots, one histogram per lambda |
| `per_layer_sparsity(model)` | terminal only | List of (layer_name, sparsity_%) for each PrunableLinear |
| `plot_layer_sparsity(model, lam)` | `outputs/layer_sparsity.png` | Horizontal bar chart for best model |

---

## 3. main.py — Wiring

- Create `outputs/` directory at startup
- After all three runs: call `plot_training_curves`, `plot_sparsity_progression`, `plot_gate_comparison`
- After identifying best model: call `plot_layer_sparsity`, print `per_layer_sparsity` in terminal
- Remove individual per-lambda histogram saves (replaced by `gate_comparison`)

---

## Out of Scope

- No changes to model.py, report.md, README.md, requirements.txt
- No hard-pruning analysis (Approach 3 — deferred)
- No new dependencies beyond matplotlib (already in requirements.txt)
