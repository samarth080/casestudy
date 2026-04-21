# Analytical Depth Additions — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add per-epoch history tracking and five analytical figures that prove the self-pruning mechanism works dynamically.

**Architecture:** `train_model` in `train.py` collects five per-epoch metrics and returns a `history` dict. Five new functions in `utils.py` produce figures saved in `outputs/`. `main.py` is rewritten to orchestrate all calls.

**Tech Stack:** PyTorch, matplotlib (both already in requirements.txt)

---

### Task 1: Add history tracking to train.py

**Files:**
- Modify: `train.py`

- [ ] Step 1: Add `from utils import compute_sparsity` to the imports in `train.py`

- [ ] Step 2: Replace `train_model` with history-tracking version — initialize `history` dict with five keys (`total_loss`, `ce_loss`, `sparsity_loss`, `val_acc`, `sparsity_pct`), append to each key every epoch, call `compute_sparsity(model)` after each validation pass, return `(model, test_acc, history)`.

- [ ] Step 3: Verify: `python3 -c "from train import train_model; print('OK')"` → `OK`

---

### Task 2: Add per_layer_sparsity to utils.py

**Files:**
- Modify: `utils.py`

- [ ] Step 1: Append function:
```python
def per_layer_sparsity(model, threshold=1e-2):
    from model import PrunableLinear
    results = []
    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates().flatten()
            pct   = 100.0 * (gates < threshold).sum().item() / gates.numel()
            results.append((name, pct))
    return results
```

- [ ] Step 2: Verify `len(per_layer_sparsity(SelfPruningMLP())) == 3`

---

### Task 3: Add plot_training_curves to utils.py

**Files:**
- Modify: `utils.py`

- [ ] Step 1: Append function:
```python
def plot_training_curves(histories, lambdas, save_path="outputs/training_curves.png"):
    colors = ["steelblue", "darkorange", "green"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for history, lam, color in zip(histories, lambdas, colors):
        epochs = range(1, len(history["total_loss"]) + 1)
        ax1.plot(epochs, history["total_loss"], label=f"lam={lam}", color=color)
        ax2.plot(epochs, history["val_acc"],    label=f"lam={lam}", color=color)
    ax1.set_title("Training Loss (total)"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_title("Validation Accuracy"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.legend(); ax2.grid(alpha=0.3)
    plt.suptitle("Training Curves Across Lambda Values", fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Training curves saved -> {save_path}")
```

- [ ] Step 2: Smoke-test with dummy history dict, assert `outputs/training_curves.png` exists.

---

### Task 4: Add plot_sparsity_progression to utils.py

**Files:**
- Modify: `utils.py`

- [ ] Step 1: Append function:
```python
def plot_sparsity_progression(histories, lambdas, save_path="outputs/sparsity_progression.png"):
    colors = ["steelblue", "darkorange", "green"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for history, lam, color in zip(histories, lambdas, colors):
        epochs = range(1, len(history["sparsity_pct"]) + 1)
        ax.plot(epochs, history["sparsity_pct"], label=f"lam={lam}", color=color, linewidth=2)
    ax.set_title("Sparsity Progression During Training", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Gates Pruned (%)"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Sparsity progression saved -> {save_path}")
```

- [ ] Step 2: Smoke-test with dummy history dict, assert `outputs/sparsity_progression.png` exists.

---

### Task 5: Add plot_gate_comparison to utils.py

**Files:**
- Modify: `utils.py`

- [ ] Step 1: Append function:
```python
def plot_gate_comparison(models, lambdas, save_path="outputs/gate_comparison.png"):
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4), sharey=False)
    for ax, model, lam in zip(axes, models, lambdas):
        gates    = model.all_gates().numpy()
        sparsity = 100.0 * (gates < 1e-2).sum() / len(gates)
        ax.hist(gates, bins=60, color="steelblue", edgecolor="black", alpha=0.8)
        ax.axvline(x=1e-2, color="red", linestyle="--", linewidth=1.5, label="threshold")
        ax.set_title(f"lam = {lam}\nSparsity: {sparsity:.1f}%", fontsize=11)
        ax.set_xlabel("Gate Value"); ax.set_ylabel("Count"); ax.legend(fontsize=8)
    plt.suptitle("Gate Value Distributions Across Lambda Values", fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Gate comparison saved -> {save_path}")
```

- [ ] Step 2: Smoke-test with 3 fresh `SelfPruningMLP()` instances, assert `outputs/gate_comparison.png` exists.

---

### Task 6: Add plot_layer_sparsity to utils.py

**Files:**
- Modify: `utils.py`

- [ ] Step 1: Append function:
```python
def plot_layer_sparsity(model, lam, save_path="outputs/layer_sparsity.png"):
    layer_data = per_layer_sparsity(model)
    names  = [name for name, _ in layer_data]
    values = [pct  for _, pct  in layer_data]
    fig, ax = plt.subplots(figsize=(7, max(3, len(names) * 1.2)))
    bars = ax.barh(names, values, color="steelblue", edgecolor="black", alpha=0.85)
    ax.axvline(x=50, color="red", linestyle="--", linewidth=1, label="50% mark")
    ax.set_xlabel("Sparsity (%)"); ax.set_xlim(0, 100)
    ax.set_title(f"Per-Layer Sparsity  (lam = {lam})", fontsize=12, fontweight="bold")
    ax.legend()
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Layer sparsity chart saved -> {save_path}")
```

- [ ] Step 2: Smoke-test with a fresh `SelfPruningMLP()`, assert `outputs/layer_sparsity.png` exists.

---

### Task 7: Rewrite main.py

**Files:**
- Modify: `main.py`

- [ ] Step 1: Replace entire `main.py` with:
```python
"""main.py - Entry point. Trains three models, prints summary, saves figures to outputs/."""
import os
from train import train_model
from utils import (compute_sparsity, per_layer_sparsity, plot_training_curves,
                   plot_sparsity_progression, plot_gate_comparison, plot_layer_sparsity)

LAMBDAS = [0.0001, 0.001, 0.01]
EPOCHS  = 15

def main():
    os.makedirs("outputs", exist_ok=True)
    results = []; histories = []; models = []

    for lam in LAMBDAS:
        print(f"\n{'='*55}\n  Training with lambda = {lam}\n{'='*55}")
        model, test_acc, history = train_model(lam=lam, epochs=EPOCHS)
        sparsity = compute_sparsity(model)
        results.append({"lambda": lam, "accuracy": test_acc, "sparsity": sparsity})
        histories.append(history); models.append(model)
        print(f"  -> Test Accuracy : {test_acc:.2f}%\n  -> Sparsity      : {sparsity:.2f}%")

    print(f"\n{'='*55}")
    print(f"{'Lambda':>10} | {'Test Accuracy':>15} | {'Sparsity':>12}")
    print(f"{'-'*10}-+-{'-'*15}-+-{'-'*12}")
    for r in results:
        print(f"{r['lambda']:>10} | {r['accuracy']:>14.2f}% | {r['sparsity']:>11.2f}%")
    print(f"{'='*55}\n")

    plot_training_curves(histories, LAMBDAS)
    plot_sparsity_progression(histories, LAMBDAS)
    plot_gate_comparison(models, LAMBDAS)

    best_idx   = max(range(len(results)), key=lambda i: results[i]["accuracy"])
    best       = results[best_idx]; best_model = models[best_idx]
    print(f"Best model: lambda = {best['lambda']} (Acc={best['accuracy']:.2f}%, Sparsity={best['sparsity']:.2f}%)")
    print("\nPer-layer sparsity (best model):")
    for name, pct in per_layer_sparsity(best_model):
        print(f"  {name:6s}  ->  {pct:.2f}% pruned")
    plot_layer_sparsity(best_model, lam=best["lambda"])
    print("\nAll figures saved to outputs/")

if __name__ == "__main__":
    main()
```

- [ ] Step 2: `python3 -c "import main; print('OK')"` → `OK`

- [ ] Step 3: 1-epoch end-to-end smoke test:
```bash
python3 -c "
import os; os.makedirs('outputs', exist_ok=True)
from train import train_model
from utils import (compute_sparsity, per_layer_sparsity, plot_training_curves,
                   plot_sparsity_progression, plot_gate_comparison, plot_layer_sparsity)
model, acc, history = train_model(lam=0.001, epochs=1)
assert set(history.keys()) == {'total_loss','ce_loss','sparsity_loss','val_acc','sparsity_pct'}
plot_training_curves([history], [0.001])
plot_sparsity_progression([history], [0.001])
plot_gate_comparison([model], [0.001])
plot_layer_sparsity(model, lam=0.001)
for f in ['outputs/training_curves.png','outputs/sparsity_progression.png',
          'outputs/gate_comparison.png','outputs/layer_sparsity.png']:
    assert os.path.exists(f), f'MISSING: {f}'
print('All checks passed.')
"
```
Expected: `All checks passed.`
