import matplotlib.pyplot as plt
import torch


def compute_sparsity(model, threshold=1e-2):
    """Return percentage of gates whose value is below threshold."""
    gates = model.all_gates()
    n_pruned = (gates < threshold).sum().item()
    return 100.0 * n_pruned / gates.numel()


def plot_gate_histogram(model, lam, save_path="gate_histogram.png"):
    """Save a histogram of all gate values for the given model."""
    gates = model.all_gates().numpy()

    plt.figure(figsize=(8, 5))
    plt.hist(gates, bins=60, color="steelblue", edgecolor="black", alpha=0.8)
    plt.axvline(x=1e-2, color="red", linestyle="--", label="Sparsity threshold (0.01)")
    plt.xlabel("Gate Value")
    plt.ylabel("Count")
    plt.title(f"Gate Value Distribution  (λ = {lam})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Histogram saved → {save_path}")


def per_layer_sparsity(model, threshold=1e-2):
    """Return list of (layer_name, sparsity_pct) for each PrunableLinear."""
    from model import PrunableLinear
    results = []
    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates().flatten()
            pct   = 100.0 * (gates < threshold).sum().item() / gates.numel()
            results.append((name, pct))
    return results


def plot_training_curves(histories, lambdas, save_path="outputs/training_curves.png"):
    """2-panel figure: total loss (left) and val accuracy (right) across epochs."""
    colors = ["steelblue", "darkorange", "green"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for history, lam, color in zip(histories, lambdas, colors):
        epochs = range(1, len(history["total_loss"]) + 1)
        ax1.plot(epochs, history["total_loss"], label=f"lam={lam}", color=color)
        ax2.plot(epochs, history["val_acc"],    label=f"lam={lam}", color=color)

    ax1.set_title("Training Loss (total)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_title("Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle("Training Curves Across Lambda Values", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved -> {save_path}")


def plot_sparsity_progression(histories, lambdas, save_path="outputs/sparsity_progression.png"):
    """% of gates pruned per epoch for each lambda — proof the mechanism works live."""
    colors = ["steelblue", "darkorange", "green"]
    fig, ax = plt.subplots(figsize=(8, 5))

    for history, lam, color in zip(histories, lambdas, colors):
        epochs = range(1, len(history["sparsity_pct"]) + 1)
        ax.plot(epochs, history["sparsity_pct"], label=f"lam={lam}", color=color, linewidth=2)

    ax.set_title("Sparsity Progression During Training", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Gates Pruned (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Sparsity progression saved -> {save_path}")


def plot_gate_comparison(models, lambdas, save_path="outputs/gate_comparison.png"):
    """1x3 subplot comparing gate distributions across all lambda values."""
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model, lam in zip(axes, models, lambdas):
        gates    = model.all_gates().numpy()
        sparsity = 100.0 * (gates < 1e-2).sum() / gates.size
        ax.hist(gates, bins=60, color="steelblue", edgecolor="black", alpha=0.8)
        ax.axvline(x=1e-2, color="red", linestyle="--", linewidth=1.5, label="threshold")
        ax.set_title(f"lam = {lam}\nSparsity: {sparsity:.1f}%", fontsize=11)
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.suptitle("Gate Value Distributions Across Lambda Values", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Gate comparison saved -> {save_path}")


def plot_layer_sparsity(model, lam, save_path="outputs/layer_sparsity.png"):
    """Horizontal bar chart of per-layer sparsity % for a single model."""
    layer_data = per_layer_sparsity(model)
    names  = [name for name, _ in layer_data]
    values = [pct  for _, pct  in layer_data]

    fig, ax = plt.subplots(figsize=(7, max(3, len(names) * 1.2)))
    bars = ax.barh(names, values, color="steelblue", edgecolor="black", alpha=0.85)
    ax.axvline(x=50, color="red", linestyle="--", linewidth=1, label="50% mark")
    ax.set_xlabel("Sparsity (%)")
    ax.set_xlim(0, 100)
    ax.set_title(f"Per-Layer Sparsity  (lam = {lam})", fontsize=12, fontweight="bold")
    ax.legend()

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Layer sparsity chart saved -> {save_path}")
