import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """Linear layer with per-weight learnable gates.

    Gradient flow:
      weight     <- loss -> output -> pruned_weight (weight * gate) -> weight
      gate_scores <- loss -> output -> pruned_weight -> gate (sigmoid(gate_scores)) -> gate_scores

    Both paths are smooth and differentiable, so Adam updates weight and
    gate_scores simultaneously in a single backward pass.
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        # Initialised to 1 so sigmoid(1) ≈ 0.73 — gates start mostly open
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)       # values in (0, 1)
        pruned_weight = self.weight * gates            # element-wise masking
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)


class SelfPruningMLP(nn.Module):
    """Three-layer MLP built from PrunableLinear blocks."""

    def __init__(self, input_dim=3072, hidden_dim=512, num_classes=10):
        super().__init__()
        self.fc1 = PrunableLinear(input_dim, hidden_dim)
        self.fc2 = PrunableLinear(hidden_dim, hidden_dim)
        self.fc3 = PrunableLinear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)          # flatten CIFAR-10 images
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def sparsity_loss(self):
        """Sum of all gate values across all PrunableLinear layers."""
        total = 0.0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + module.get_gates().sum()
        return total

    def all_gates(self):
        """Return a flat tensor of all gate values (for analysis)."""
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates().detach().cpu().flatten())
        return torch.cat(gates)
