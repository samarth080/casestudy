import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

from model import SelfPruningMLP
from utils import compute_sparsity

# num_workers=0 avoids multiprocessing pitfalls on macOS/Windows;
# safe default that works everywhere without extra configuration.
_NUM_WORKERS = 0


def get_dataloaders(batch_size=128, val_split=0.1):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    full_train = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    val_size = int(len(full_train) * val_split)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=_NUM_WORKERS)
    val_loader   = DataLoader(val_set,   batch_size=batch_size,
                              shuffle=False, num_workers=_NUM_WORKERS)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,
                              shuffle=False, num_workers=_NUM_WORKERS)

    return train_loader, val_loader, test_loader


def train_model(lam, epochs=15, lr=1e-3, device=None, seed=42):
    """Train SelfPruningMLP with sparsity coefficient lam.

    Returns (model, test_accuracy, history).
    """
    torch.manual_seed(seed)          # reproducible weight init and data shuffling
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_dataloaders()

    model = SelfPruningMLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()

    # Initialize history tracking
    history = {
        'total_loss': [],
        'ce_loss': [],
        'sparsity_loss': [],
        'val_acc': [],
        'sparsity_pct': []
    }

    for epoch in range(1, epochs + 1):
        # ── training ──────────────────────────────────────────────────────
        model.train()
        running_total = 0.0
        running_ce = 0.0
        running_sparse = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()                                         # clear stale gradients first
            logits = model(images)
            ce = ce_loss(logits, labels)
            sparse = lam * model.sparsity_loss()
            loss = ce + sparse
            loss.backward()
            optimizer.step()
            running_total += loss.item()
            running_ce += ce.item()
            running_sparse += sparse.item()

        # Record per-epoch training losses
        n_batches = len(train_loader)
        history['total_loss'].append(running_total / n_batches)
        history['ce_loss'].append(running_ce / n_batches)
        history['sparsity_loss'].append(running_sparse / n_batches)

        # ── validation ────────────────────────────────────────────────────
        model.train(False)
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

        val_acc = 100.0 * correct / total
        sparsity_pct = compute_sparsity(model)
        history['val_acc'].append(val_acc)
        history['sparsity_pct'].append(sparsity_pct)

        avg_loss = history['total_loss'][-1]
        print(f"  [lambda={lam}] Epoch {epoch:02d}/{epochs} | "
              f"Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}% | Sparsity: {sparsity_pct:.1f}%")

    # ── test evaluation ───────────────────────────────────────────────────
    model.train(False)
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    test_acc = 100.0 * correct / total
    return model, test_acc, history
