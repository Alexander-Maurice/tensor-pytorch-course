from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.data import get_loaders


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Замороженные BatchNorm не должны обновлять running mean/variance.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (train_loader, val_loader, test_loader), classes = get_loaders()
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    Path("artifacts").mkdir(exist_ok=True)
    best_val_accuracy = float("-inf")

    stages = [
        (torch.optim.Adam(model.fc.parameters(), lr=1e-3), 2, "head"),
        (None, 2, "layer4"),
    ]
    for optimizer, epochs, name in stages:
        if name == "layer4":
            for parameter in model.layer4.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.Adam([
                {"params": model.layer4.parameters(), "lr": 1e-5},
                {"params": model.fc.parameters(), "lr": 1e-4},
            ])
        for epoch in range(epochs):
            train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
            print(f"{name} {epoch + 1}: train={train_accuracy:.3f}, val={val_accuracy:.3f}")
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save({
                    "model": model.state_dict(),
                    "classes": classes,
                    "architecture": "resnet18",
                }, "artifacts/resnet.pt")

    checkpoint = torch.load("artifacts/resnet.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
    print(f"Final test: loss={test_loss:.4f}, accuracy={test_accuracy:.4f}")


if __name__ == "__main__":
    main()
