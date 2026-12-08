from pathlib import Path

import torch
from torch import nn

from src.data import COMMANDS, get_loaders
from src.features import FEATURE_CONFIG, make_mel
from src.model import AudioCNN


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(features)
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
    mel = make_mel(FEATURE_CONFIG)
    train_loader, val_loader, test_loader = get_loaders(mel, FEATURE_CONFIG)
    model = AudioCNN(len(COMMANDS)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_accuracy = float("-inf")
    Path("artifacts").mkdir(exist_ok=True)

    features, labels = next(iter(train_loader))
    assert model(features.to(device)).shape == (features.size(0), len(COMMANDS))

    for epoch in range(3):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
        print(f"epoch={epoch + 1}: train={train_accuracy:.3f}, val={val_accuracy:.3f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({"model": model.state_dict(), "classes": COMMANDS, **FEATURE_CONFIG}, "artifacts/audio.pt")

    checkpoint = torch.load("artifacts/audio.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
    print(f"Final test: loss={test_loss:.4f}, accuracy={test_accuracy:.4f}")


if __name__ == "__main__":
    main()
