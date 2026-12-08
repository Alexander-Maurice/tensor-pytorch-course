from pathlib import Path

import torch
from torch import nn

from src.data import get_loaders
from src.model import FashionModel


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader, classes = get_loaders()
    model = FashionModel().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_accuracy = float("-inf")
    Path("artifacts").mkdir(exist_ok=True)

    images, labels = next(iter(train_loader))
    assert model(images.to(device)).shape == (images.size(0), 10)

    # Test не участвует в выборе эпохи или весов.
    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

        val_loss, accuracy = evaluate(model, val_loader, loss_fn, device)
        print(f"epoch={epoch + 1}: loss={val_loss:.4f}, accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {"model": model.state_dict(), "classes": classes},
                "artifacts/best.pt",
            )

    checkpoint = torch.load("artifacts/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_accuracy = evaluate(model, test_loader, loss_fn, device)
    print(f"Final test: loss={test_loss:.4f}, accuracy={test_accuracy:.4f}")


if __name__ == "__main__":
    main()
