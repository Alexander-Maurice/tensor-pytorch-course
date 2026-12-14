from pathlib import Path

import torch
from torch import nn

from src.data import loaders
from src.model import SmallUNet


def dice_score(logits, masks):
    predicted = (logits.sigmoid() > 0.5).float()
    intersection = (predicted * masks).sum((1, 2, 3))
    denominator = predicted.sum((1, 2, 3)) + masks.sum((1, 2, 3))
    both_empty = denominator == 0
    dice = 2 * intersection / denominator.clamp_min(1e-6)
    dice = torch.where(both_empty, torch.ones_like(dice), dice)
    return dice.mean()


def main():
    torch.manual_seed(42)
    train_loader, valid_loader = loaders()
    model = SmallUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best = -1.0
    Path("artifacts").mkdir(exist_ok=True)
    for epoch in range(5):
        model.train()
        for images, masks in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
        model.eval()
        scores = []
        with torch.inference_mode():
            for images, masks in valid_loader:
                scores.append(dice_score(model(images), masks))
        score = torch.stack(scores).mean().item()
        print(f"epoch={epoch + 1} val_dice={score:.4f}")
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "dice": best}, "artifacts/segmentation.pt")


if __name__ == "__main__":
    main()
