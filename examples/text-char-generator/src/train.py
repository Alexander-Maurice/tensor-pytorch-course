from pathlib import Path

import torch
from torch import nn

from src.corpus import get_batch, load_corpus
from src.model import CharGRU


@torch.inference_mode()
def evaluate(model, batches, loss_fn, device):
    was_training = model.training
    model.eval()
    losses = []
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        losses.append(loss_fn(logits.flatten(0, 1), y.flatten()).item())
    model.train(was_training)
    return sum(losses) / len(losses)


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chars, train_data, val_data = load_corpus()
    print("Символов:", len(chars), "train:", len(train_data), "validation:", len(val_data))

    model = CharGRU(len(chars), hidden_size=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Одни и те же окна используются при каждой проверке.
    val_generator = torch.Generator().manual_seed(123)
    val_batches = [get_batch(val_data, 16, val_generator) for _ in range(20)]
    best_loss = float("inf")
    Path("artifacts").mkdir(exist_ok=True)

    x, y = get_batch(train_data)
    logits, hidden = model(x.to(device))
    assert logits.shape == (32, 64, len(chars))
    assert hidden.shape == (1, 32, 128)

    for step in range(2000):
        model.train()
        x, y = get_batch(train_data)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = loss_fn(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 250 == 0 or step == 1999:
            val_loss = evaluate(model, val_batches, loss_fn, device)
            print(f"step={step}: train={loss.item():.4f}, val={val_loss:.4f}")
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({
                    "model": model.state_dict(),
                    "chars": chars,
                    "hidden_size": model.hidden_size,
                    "seq_len": 64,
                }, "artifacts/char_gru.pt")


if __name__ == "__main__":
    main()
