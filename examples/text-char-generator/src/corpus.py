from pathlib import Path

import torch

SEQ_LEN = 64


def load_corpus(path="data/corpus.txt"):
    text = Path(path).read_text(encoding="utf-8")
    chars = sorted(set(text))
    if len(chars) < 2:
        raise ValueError("В корпусе должно быть хотя бы два разных символа")
    stoi = {char: index for index, char in enumerate(chars)}
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    split = int(len(encoded) * 0.9)
    train_data = encoded[:split]
    val_data = encoded[split:]
    for name, data in [("train", train_data), ("validation", val_data)]:
        if len(data) <= SEQ_LEN:
            raise ValueError(f"Часть {name} короче {SEQ_LEN + 1} символов")
    return chars, train_data, val_data


def get_batch(data, batch_size=32, generator=None):
    if len(data) <= SEQ_LEN:
        raise ValueError(f"Нужно минимум {SEQ_LEN + 1} символов")
    # high не включается: последний допустимый start равен len(data) - SEQ_LEN - 1.
    starts = torch.randint(0, len(data) - SEQ_LEN, (batch_size,), generator=generator)
    x = torch.stack([data[start:start + SEQ_LEN] for start in starts])
    y = torch.stack([data[start + 1:start + SEQ_LEN + 1] for start in starts])
    return x, y
