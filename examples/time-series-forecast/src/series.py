import torch


def make_series(length=96):
    t = torch.arange(length, dtype=torch.float32)
    noise = 0.1 * torch.randn(length, generator=torch.Generator().manual_seed(42))
    return 0.05 * t + 2 * torch.sin(2 * torch.pi * t / 24) + noise


def make_windows(values, window=24):
    xs, ys, target_indices = [], [], []
    for end in range(window, len(values)):
        xs.append(values[end-window:end])
        ys.append(values[end])
        target_indices.append(end)
    return (
        torch.stack(xs).unsqueeze(-1),
        torch.stack(ys).unsqueeze(-1),
        torch.tensor(target_indices),
    )
