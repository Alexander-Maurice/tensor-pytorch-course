from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import ForecastModel
from src.series import make_series, make_windows


def main():
    torch.manual_seed(42)
    series = make_series()
    x, y, target_indices = make_windows(series)
    train_mask = target_indices < 72
    valid_mask = ~train_mask
    mean = series[:72].mean()
    std = series[:72].std()
    normalized = (series - mean) / std
    x, y, _ = make_windows(normalized)
    train_x, train_y = x[train_mask], y[train_mask]
    valid_x, valid_y = x[valid_mask], y[valid_mask]
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=16, shuffle=True)
    model = ForecastModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    best = float("inf")
    Path("artifacts").mkdir(exist_ok=True)
    for epoch in range(30):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            prediction = model(valid_x)
            val_mae = (prediction - valid_y).abs().mean().item()
        if val_mae < best:
            best = val_mae
            torch.save({
                "model": model.state_dict(), "mean": mean, "std": std,
                "window": 24, "best_normalized_val_mae": best,
            }, "artifacts/forecast.pt")
        print(f"epoch={epoch + 1:02d} val_mae={val_mae:.5f}")
    naive = series[target_indices[valid_mask] - 1]
    actual = series[target_indices[valid_mask]]
    print("naive MAE:", (actual - naive).abs().mean().item())
    print("best normalized validation MAE:", best)


if __name__ == "__main__":
    main()
