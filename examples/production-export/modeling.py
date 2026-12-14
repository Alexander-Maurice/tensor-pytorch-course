import torch
from torch import nn


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x):
        return self.net(x)


def export_model():
    torch.manual_seed(42)
    model = TinyClassifier().eval()
    x = torch.randn(128, 4)
    target = (x.sum(dim=1, keepdim=True) > 0).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(100):
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), target.squeeze(1))
        loss.backward()
        optimizer.step()
    example = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float32)
    with torch.inference_mode():
        expected = model(example)
    program = torch.export.export(model, (example,))
    torch.testing.assert_close(program.module()(example), expected)
    torch.onnx.export(model, (example,), "artifacts/model.onnx", input_names=["features"], output_names=["logits"], dynamo=True)
    torch.save({"example": example, "expected": expected}, "artifacts/reference.pt")
    return loss.item()
