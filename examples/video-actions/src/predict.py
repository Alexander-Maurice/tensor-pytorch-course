import torch
from torchvision.models.video import R3D_18_Weights, r3d_18


def load_action_model():
    weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights).eval()
    return model, weights


def predict_clip(clip, model, weights):
    batch = weights.transforms()(clip).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(batch).softmax(1)[0]
    values, indices = probabilities.topk(5)
    return [
        {"action": weights.meta["categories"][index.item()], "score": float(value)}
        for value, index in zip(values, indices)
    ]
