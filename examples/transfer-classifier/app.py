from pathlib import Path

import gradio as gr
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/resnet.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model"])
model.eval()
preprocess = weights.transforms()


def predict(image):
    if image is None:
        return {}
    with torch.inference_mode():
        probabilities = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
    return {classes[i]: float(probabilities[i]) for i in range(len(classes))}


demo = gr.Interface(
    predict,
    gr.Image(type="pil", label="Фотография"),
    gr.Label(num_top_classes=min(3, len(classes))),
    title="Свой классификатор ResNet18",
    description="Модель знает только классы из учебного датасета и может ошибаться.",
)

if __name__ == "__main__":
    demo.launch()
