from pathlib import Path

import gradio as gr
import torch
from torchvision import transforms

from src.model import FashionModel

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/best.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
model = FashionModel()
model.load_state_dict(checkpoint["model"])
model.eval()
preprocess = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


def predict(image):
    if image is None:
        return {}
    with torch.inference_mode():
        probabilities = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
    return {classes[i]: float(probabilities[i]) for i in range(len(classes))}


demo = gr.Interface(
    predict,
    gr.Image(type="pil", label="Одежда на простом фоне"),
    gr.Label(num_top_classes=3),
    title="Классификатор FashionMNIST",
    description="Учебная модель знает 10 классов и лучше работает с предметом по центру.",
)

if __name__ == "__main__":
    demo.launch()
