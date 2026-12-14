from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from src.model import SmallUNet

if not Path("artifacts/segmentation.pt").exists():
    raise RuntimeError("Сначала выполни python -m src.train")
checkpoint = torch.load("artifacts/segmentation.pt", map_location="cpu", weights_only=True)
model = SmallUNet().eval()
model.load_state_dict(checkpoint["model"])


def predict(image):
    if image is None:
        return None, None, "Загрузите изображение"
    resized = image.convert("RGB").resize((64, 64))
    batch = pil_to_tensor(resized).float().div(255).unsqueeze(0)
    with torch.inference_mode():
        mask = (model(batch).sigmoid() > 0.5)[0, 0].numpy().astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    canvas = np.asarray(image.convert("RGB")).copy()
    scale_x, scale_y = canvas.shape[1] / 64, canvas.shape[0] / 64
    boxes = 0
    for stat in stats[1:]:
        x, y, width, height, area = map(int, stat)
        if area < 20:
            continue
        boxes += 1
        cv2.rectangle(canvas, (int(x*scale_x), int(y*scale_y)), (int((x+width)*scale_x), int((y+height)*scale_y)), (255, 90, 0), 2)
    return canvas, mask * 255, f"Кандидатов: {boxes}; validation Dice: {checkpoint['dice']:.4f}"


demo = gr.Interface(
    predict, gr.Image(type="pil"), [gr.Image(label="Кандидаты"), gr.Image(label="Маска"), gr.Textbox(label="Результат")],
    title="Сегментация синтетических фигур",
    description="Учебная модель синтетических кругов; не для медицинских или производственных решений.",
)

if __name__ == "__main__":
    demo.launch()
