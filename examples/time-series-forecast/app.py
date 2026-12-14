from pathlib import Path

import gradio as gr
import torch

from src.model import ForecastModel

if not Path("artifacts/forecast.pt").exists():
    raise RuntimeError("Сначала выполни python -m src.train")
checkpoint = torch.load("artifacts/forecast.pt", map_location="cpu", weights_only=True)
model = ForecastModel().eval()
model.load_state_dict(checkpoint["model"])


def predict(text):
    try:
        values = [float(item.strip()) for item in text.split(",")]
    except ValueError as error:
        raise gr.Error("Введите числа через запятую") from error
    if len(values) != int(checkpoint["window"]):
        raise gr.Error("Нужно ровно 24 числа")
    values_tensor = torch.tensor(values, dtype=torch.float32)
    if not torch.isfinite(values_tensor).all():
        raise gr.Error("Все значения должны быть конечными")
    normalized = (values_tensor - checkpoint["mean"]) / checkpoint["std"]
    with torch.inference_mode():
        prediction = model(normalized.reshape(1, 24, 1))
    result = prediction[0, 0] * checkpoint["std"] + checkpoint["mean"]
    return float(result)


demo = gr.Interface(
    predict,
    gr.Textbox(label="24 прошлых значения через запятую", lines=4),
    gr.Number(label="Прогноз следующего значения"),
    title="One-step прогноз",
    description="Учебная GRU. Синтетический ряд не является финансовой или погодной рекомендацией.",
)

if __name__ == "__main__":
    demo.launch()
