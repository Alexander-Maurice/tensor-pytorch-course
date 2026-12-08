from pathlib import Path

import gradio as gr
import torch

from src.generate import generate_text
from src.model import CharGRU

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/char_gru.pt", map_location="cpu", weights_only=True)
chars = checkpoint["chars"]
stoi = {char: index for index, char in enumerate(chars)}
model = CharGRU(len(chars), checkpoint["hidden_size"])
model.load_state_dict(checkpoint["model"])
model.eval()


def continue_text(prompt, length, temperature, seed):
    try:
        return generate_text(
            model, chars, stoi, prompt, int(length), float(temperature), top_k=8, seed=int(seed)
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error


demo = gr.Interface(
    continue_text,
    inputs=[
        gr.Textbox(label="Начало текста", lines=3, max_length=200),
        gr.Slider(50, 500, value=250, step=50, label="Новых символов"),
        gr.Slider(0.2, 1.5, value=0.8, step=0.1, label="Temperature"),
        gr.Slider(0, 10000, value=42, step=1, label="Seed"),
    ],
    outputs=gr.Textbox(label="Продолжение", lines=10),
    title="Посимвольный генератор CharGRU",
    description="Учебная модель имитирует свой корпус и не проверяет факты.",
)

if __name__ == "__main__":
    demo.launch()
