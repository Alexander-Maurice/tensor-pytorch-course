from pathlib import Path

import gradio as gr
import torch
import torchvision

from src.models import build_generator

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/generator.pt", map_location="cpu", weights_only=True)
LATENT = checkpoint["latent"]
generator = build_generator(LATENT)
generator.load_state_dict(checkpoint["generator"])
generator.eval()


def generate(seed):
    random_source = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(16, LATENT, generator=random_source)
    with torch.inference_mode():
        images = generator(noise).cpu()
    grid = torchvision.utils.make_grid(images, nrow=4, normalize=True, value_range=(-1, 1))
    return grid.permute(1, 2, 0).numpy()


demo = gr.Interface(
    generate,
    gr.Slider(0, 10000, value=42, step=1, label="Seed"),
    gr.Image(label="Сгенерированные цифры"),
    title="Генератор цифр DCGAN",
    description="Учебная модель создаёт MNIST-подобные цифры, а не произвольные изображения.",
)

if __name__ == "__main__":
    demo.launch()
