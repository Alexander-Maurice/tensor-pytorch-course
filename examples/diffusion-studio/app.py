from pathlib import Path

import gradio as gr
import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
if not torch.cuda.is_available():
    raise RuntimeError("Для этой конфигурации нужна CUDA GPU")
pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda")
if Path("artifacts/style-lora").exists():
    pipe.load_lora_weights("artifacts/style-lora")


def generate(prompt, seed, steps):
    if not prompt.strip():
        raise gr.Error("Введите prompt")
    try:
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        return pipe(prompt, num_inference_steps=int(steps), guidance_scale=7.5, generator=generator).images[0]
    except (torch.OutOfMemoryError, RuntimeError) as error:
        raise gr.Error("Генерация не выполнена. Проверь GPU-память и логи; шаги не гарантируют снижение пикового OOM.") from error


demo = gr.Interface(generate, [gr.Textbox(label="Prompt"), gr.Slider(0, 10000, value=42, step=1, label="Seed"), gr.Slider(10, 50, value=30, step=1, label="Steps")], gr.Image(), title="Diffusion Studio")

if __name__ == "__main__":
    demo.queue(max_size=4, default_concurrency_limit=1).launch()
