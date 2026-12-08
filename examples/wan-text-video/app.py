import tempfile
import time
from pathlib import Path

import gradio as gr
import torch

from src.render_video import render_video


def cleanup_old_video(max_age_seconds=3600):
    cutoff = time.time() - max_age_seconds
    for path in Path(tempfile.gettempdir()).glob("wan-*.mp4"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError as error:
            print("Не удалось удалить временный MP4:", error)


def generate_video(prompt, seed, steps):
    try:
        cleanup_old_video()
        path, _ = render_video(prompt, int(seed), int(steps))
        return path
    except ValueError as error:
        raise gr.Error(str(error)) from error
    except (torch.OutOfMemoryError, RuntimeError) as error:
        print(error)
        raise gr.Error("Не хватило GPU-памяти или генерация прервалась. Используйте GPU с большим запасом VRAM; уменьшение шагов влияет на время, но не решает пиковый OOM.") from error


demo = gr.Interface(
    generate_video,
    inputs=[
        gr.Textbox(label="Сцена и движение", placeholder="A paper boat floats on a pond, slow camera zoom", lines=4, max_length=500),
        gr.Slider(0, 10000, value=42, step=1, label="Seed"),
        gr.Slider(10, 50, value=30, step=5, label="Diffusion-шаги"),
    ],
    outputs=gr.Video(label="Сгенерированный MP4"),
    title="Wan2.1 — пятисекундный видеоэскиз",
    description="Требуется подходящая CUDA GPU. Только вымышленные сцены; не создавайте deepfake реальных людей.",
)

if __name__ == "__main__":
    demo.queue(max_size=4, default_concurrency_limit=1).launch()
