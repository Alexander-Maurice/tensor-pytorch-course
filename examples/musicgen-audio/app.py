import tempfile
import time
from pathlib import Path

import gradio as gr

from src.render import render_audio


def cleanup_old_wav(max_age_seconds=3600):
    cutoff = time.time() - max_age_seconds
    for path in Path(tempfile.gettempdir()).glob("musicgen-*.wav"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError as error:
            print("Не удалось удалить временный WAV:", error)


def generate_clip(prompt, seconds, seed):
    try:
        cleanup_old_wav()
        path, elapsed_seconds = render_audio(prompt, int(seconds), int(seed))
        print(f"Запрос завершён за {elapsed_seconds:.2f} с: {path}")
        return path
    except ValueError as error:
        raise gr.Error(str(error)) from error
    except RuntimeError as error:
        print(error)
        raise gr.Error("Генерация не завершилась. Попробуйте более короткий фрагмент.") from error


demo = gr.Interface(
    generate_clip,
    inputs=[
        gr.Textbox(label="Описание музыки", placeholder="Soft piano, slow tempo, warm ambient pads", lines=3, max_length=500),
        gr.Slider(3, 8, value=5, step=1, label="Секунды"),
        gr.Slider(0, 10000, value=42, step=1, label="Seed"),
    ],
    outputs=gr.Audio(type="filepath", label="Сгенерированный WAV"),
    title="MusicGen — короткий музыкальный скетч",
    description="Учебная некоммерческая модель. Результат может не следовать описанию.",
)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
