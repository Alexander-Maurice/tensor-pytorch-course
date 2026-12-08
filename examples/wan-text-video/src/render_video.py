import tempfile
import time

import torch
from diffusers.utils import export_to_video

from src.video_model import MODEL_ID, pipe

NEGATIVE_PROMPT = "blurry, low quality, distorted, static, subtitles, watermark"


def render_video(prompt, seed=42, steps=30):
    if not prompt or not prompt.strip():
        raise ValueError("Опишите сцену и движение")
    if len(prompt) > 500:
        raise ValueError("Описание должно быть не длиннее 500 символов")
    if not 10 <= steps <= 50:
        raise ValueError("Допустимо от 10 до 50 шагов")

    random_source = torch.Generator(device="cuda").manual_seed(int(seed))
    start = time.perf_counter()
    with torch.inference_mode():
        frames = pipe(
            prompt=prompt.strip(),
            negative_prompt=NEGATIVE_PROMPT,
            height=480,
            width=832,
            num_frames=81,
            num_inference_steps=int(steps),
            guidance_scale=5.0,
            generator=random_source,
        ).frames[0]
    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - start

    with tempfile.NamedTemporaryFile(prefix="wan-", suffix=".mp4", delete=False) as output:
        output_path = output.name
    export_to_video(frames, output_path, fps=16)
    print(f"model={MODEL_ID}, seed={seed}, steps={steps}, elapsed={elapsed_seconds:.2f}s")
    return output_path, elapsed_seconds
