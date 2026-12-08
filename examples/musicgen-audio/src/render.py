import tempfile
import time

import scipy.io.wavfile
import torch
from transformers import set_seed

from src.audio_model import MODEL_ID, device, model, processor


def render_audio(prompt, seconds=5, seed=42):
    if not prompt or not prompt.strip():
        raise ValueError("Опишите музыку текстом")
    if len(prompt) > 500:
        raise ValueError("Описание должно быть не длиннее 500 символов")
    if not 3 <= seconds <= 8:
        raise ValueError("Выберите длительность от 3 до 8 секунд")

    set_seed(int(seed))
    inputs = processor(text=[prompt.strip()], padding=True, return_tensors="pt").to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        audio_values = model.generate(
            **inputs,
            do_sample=True,
            guidance_scale=3.0,
            max_new_tokens=int(seconds * 50),
        )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - start

    waveform = audio_values[0, 0].float().cpu().numpy()
    if waveform.size == 0:
        raise RuntimeError("Модель вернула пустое аудио")
    with tempfile.NamedTemporaryFile(prefix="musicgen-", suffix=".wav", delete=False) as output:
        output_path = output.name
    scipy.io.wavfile.write(
        output_path,
        rate=model.config.audio_encoder.sampling_rate,
        data=waveform,
    )
    print(f"model={MODEL_ID}, seed={seed}, seconds={seconds}, elapsed={elapsed_seconds:.2f}s")
    return output_path, elapsed_seconds
