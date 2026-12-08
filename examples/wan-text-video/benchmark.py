import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.render_video import render_video
from src.video_model import MODEL_ID

prompts = [
    "A red kite flies above green hills, gentle wind, steady camera",
    "A paper boat floats across a calm pond, gentle ripples, slow camera movement",
    "A small robot rolls through a futuristic garden, camera follows from the side",
]
records = []
for index, prompt in enumerate(prompts):
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    path, elapsed_seconds = render_video(prompt, seed=42 + index, steps=30)
    records.append({
        "model": MODEL_ID,
        "prompt": prompt,
        "seed": 42 + index,
        "steps": 30,
        "frames": 81,
        "fps": 16,
        "height": 480,
        "width": 832,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "video": path,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })

with Path("experiments.jsonl").open("a", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
print("Записано измерений:", len(records))
