import json
from datetime import datetime, timezone
from pathlib import Path

from src.audio_model import MODEL_ID
from src.render import render_audio

prompts = [
    "Soft piano, slow tempo, warm ambient pads",
    "Electronic drums, steady rhythm, minimalist synthesizer",
    "Acoustic guitar, gentle melody, quiet folk mood",
]
records = []
for index, prompt in enumerate(prompts):
    path, elapsed_seconds = render_audio(prompt, seconds=5, seed=42 + index)
    records.append({
        "model": MODEL_ID,
        "prompt": prompt,
        "seconds": 5,
        "seed": 42 + index,
        "guidance_scale": 3.0,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "wav": path,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })

with Path("experiments.jsonl").open("a", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
print("Записано измерений:", len(records))
