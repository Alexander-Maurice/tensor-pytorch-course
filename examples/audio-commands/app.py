from pathlib import Path

import gradio as gr
import torch
import torchaudio

from src.features import extract_features, make_mel
from src.model import AudioCNN

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/audio.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
config = {key: checkpoint[key] for key in ["sample_rate", "n_mels", "n_fft", "hop_length"]}
mel = make_mel(config)
model = AudioCNN(len(classes))
model.load_state_dict(checkpoint["model"])
model.eval()


def predict(audio_path):
    if audio_path is None:
        return {}
    try:
        waveform, sample_rate = torchaudio.load(audio_path)
        features = extract_features(waveform, sample_rate, mel, config).unsqueeze(0)
        with torch.inference_mode():
            probabilities = model(features).softmax(1)[0]
        return {classes[i]: float(probabilities[i]) for i in range(len(classes))}
    except (ValueError, RuntimeError, OSError) as error:
        print(error)
        raise gr.Error("Не удалось прочитать WAV. Загрузите короткую запись одной из четырёх команд.") from error


demo = gr.Interface(
    predict,
    gr.Audio(type="filepath", label="Команда длиной около секунды"),
    gr.Label(num_top_classes=4),
    title="Голосовые команды",
    description="Только yes, no, up и down. Тишина и другие слова не имеют отдельного класса.",
)

if __name__ == "__main__":
    demo.launch()
