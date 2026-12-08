from pathlib import Path

import gradio as gr
from fastai.vision.all import load_learner

from pet_labels import pet_label  # noqa: F401 — тот же импортируемый модуль, что при обучении

ROOT = Path(__file__).resolve().parent
learn = load_learner(ROOT / "artifacts/pets.pkl", cpu=True)


def predict(image):
    if image is None:
        return {}
    _, _, probabilities = learn.predict(image)
    return {
        str(label): float(probability)
        for label, probability in zip(learn.dls.vocab, probabilities)
    }


demo = gr.Interface(
    predict,
    gr.Image(type="pil", label="Фотография питомца"),
    gr.Label(num_top_classes=2),
    title="Кошка или собака?",
    description="fastai + ResNet18. Только два класса; модель может ошибаться.",
)

if __name__ == "__main__":
    demo.launch()
