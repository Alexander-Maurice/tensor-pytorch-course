import gradio as gr
from transformers import pipeline

MODEL_ID = "ВАШ-ЛОГИН/rubert-review-classifier"
classifier = pipeline("text-classification", model=MODEL_ID)


def predict(text):
    if not text or not text.strip():
        return {}
    results = classifier(text, truncation=True, max_length=256, top_k=None)[0]
    return {item["label"]: float(item["score"]) for item in results}


demo = gr.Interface(
    predict,
    gr.Textbox(lines=4, label="Отзыв"),
    gr.Label(label="Тональность"),
    examples=[["Всё получилось, спасибо!"], ["Пример совсем не запускается"]],
    title="Тональность отзыва",
    description="Учебная модель: возможны ошибки на сарказме и неоднозначных текстах.",
)

if __name__ == "__main__":
    demo.launch()
