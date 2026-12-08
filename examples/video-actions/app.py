import gradio as gr

from src.predict import load_action_model, predict_clip
from src.video import load_clip

model, weights = load_action_model()


def predict(video_path):
    if video_path is None:
        return {}
    try:
        clip, _ = load_clip(video_path)
        results = predict_clip(clip, model, weights)
        return {item["action"]: item["score"] for item in results}
    except (ValueError, RuntimeError, OSError) as error:
        print(error)
        raise gr.Error("Не удалось прочитать ролик. Используйте MP4/H.264 длиной до 8 секунд.") from error


demo = gr.Interface(
    predict,
    gr.Video(label="Короткое видео до 8 секунд"),
    gr.Label(num_top_classes=5),
    title="Что происходит в видео?",
    description="R3D-18 / Kinetics-400. Модель знает ограниченный список действий.",
)

if __name__ == "__main__":
    demo.launch()
