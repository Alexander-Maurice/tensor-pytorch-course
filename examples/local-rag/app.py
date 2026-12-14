import gradio as gr
import requests

from rag import answer


def chat(question):
    if not question or not question.strip():
        return "Введите вопрос", ""
    try:
        text, sources = answer(question.strip())
        return text, "\n".join(sources)
    except requests.RequestException as error:
        raise gr.Error("Ollama недоступна. Запусти сервер и проверь qwen2.5:3b через ollama list.") from error
    except Exception as error:
        raise gr.Error(f"RAG не выполнен: {error}") from error


demo = gr.Interface(
    chat, gr.Textbox(label="Вопрос по документам"), [gr.Textbox(label="Ответ", lines=6), gr.Textbox(label="Найденные источники")],
    title="Локальный RAG",
    description="Ответы строятся по локальному ChromaDB и Ollama. Проверяй источник перед использованием.",
)

if __name__ == "__main__":
    demo.launch()
