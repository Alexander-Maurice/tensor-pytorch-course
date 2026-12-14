import type { Project } from '@/types/course'

export const generativeProjects: Project[] = [
  {
    slug: 'text-char-generator',
    mode: 'С нуля',
    title: 'Генератор текста на своём корпусе',
    shortTitle: 'Текст · CharGRU',
    tagline: 'Обучаем небольшую рекуррентную сеть предсказывать следующий символ и превращаем её в генератор продолжений.',
    description: 'Соберём посимвольную языковую модель на чистом PyTorch: подготовим корпус, обучим GRU, добавим temperature и top-k sampling, сохраним словарь и опубликуем генератор.',
    level: 'Погружение',
    duration: '4–6 часов',
    modality: 'Текст',
    stack: ['PyTorch', 'GRU', 'Top-k sampling', 'Gradio'],
    result: 'Space принимает начало строки и дописывает текст в стиле учебного корпуса с регулируемой случайностью.',
    prerequisites: ['Текст и токены', 'Autograd', 'Validation', 'Gradio'],
    steps: [
      {
        title: 'Готовим корпус и словарь символов',
        goal: 'Превратить обычный UTF-8 текст в последовательность целых чисел.',
        body: [
          'Возьми собственные тексты или материалы с разрешённым использованием: например, общественное достояние. Не включай переписку, пароли и личные данные. Модель может воспроизводить фрагменты обучающего корпуса.',
          'Наш словарь — не слова, а все встретившиеся символы, включая пробел и перевод строки. Каждый символ получает номер. Отрезаем последние 10% текста для validation до генерации обучающих окон.',
        ],
        code: {
          title: 'src/corpus.py',
          language: 'python',
          code: `from pathlib import Path

import torch

SEQ_LEN = 64


def load_corpus(path="data/corpus.txt"):
    text = Path(path).read_text(encoding="utf-8")
    chars = sorted(set(text))
    if len(chars) < 2:
        raise ValueError("В корпусе должно быть хотя бы два разных символа")
    stoi = {char: index for index, char in enumerate(chars)}
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    split = int(len(encoded) * 0.9)
    train_data = encoded[:split]
    val_data = encoded[split:]
    for name, data in [("train", train_data), ("validation", val_data)]:
        if len(data) <= SEQ_LEN:
            raise ValueError(f"Часть {name} короче {SEQ_LEN + 1} символов")
    return chars, train_data, val_data


def get_batch(data, batch_size=32, generator=None):
    if len(data) <= SEQ_LEN:
        raise ValueError(f"Нужно минимум {SEQ_LEN + 1} символов")
    # high не включается: последний допустимый start равен len(data) - SEQ_LEN - 1.
    starts = torch.randint(0, len(data) - SEQ_LEN, (batch_size,), generator=generator)
    x = torch.stack([data[start:start + SEQ_LEN] for start in starts])
    y = torch.stack([data[start + 1:start + SEQ_LEN + 1] for start in starts])
    return x, y

chars, train_data, val_data = load_corpus()
print("Словарь:", len(chars), "train:", len(train_data), "validation:", len(val_data))`,
        },
        check: 'Файл читается как UTF-8, словарь содержит нужные буквы и пробелы, validation не пуст и не перемешан с train.',
      },
      {
        title: 'Нарезаем последовательности и собираем GRU',
        goal: 'На каждой позиции предсказывать следующий символ.',
        body: [
          'Для окна «Привет» целью будет «ривет…»: вход и ответ сдвинуты на один символ. Батч имеет форму [batch, sequence], а модель выдаёт логиты [batch, sequence, vocab].',
          'Embedding превращает номер символа в обучаемый вектор. GRU проходит последовательность и обновляет скрытое состояние. Linear переводит состояние в оценки всех возможных следующих символов.',
        ],
        code: {
          title: 'src/model.py',
          language: 'python',
          code: `from torch import nn


class CharGRU(nn.Module):
    def __init__(self, vocab_size, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, 64)
        self.gru = nn.GRU(64, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        output, hidden = self.gru(x, hidden)
        return self.head(output), hidden

model = CharGRU(len(chars))
x, y = get_batch(train_data)
logits, hidden = model(x)
print(x.shape, logits.shape, hidden.shape)`,
        },
        check: 'Логиты имеют форму [32, 64, vocab], скрытое состояние — [1, 32, 128], а y сдвинут на один символ.',
      },
      {
        title: 'Обучаем и сохраняем модель со словарём',
        goal: 'Получить чекпоинт, которого достаточно для самостоятельного inference.',
        body: [
          'CrossEntropyLoss принимает логиты без Softmax. Плоские размеры [batch × sequence, vocab] и [batch × sequence] позволяют сравнить каждый прогноз с правильным следующим символом.',
          'Начни с 2 000 шагов и наблюдай средний validation loss на 20 один раз зафиксированных случайных окнах. Если train loss падает, а validation растёт, модель запоминает корпус. В чекпоинт сохраняем не только веса, но и chars и размеры.',
        ],
        code: {
          title: 'src/train.py',
          language: 'python',
          code: `from pathlib import Path

import torch
from torch import nn

from src.corpus import get_batch, load_corpus
from src.model import CharGRU


@torch.inference_mode()
def evaluate(model, batches, loss_fn, device):
    was_training = model.training
    model.eval()
    losses = []
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        losses.append(loss_fn(logits.flatten(0, 1), y.flatten()).item())
    model.train(was_training)
    return sum(losses) / len(losses)


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chars, train_data, val_data = load_corpus()
    print("Символов:", len(chars), "train:", len(train_data), "validation:", len(val_data))

    model = CharGRU(len(chars), hidden_size=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Одни и те же окна используются при каждой проверке.
    val_generator = torch.Generator().manual_seed(123)
    val_batches = [get_batch(val_data, 16, val_generator) for _ in range(20)]
    best_loss = float("inf")
    Path("artifacts").mkdir(exist_ok=True)

    x, y = get_batch(train_data)
    logits, hidden = model(x.to(device))
    assert logits.shape == (32, 64, len(chars))
    assert hidden.shape == (1, 32, 128)

    for step in range(2000):
        model.train()
        x, y = get_batch(train_data)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = loss_fn(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 250 == 0 or step == 1999:
            val_loss = evaluate(model, val_batches, loss_fn, device)
            print(f"step={step}: train={loss.item():.4f}, val={val_loss:.4f}")
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({
                    "model": model.state_dict(),
                    "chars": chars,
                    "hidden_size": model.hidden_size,
                    "seq_len": 64,
                }, "artifacts/char_gru.pt")


if __name__ == "__main__":
    main()`,
        },
        check: 'Loss конечный и в целом снижается, validation сравнивается на одинаковых 20 окнах, чекпоинт загружается на CPU.',
      },
      {
        title: 'Добавляем temperature, top-k и seed',
        goal: 'Выбирать следующий символ из распределения, а не всегда брать argmax.',
        body: [
          'Argmax часто зацикливается на одном продолжении. Мы делим логиты на temperature: меньше 1 делает выбор осторожнее, больше 1 — случайнее. Затем оставляем только k самых вероятных символов и выбираем из них через torch.multinomial.',
          'Скрытое состояние переходит от одного нового символа к следующему. Seed делает эксперимент повторяемым на одном устройстве, но разные backend могут дать немного разные результаты.',
        ],
        code: {
          title: 'src/generate.py',
          language: 'python',
          code: `import torch


def generate_text(model, chars, stoi, prompt, length=300, temperature=0.8, top_k=8, seed=42):
    if not prompt:
        raise ValueError("Введите начало текста")
    if len(prompt) > 200:
        raise ValueError("Начало текста должно быть не длиннее 200 символов")
    if not 1 <= length <= 500:
        raise ValueError("Длина продолжения должна быть от 1 до 500")
    if temperature <= 0:
        raise ValueError("Temperature должна быть больше нуля")
    if top_k < 1:
        raise ValueError("top_k должен быть не меньше 1")
    unknown = sorted(set(prompt) - set(chars))
    if unknown:
        raise ValueError(f"Незнакомые символы: {unknown}")

    device = next(model.parameters()).device
    random_source = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.tensor([[stoi[char] for char in prompt]], device=device)
    model.eval()
    result = list(prompt)
    hidden = None

    with torch.inference_mode():
        logits, hidden = model(x, hidden)
        for _ in range(length):
            next_logits = logits[:, -1, :] / temperature
            values, indices = next_logits.topk(min(top_k, len(chars)))
            filtered = torch.full_like(next_logits, float("-inf"))
            filtered.scatter_(1, indices, values)
            next_id = torch.multinomial(filtered.softmax(-1), 1, generator=random_source)
            result.append(chars[next_id.item()])
            logits, hidden = model(next_id, hidden)

    return "".join(result)`,
        },
        check: 'Одинаковый seed повторяет результат на одном устройстве, temperature меняет разнообразие, незнакомый символ даёт понятную ошибку.',
      },
      {
        title: 'Собираем текстовый интерфейс',
        goal: 'Загрузить чекпоинт один раз и дать пользователю безопасные ограничения.',
        body: [
          'weights_only=True подходит здесь потому, что чекпоинт содержит тензоры и простые Python-значения. Словарь восстанавливается из файла, а не собирается заново.',
          'Ограничиваем длину продолжения и temperature. Пустой prompt и неизвестные символы превращаются в короткое сообщение Gradio. В описании честно называем результат учебной посимвольной моделью, а не фактическим ответчиком.',
        ],
        code: {
          title: 'app.py',
          language: 'python',
          code: `from pathlib import Path

import gradio as gr
import torch

from src.generate import generate_text
from src.model import CharGRU

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/char_gru.pt", map_location="cpu", weights_only=True)
chars = checkpoint["chars"]
stoi = {char: index for index, char in enumerate(chars)}
model = CharGRU(len(chars), checkpoint["hidden_size"])
model.load_state_dict(checkpoint["model"])
model.eval()


def continue_text(prompt, length, temperature, seed):
    try:
        return generate_text(
            model, chars, stoi, prompt, int(length), float(temperature), top_k=8, seed=int(seed)
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error


demo = gr.Interface(
    continue_text,
    inputs=[
        gr.Textbox(label="Начало текста", lines=3, max_length=200),
        gr.Slider(50, 500, value=250, step=50, label="Новых символов"),
        gr.Slider(0.2, 1.5, value=0.8, step=0.1, label="Temperature"),
        gr.Slider(0, 10000, value=42, step=1, label="Seed"),
    ],
    outputs=gr.Textbox(label="Продолжение", lines=10),
    title="Посимвольный генератор CharGRU",
    description="Учебная модель имитирует свой корпус и не проверяет факты.",
)

if __name__ == "__main__":
    demo.launch()`,
        },
        check: 'Модель не загружается повторно при клике, границы слайдеров соблюдаются, ошибки входа читаемы.',
      },
      {
        title: 'Публикуем лёгкий inference Space',
        goal: 'Перенести только необходимое и проверить один эталонный seed.',
        body: [
          'Для inference не нужны корпус и optimizer. Загружаем app.py, определения модели и генерации, чекпоинт и зависимости. Источник и лицензию корпуса укажи в README или отдельном CORPUS.md.',
          'После push дождись Running и сравни эталонное продолжение с локальным. Если результат отличается, проверь chars, веса, seed и устройство. Не обещай смысловой точности: проект демонстрирует механизм авторегрессионной генерации.',
        ],
        code: {
          title: 'Файлы Space',
          language: 'bash',
          code: `# space/
# app.py
# src/model.py
# src/generate.py
# artifacts/char_gru.pt
# requirements.txt: torch, gradio
# README.md: задача, корпус, лицензия, ограничения

git add app.py src/model.py src/generate.py artifacts/char_gru.pt requirements.txt README.md
git commit -m "Deploy character GRU generator"
git remote add space https://huggingface.co/spaces/ВАШ-ЛОГИН/char-gru
git push space main`,
        },
        check: 'Space запускается без data/corpus.txt, эталонный запрос работает, README не выдаёт модель за большой языковой ассистент.',
      },
    ],
    pitfalls: [
      { title: 'Модель повторяет один символ', text: 'Проверь сдвиг x/y, качество корпуса и learning rate. Для sampling используй temperature и top-k, а не только argmax.' },
      { title: 'Prompt содержит неизвестный символ', text: 'Не заменяй его молча: покажи список незнакомых символов или добавь их в словарь и переобучи модель.' },
      { title: 'Validation loss растёт', text: 'Уменьши hidden_size или обучение, увеличь разнообразие корпуса и сохраняй лучший validation-чекпоинт.' },
      { title: 'Генератор воспроизводит приватный фрагмент', text: 'Удали такие данные из корпуса и переобучи модель. Не публикуй чекпоинт, обученный на секретах.' },
    ],
    docs: [
      { label: 'PyTorch: Generating Names with Character-Level RNN', url: 'https://docs.pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html' },
      { label: 'torch.nn.GRU', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html' },
      { label: 'torch.multinomial', url: 'https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html' },
    ],
  },
  {
    slug: 'musicgen-audio',
    mode: 'Готовая модель',
    title: 'Генератор музыки по описанию',
    shortTitle: 'Аудио · MusicGen',
    tagline: 'Превращаем текстовое описание в короткий WAV и учимся управлять длительностью, seed и временем ответа.',
    description: 'Подключим MusicGen Small через Transformers, сгенерируем аудиотокены, декодируем их в WAV и соберём некоммерческое учебное демо на Hugging Face Spaces.',
    level: 'Погружение',
    duration: '2–4 часа + загрузка модели',
    modality: 'Аудио',
    stack: ['PyTorch', 'Transformers', 'MusicGen', 'Gradio'],
    result: 'Space создаёт короткий музыкальный фрагмент по текстовому описанию и позволяет прослушать или скачать WAV.',
    prerequisites: ['Аудио и sample rate', 'Предобученные модели', 'Hugging Face', 'Gradio'],
    steps: [
      {
        title: 'Проверяем задачу, ресурсы и лицензию',
        goal: 'Понять границы модели до скачивания весов.',
        body: [
          'MusicGen Small генерирует музыку по тексту через авторегрессионные аудиотокены и нейронный аудиокодек. Это не синтезатор речи и не инструмент точного копирования заданной мелодии.',
          'Весы MusicGen распространяются по CC-BY-NC 4.0: это некоммерческая лицензия с указанием авторства. Код AudioCraft имеет отдельную лицензию. Для проекта укажи модель и условия в README, а перед любым коммерческим применением проверь права отдельно.',
        ],
        code: {
          title: 'Окружение',
          language: 'bash',
          code: `python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers scipy gradio

# MODEL_ID для всех следующих шагов:
# facebook/musicgen-small`,
        },
        check: 'В карточке модели прочитаны лицензия и ограничения, свободного места хватает на веса и кэш, задача остаётся учебной.',
      },
      {
        title: 'Загружаем процессор и модель один раз',
        goal: 'Повторно использовать веса и одинаково подготавливать каждый prompt.',
        body: [
          'AutoProcessor превращает текст в тензоры для замороженного текстового кодировщика. MusicgenForConditionalGeneration генерирует дискретные коды и декодирует их в волну.',
          'На CUDA используем float16, на CPU — float32. Модель и inputs должны находиться на одном устройстве. Первый запуск скачает веса; последующие смогут использовать локальный кэш.',
        ],
        code: {
          title: 'src/audio_model.py',
          language: 'python',
          code: `import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

MODEL_ID = "facebook/musicgen-small"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = MusicgenForConditionalGeneration.from_pretrained(MODEL_ID, dtype=dtype).to(device)
model.eval()

print("Device:", device)
print("Audio sample rate:", model.config.audio_encoder.sampling_rate)`,
        },
        check: 'Модель загружается без trust_remote_code, sample rate читается из конфигурации, повторный запуск использует кэш.',
      },
      {
        title: 'Генерируем и сохраняем короткий WAV',
        goal: 'Управлять длительностью и повторяемостью одного фрагмента.',
        body: [
          'max_new_tokens ограничивает длину последовательности аудиокодов. Для MusicGen ориентировочно 50 токенов соответствуют одной секунде, поэтому начнём с 3–8 секунд. Это ограничение вычислений, а не гарантия законченной музыкальной композиции.',
          'Выход модели имеет размеры [batch, channels, samples]. Берём первый моноканал, переносим на CPU и сохраняем с частотой из конфигурации. Временное имя должно быть уникальным, чтобы два пользователя не перезаписали один файл.',
        ],
        code: {
          title: 'src/render.py',
          language: 'python',
          code: `import tempfile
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

path, elapsed = render_audio("Gentle piano and soft ambient pads, calm mood")
print(path, elapsed)`,
        },
        check: 'WAV открывается, длительность близка к выбранной, одинаковый seed повторяется на одном устройстве, пути уникальны.',
      },
      {
        title: 'Делаем интерфейс с понятными ограничениями',
        goal: 'Дать пользователю prompt, длительность и seed без доступа к внутренним файлам.',
        body: [
          'Модель загружена на уровне модуля, а функция только выполняет generation. gr.Audio с типом filepath принимает путь к созданному WAV и показывает плеер.',
          'Описывай жанр, инструменты, темп и настроение. Не проси модель копировать конкретного исполнителя или существующую песню. Пустой prompt превращаем в короткое сообщение.',
        ],
        code: {
          title: 'app.py',
          language: 'python',
          code: `import tempfile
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
    demo.queue(default_concurrency_limit=1).launch()`,
        },
        check: 'Плеер появляется, пустой prompt обрабатывается, одновременные запросы встают в очередь, а не создают копии модели.',
      },
      {
        title: 'Оцениваем не только факт создания файла',
        goal: 'Зафиксировать качество, задержку и условия каждого эксперимента.',
        body: [
          'Прослушай несколько разных описаний: спокойное пианино, электронный ритм, акустические инструменты. Отметь соответствие prompt, артефакты, повторяемость и реальное время генерации.',
          'Сохраняй MODEL_ID, seed, длительность, реальную задержку и настройки вместе с результатом. Файл WAV сам по себе не объясняет, как он получен. Не публикуй удачный единственный пример как гарантию общего качества.',
        ],
        code: {
          title: 'Журнал экспериментов',
          language: 'python',
          code: `import json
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
        file.write(json.dumps(record, ensure_ascii=False) + "\\n")
print("Записано измерений:", len(records))`,
        },
        check: 'Есть минимум три разных прослушанных теста, записаны задержка и настройки, неудачные результаты не скрыты.',
      },
      {
        title: 'Деплой с учётом лицензии и очереди',
        goal: 'Проверить холодный старт и реальный WAV в Space.',
        body: [
          'В Space нужны app.py, модули загрузки и генерации, requirements.txt и README.md. Веса скачаются при первом запуске, поэтому холодный старт может быть долгим. CPU подходит для демонстрации, но очередь и задержку нужно измерить; GPU ускорит генерацию.',
          'Зафиксируй совместимые версии после чистого локального запуска. В README укажи MusicGen Small, CC-BY-NC 4.0, учебное назначение и ограничение длительности. Не храни пользовательские prompt и WAV без необходимости.',
        ],
        code: {
          title: 'Публикация',
          language: 'bash',
          code: `# requirements.txt:
# torch
# transformers
# scipy
# gradio

python app.py
# Проверь эталонный prompt и seed

git add app.py src requirements.txt README.md
git commit -m "Deploy MusicGen audio generator"
git remote add space https://huggingface.co/spaces/ВАШ-ЛОГИН/musicgen-sketch
git push space main`,
        },
        check: 'Space дошёл до Running, холодный старт завершился, эталонный WAV воспроизводится, лицензия видна пользователю.',
      },
    ],
    pitfalls: [
      { title: 'Слишком долгое ожидание', text: 'Уменьши секунды, оставь batch=1 и concurrency=1, измерь время на целевом CPU/GPU. Не обещай мгновенный ответ.' },
      { title: 'Не хватает памяти', text: 'Используй musicgen-small, сократи max_new_tokens и не загружай модель внутри функции. Для больших версий нужен другой бюджет памяти.' },
      { title: 'WAV не воспроизводится', text: 'Проверь форму [channels, samples], переход на CPU, sample rate и уникальный путь. Посмотри минимум, максимум и наличие NaN.' },
      { title: 'Нужен коммерческий продукт', text: 'Остановись и проверь лицензии модели, весов и возможного использования результатов. CC-BY-NC не означает свободное коммерческое применение.' },
    ],
    docs: [
      { label: 'Transformers: MusicGen', url: 'https://huggingface.co/docs/transformers/model_doc/musicgen' },
      { label: 'Карточка MusicGen Small', url: 'https://huggingface.co/facebook/musicgen-small' },
      { label: 'Gradio Audio', url: 'https://www.gradio.app/docs/gradio/audio' },
    ],
  },
  {
    slug: 'wan-text-video',
    mode: 'Готовая модель',
    title: 'Генератор короткого видео по тексту',
    shortTitle: 'Видео · Wan2.1',
    tagline: 'Запускаем text-to-video diffusion pipeline, экспортируем MP4 и честно измеряем GPU-память и время.',
    description: 'Подключим Wan2.1-T2V-1.3B через Diffusers, создадим пятисекундный клип 480p, добавим negative prompt и seed, затем подготовим GPU Space.',
    level: 'Погружение',
    duration: '3–5 часов + загрузка модели',
    modality: 'Видео',
    stack: ['PyTorch', 'Diffusers', 'Wan2.1', 'Gradio'],
    result: 'GPU Space создаёт MP4 длиной около пяти секунд по описанию сцены и движения.',
    prerequisites: ['Видео и кадры', 'Генеративные модели', 'Hugging Face', 'Деплой'],
    steps: [
      {
        title: 'Проверяем GPU, лицензию и границы задачи',
        goal: 'Не начинать тяжёлый запуск на заведомо неподходящем оборудовании.',
        body: [
          'Wan2.1-T2V-1.3B генерирует короткие видео по тексту. Не переносим на него автоматически оценку ~13 ГБ VRAM из другого оптимизированного примера Diffusers с 14B: память зависит от модели, разрешения, кадров и offload. Наш benchmark измеряет именно выбранную конфигурацию 1.3B. Полный запуск на CPU не является практичным маршрутом проекта.',
          'Модель Wan2.1 опубликована под Apache 2.0, но это не отменяет закон, права людей и запрет вредоносных deepfake. Прочитай карточку модели. Мы используем вымышленные сцены и не создаём ролики реальных людей без согласия.',
        ],
        code: {
          title: 'Проверка оборудования',
          language: 'python',
          code: `import torch

assert torch.cuda.is_available(), "Нужна NVIDIA CUDA GPU"
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM, GiB:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
print("bfloat16:", torch.cuda.is_bf16_supported())`,
        },
        check: 'CUDA доступна, GPU поддерживает bfloat16, памяти достаточно с запасом, карточка и лицензия модели прочитаны.',
      },
      {
        title: 'Загружаем WanPipeline',
        goal: 'Собрать текстовый кодировщик, diffusion transformer, scheduler и видео-VAE.',
        body: [
          'AutoencoderKLWan отвечает за латентное представление видео, WanPipeline соединяет компоненты, а UniPCMultistepScheduler управляет шагами удаления шума. VAE загружаем в float32, остальной pipeline — в bfloat16, как в официальном примере.',
          'enable_model_cpu_offload() по очереди переносит активные компоненты на GPU и снижает постоянное удержание весов в VRAM. Это не гарантия отсутствия пикового OOM. Не включай незнакомый trust_remote_code: используем встроенную реализацию Diffusers.',
        ],
        code: {
          title: 'src/video_model.py',
          language: 'python',
          code: `import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

if not torch.cuda.is_available():
    raise RuntimeError("Для этого проекта нужна NVIDIA CUDA GPU")

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.float32)
pipe = WanPipeline.from_pretrained(MODEL_ID, vae=vae, dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
# По очереди переносит активные компоненты на GPU, снижая постоянный расход VRAM.
pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=False)`,
        },
        check: 'Pipeline загружается из встроенных классов Diffusers, CPU offload включён, ошибки скачивания и лицензии отсутствуют.',
      },
      {
        title: 'Генерируем 81 кадр и экспортируем MP4',
        goal: 'Получить повторяемый короткий ролик с ограниченным числом шагов.',
        body: [
          'Настройки 480×832, 81 кадр и 16 fps дают примерно пять секунд. Сначала используем 30 diffusion-шагов как компромисс качества и времени, затем сравним с другим числом шагов на том же seed.',
          'Prompt описывает объект, действие, окружение и движение камеры. negative_prompt перечисляет нежелательные артефакты. export_to_video принимает кадры и создаёт MP4; уникальный временный путь защищает параллельные запросы.',
        ],
        code: {
          title: 'src/render_video.py',
          language: 'python',
          code: `import tempfile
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

path, elapsed = render_video(
    "A small paper boat floats across a calm pond at sunrise, gentle ripples, slow cinematic camera movement"
)
print(path, elapsed)`,
        },
        check: 'MP4 открывается, содержит 81 кадр при 16 fps, движение видно, одинаковый seed воспроизводится на одном окружении.',
      },
      {
        title: 'Создаём очередь Gradio вместо гонки за GPU',
        goal: 'Дать пользователю один контролируемый запрос за раз.',
        body: [
          'Pipeline создан заранее. Пользователь управляет только prompt, seed и числом шагов. gr.Video принимает путь к готовому MP4. Очередь с default_concurrency_limit=1 не даёт двум тяжёлым запросам одновременно исчерпать память.',
          'Ошибку памяти показываем кратко, а технические подробности оставляем в серверном журнале. Не разрешай пользователю задавать произвольный MODEL_ID или путь к файлу.',
        ],
        code: {
          title: 'app.py',
          language: 'python',
          code: `import tempfile
import time
from pathlib import Path

import gradio as gr
import torch

from src.render_video import render_video


def cleanup_old_video(max_age_seconds=3600):
    cutoff = time.time() - max_age_seconds
    for path in Path(tempfile.gettempdir()).glob("wan-*.mp4"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError as error:
            print("Не удалось удалить временный MP4:", error)


def generate_video(prompt, seed, steps):
    try:
        cleanup_old_video()
        path, _ = render_video(prompt, int(seed), int(steps))
        return path
    except ValueError as error:
        raise gr.Error(str(error)) from error
    except (torch.OutOfMemoryError, RuntimeError) as error:
        print(error)
        raise gr.Error("Не хватило GPU-памяти или генерация прервалась. Используйте GPU с большим запасом VRAM; уменьшение шагов влияет на время, но не решает пиковый OOM.") from error


demo = gr.Interface(
    generate_video,
    inputs=[
        gr.Textbox(label="Сцена и движение", placeholder="A paper boat floats on a pond, slow camera zoom", lines=4, max_length=500),
        gr.Slider(0, 10000, value=42, step=1, label="Seed"),
        gr.Slider(10, 50, value=30, step=5, label="Diffusion-шаги"),
    ],
    outputs=gr.Video(label="Сгенерированный MP4"),
    title="Wan2.1 — пятисекундный видеоэскиз",
    description="Требуется подходящая CUDA GPU. Только вымышленные сцены; не создавайте deepfake реальных людей.",
)

if __name__ == "__main__":
    demo.queue(max_size=4, default_concurrency_limit=1).launch()`,
        },
        check: 'Пустой prompt и OOM дают понятные сообщения, запросы выполняются последовательно, MP4 отображается в плеере.',
      },
      {
        title: 'Измеряем задержку и пиковую память',
        goal: 'Выбирать железо по наблюдениям, а не по ощущениям.',
        body: [
          'Замерь несколько безопасных сцен при фиксированных 81 кадре и 30 шагах. Сохрани prompt, seed, MODEL_ID, версии, время и пиковую CUDA-память. Сравни 20, 30 и 40 шагов, меняя только этот параметр.',
          'Просматривай кадры, а не только первый: в середине могут появляться деформации или исчезать объекты. Укажи в README, что модель может неверно следовать prompt и создавать неправдоподобное движение.',
        ],
        code: {
          title: 'Простой benchmark',
          language: 'python',
          code: `import json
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
        file.write(json.dumps(record, ensure_ascii=False) + "\\n")
print("Записано измерений:", len(records))`,
        },
        check: 'В журнале есть минимум три измерения, пиковая память не упирается в предел, качество проверено по всему ролику.',
      },
      {
        title: 'Публикуем на подходящем GPU Space',
        goal: 'Сделать воспроизводимый деплой без обещания бесплатного CPU.',
        body: [
          'Создай Gradio Space и выбери GPU с поддержкой bfloat16 и достаточным запасом VRAM; актуальные тарифы и доступность проверь в интерфейсе Hugging Face. ZeroGPU можно исследовать отдельно, но квоты и предел времени могут не подойти для такого ролика.',
          'Добавь зависимости Diffusers, Transformers, Accelerate, imageio и FFmpeg-обёртку. Веса скачаются при холодном старте. После push дождись Running, выполните один эталонный prompt и проверь логи, время и плеер. Постоянный GPU может быть платным.',
        ],
        code: {
          title: 'Файлы и публикация',
          language: 'bash',
          code: `# requirements.txt:
# torch
# diffusers
# transformers
# accelerate
# sentencepiece
# ftfy
# imageio
# imageio-ffmpeg
# gradio

python app.py
# Убедись, что локальный CUDA-тест завершён

git add app.py src requirements.txt README.md
git commit -m "Deploy Wan text-to-video generator"
git remote add space https://huggingface.co/spaces/ВАШ-ЛОГИН/wan-video
git push space main
# В Settings Space выбери подходящий GPU и проверь Running`,
        },
        check: 'GPU и стоимость указаны явно, холодный старт прошёл, эталонный MP4 создан, очередь и ограничения описаны.',
      },
    ],
    pitfalls: [
      { title: 'CUDA out of memory', text: 'Оставь batch=1 и одну генерацию, перезапусти процесс и выбери GPU с большим запасом VRAM. Не увеличивай разрешение и число кадров. Уменьшение diffusion-шагов сокращает время, но не решает пиковый OOM.' },
      { title: 'Space превышает время ответа', text: 'Сократи шаги для демо и измерь реальную задержку. Если квота или лимит ZeroGPU не подходит, используй подходящий постоянный GPU.' },
      { title: 'Видео почти неподвижное или деформированное', text: 'Опиши конкретное движение, сравни seed и число шагов. Не исправляй всё сразу: меняй один параметр за эксперимент.' },
      { title: 'Не создаётся MP4', text: 'Проверь imageio-ffmpeg и доступность FFmpeg, уникальный путь и то, что frames содержит последовательность кадров, а не латенты.' },
    ],
    docs: [
      { label: 'Diffusers: WanPipeline', url: 'https://huggingface.co/docs/diffusers/api/pipelines/wan' },
      { label: 'Карточка Wan2.1-T2V-1.3B', url: 'https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers' },
      { label: 'Hugging Face Spaces: GPU', url: 'https://huggingface.co/docs/hub/spaces-gpus' },
      { label: 'ZeroGPU', url: 'https://huggingface.co/docs/hub/spaces-zerogpu' },
    ],
  },
]
