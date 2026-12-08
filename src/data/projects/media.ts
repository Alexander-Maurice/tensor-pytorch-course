import type { Project } from '@/types/course'

export const mediaProjects: Project[] = [
  {
    slug: 'audio-commands',
    mode: 'С нуля',
    title: 'Распознаватель голосовых команд',
    shortTitle: 'Аудио · Спектрограммы',
    tagline: 'Превращаем секунду звука в картинку и обучаем CNN простым командам.',
    description: 'Возьмём Speech Commands, приведём записи к одному формату, обучим компактную свёрточную сеть и опубликуем аудио-демо.',
    level: 'Погружение',
    duration: '4–6 часов',
    modality: 'Аудио',
    stack: ['PyTorch', 'Torchaudio', 'MelSpectrogram', 'Gradio'],
    result: 'Приложение принимает WAV и возвращает наиболее вероятную голосовую команду.',
    prerequisites: ['Аудио и спектрограммы', 'Свёрточная модель', 'Validation', 'Gradio'],
    steps: [
      {
        title: 'Сужаем задачу до нескольких команд',
        goal: 'Сделать учебный проект быстрым и проверяемым.',
        body: ['Начни с команд yes, no, up и down. Speech Commands содержит короткие записи. Чем меньше классов на первом запуске, тем проще искать проблемы.', 'Сохрани фиксированный список классов. Фоновый шум и неизвестные слова — отдельная более сложная задача; пока честно укажем ограничение.'],
        code: { title: 'Загрузка Speech Commands', language: 'python', code: `from torchaudio.datasets import SPEECHCOMMANDS

COMMANDS = ["yes", "no", "up", "down"]
train_set = SPEECHCOMMANDS("data", download=True, subset="training")
val_set = SPEECHCOMMANDS("data", download=True, subset="validation")

waveform, sample_rate, label, *_ = train_set[0]
print(sample_rate, label, waveform.shape)` },
        check: 'Все выбранные команды есть в данных, sample_rate одинаковый, записи можно прослушать.',
      },
      {
        title: 'Строим одинаковую спектрограмму',
        goal: 'Получить тензор фиксированной формы для любой команды.',
        body: ['Приводим запись к моно и одной секунде, строим MelSpectrogram и переводим в логарифмическую шкалу. Добавляем размер канала: [1, 64, time].', 'Сохрани параметры преобразования вместе с моделью. Если в приложении изменить hop_length или n_mels, вход перестанет соответствовать обучению.'],
        code: { title: 'src/features.py', language: 'python', code: `import torch
import torchaudio

FEATURE_CONFIG = {
    "sample_rate": 16000,
    "n_mels": 64,
    "n_fft": 1024,
    "hop_length": 160,
}


def make_mel(config):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=config["sample_rate"],
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        n_mels=config["n_mels"],
    )


def extract_features(waveform, sample_rate, mel, config):
    target_rate = config["sample_rate"]
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
    waveform = waveform.mean(dim=0)
    if waveform.numel() >= target_rate:
        waveform = waveform[:target_rate]
    else:
        waveform = torch.nn.functional.pad(waveform, (0, target_rate - waveform.numel()))
    features = torch.log(mel(waveform) + 1e-6)
    if not torch.isfinite(features).all():
        raise ValueError("В спектрограмме появились NaN или inf")
    return features.unsqueeze(0)

mel = make_mel(FEATURE_CONFIG)
print(extract_features(waveform, sample_rate, mel, FEATURE_CONFIG).shape)` },
        check: 'У десяти случайных записей одинаковая форма, нет NaN и inf, спектрограммы визуально различаются.',
      },
      {
        title: 'Создаём Dataset и компактную CNN',
        goal: 'Отделить чтение данных от архитектуры.',
        body: ['В полном src/data.py заранее собраны индексы только нужных команд через публичный SPEECHCOMMANDS.get_metadata(index)[2]. __getitem__ читает запись и сопоставляет её метку с COMMANDS.', 'Два свёрточных блока уменьшают картинку звука. AdaptiveAvgPool2d(1) превращает каждую карту признаков в одно число, поэтому линейному слою не нужен размер временной оси.'],
        code: { title: 'src/model.py', language: 'python', code: `from torch import nn


class AudioCNN(nn.Module):
    def __init__(self, classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, classes),
        )

    def forward(self, x):
        return self.net(x)

model = AudioCNN()
print(model(torch.randn(8, 1, 64, 100)).shape)  # [8, 4]` },
        check: 'Случайный батч даёт [batch, 4], а реальный features.unsqueeze(0) проходит через модель.',
      },
      {
        title: 'Обучаем и слушаем ошибки',
        goal: 'Оценить качество по классам и найти проблемные записи.',
        body: ['Используй CrossEntropyLoss и Adam с lr=1e-3. Сохраняй лучшую validation accuracy. На тесте построй матрицу ошибок: какие команды путаются чаще?', 'Обязательно прослушай несколько ошибок. Причина может быть в плохой записи, неверной метке или слишком ранней обрезке. Метрики и уши работают вместе.'],
        code: { title: 'Чекпоинт', language: 'python', code: `torch.save({
    "model": model.state_dict(),
    "classes": COMMANDS,
    "sample_rate": 16000,
    "n_mels": 64,
    "n_fft": 1024,
    "hop_length": 160,
}, "artifacts/audio.pt")

# Во время проверки:
model.eval()
with torch.inference_mode():
    logits = model(features.unsqueeze(0).to(device))
    prediction = logits.argmax(1).item()` },
        check: 'Лучший чекпоинт загружается на CPU, классы и feature-параметры восстанавливаются из него.',
      },
      {
        title: 'Собираем аудио-интерфейс',
        goal: 'Дать пользователю загрузить WAV и получить top-4.',
        body: ['gr.Audio(type="filepath") передаёт путь к загруженному файлу. torchaudio.load читает его, а знакомая extract_features повторяет обучающую подготовку.', 'Ограничь размер загрузки на уровне приложения или инфраструктуры и не сохраняй пользовательские записи без согласия.'],
        code: { title: 'app.py — функция', language: 'python', code: `from pathlib import Path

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
    demo.launch()` },
        check: 'WAV разной частоты корректно ресэмплируется, пустой вход обрабатывается, топ классов отображается.',
      },
      {
        title: 'Деплой с системными зависимостями',
        goal: 'Проверить, что аудио читается не только на твоём компьютере.',
        body: ['В requirements.txt добавь torch, torchaudio и gradio. Torchaudio должен быть совместим с torch; устанавливай согласованные версии. Некоторые аудиоформаты требуют системных кодеков, поэтому для Space начни с WAV.', 'После публикации загрузи один эталонный WAV и сверь вывод. Если возникает ошибка backend, проверь логи и совместимость torch/torchaudio, а не меняй модель.'],
        code: { title: 'Финальная проверка', language: 'bash', code: `python -m venv .audio-check
source .audio-check/bin/activate
pip install -r requirements.txt
python app.py

git add app.py src artifacts/audio.pt requirements.txt README.md
git commit -m "Deploy audio command recognizer"
git push space main` },
        check: 'Один и тот же WAV даёт одинаковый результат локально и в Space; ошибки декодирования объясняются пользователю.',
      },
    ],
    pitfalls: [
      { title: 'Несовместимы torch и torchaudio', text: 'Устанавливай согласованные версии вместе и проверяй импорт в чистом окружении.' },
      { title: 'Форма времени отличается', text: 'AdaptiveAvgPool спасает модель, но лучше сохранить одинаковые параметры спектрограммы.' },
      { title: 'Модель реагирует на тишину', text: 'В текущей задаче нет класса unknown. Добавь его и примеры шума для реального использования.' },
    ],
    docs: [
      { label: 'Torchaudio docs', url: 'https://docs.pytorch.org/audio/stable/index.html' },
      { label: 'Speech Commands Dataset', url: 'https://docs.pytorch.org/audio/stable/generated/torchaudio.datasets.SPEECHCOMMANDS.html' },
      { label: 'Gradio Audio', url: 'https://www.gradio.app/docs/gradio/audio' },
    ],
  },
  {
    slug: 'video-actions',
    mode: 'Готовая модель',
    title: 'Распознаватель действий в видео',
    shortTitle: 'Видео · R3D-18',
    tagline: 'Используем движение между кадрами и публикуем видео-демо без долгого обучения.',
    description: 'Подключим R3D-18 с весами Kinetics-400, выберем информативный клип, проверим top-5 и соберём Space.',
    level: 'Погружение',
    duration: '3–4 часа',
    modality: 'Видео',
    stack: ['PyTorch', 'Torchvision', 'R3D-18', 'Gradio'],
    result: 'Веб-страница принимает короткий ролик и показывает пять вероятных действий.',
    prerequisites: ['Видео и TCHW', 'Предобученные модели', 'Gradio', 'Деплой'],
    steps: [
      {
        title: 'Проверяем границы задачи',
        goal: 'Не обещать модели того, чего она не знает.',
        body: ['R3D-18 с этими весами распознаёт классы Kinetics-400, а не любые действия на свете. Сначала посмотри список categories и выбери тестовые ролики с подходящими действиями.', 'Начни с клипов 2–4 секунды. Длинные видео требуют стратегии объединения нескольких клипов и больше памяти.'],
        code: { title: 'Осмотр классов', language: 'python', code: `from torchvision.models.video import R3D_18_Weights

weights = R3D_18_Weights.DEFAULT
print(len(weights.meta["categories"]))
print(weights.meta["categories"][:20])` },
        check: 'Тестовые действия действительно присутствуют в списке Kinetics-400.',
      },
      {
        title: 'Читаем видео и выбираем клип',
        goal: 'Сохранить порядок кадров и ограничить память.',
        body: ['TorchCodec читает только запрошенные кадры. С dimension_order="NCHW" получаем TCHW: 32 равномерно выбранных кадра, каналы, высота и ширина.', 'До выборки проверяем длительность: файлы длиннее восьми секунд отклоняем. Это ограничение учебного MVP; для длинных роликов нужна стратегия обработки нескольких клипов.'],
        code: { title: 'src/video.py', language: 'python', code: `import torch
from torchcodec.decoders import VideoDecoder


def load_clip(path, frames=32, max_seconds=8):
    decoder = VideoDecoder(path, dimension_order="NCHW")
    metadata = decoder.metadata
    duration = metadata.duration_seconds
    if duration is not None and duration > max_seconds:
        raise ValueError(f"Видео длиннее {max_seconds} секунд")
    frame_count = metadata.num_frames
    if not frame_count:
        raise ValueError("Видео не содержит кадров")
    indices = torch.linspace(0, frame_count - 1, frames).long().tolist()
    clip = decoder.get_frames_at(indices).data
    return clip, {"fps": metadata.average_fps, "duration": duration}

clip, info = load_clip("action.mp4")
print(clip.shape, info)` },
        check: 'Клип имеет форму [32, 3, H, W], кадры идут в исходном порядке, пустое видео даёт понятную ошибку.',
      },
      {
        title: 'Запускаем предобученную модель',
        goal: 'Получить воспроизводимый top-5.',
        body: ['weights.transforms() сам изменит размер и нормализует значения. unsqueeze(0) добавляет batch dimension. Модель и вход переносим на одно устройство.', 'inference_mode отключает градиенты. Softmax применяем только после модели для отображения вероятностей.'],
        code: { title: 'src/predict.py', language: 'python', code: `import torch
from torchvision.models.video import R3D_18_Weights, r3d_18


def load_action_model():
    weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights).eval()
    return model, weights


def predict_clip(clip, model, weights):
    batch = weights.transforms()(clip).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(batch).softmax(1)[0]
    values, indices = probabilities.topk(5)
    return [
        {"action": weights.meta["categories"][index.item()], "score": float(value)}
        for value, index in zip(values, indices)
    ]` },
        check: 'На двух эталонных роликах получены осмысленные top-5, а повторный запуск даёт тот же ответ.',
      },
      {
        title: 'Сравниваем стратегии выбора кадров',
        goal: 'Понять, как подготовка влияет на результат.',
        body: ['Сравни первые 32 кадра, 32 равномерно выбранных кадра и центральный клип. Один ролик может содержать подготовку, само действие и финал — выбор влияет на ответ.', 'Если нужно предсказание для всего ролика, раздели его на несколько перекрывающихся клипов и усредни логиты. Это уже не новая модель, а новая стратегия inference.'],
        code: { title: 'Усреднение нескольких клипов', language: 'python', code: `def average_logits(model, clips):
    model.eval()
    with torch.inference_mode():
        batches = [weights.transforms()(clip).unsqueeze(0) for clip in clips]
        logits = [model(batch) for batch in batches]
        return torch.stack(logits).mean(0).softmax(1)[0]` },
        check: 'Стратегия выбора кадров записана в README и одинакова при сравнении тестов.',
      },
      {
        title: 'Делаем видео-интерфейс',
        goal: 'Показать результат и ошибки без технического шума.',
        body: ['gr.Video передаёт путь к файлу. Мы вызываем load_clip и predict_clip. Пустой вход возвращает пустой словарь, а ошибку чтения превращаем в понятное сообщение через gr.Error.', 'Возвращаем словарь действий и вероятностей в gr.Label. Описание предупреждает о коротких роликах и списке Kinetics.'],
        code: { title: 'app.py', language: 'python', code: `import gradio as gr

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
    demo.launch()` },
        check: 'MP4 работает, пустой вход и повреждённый файл показывают аккуратные состояния, top-5 виден.',
      },
      {
        title: 'Деплой и ограничения ресурсов',
        goal: 'Измерить, справляется ли выбранный CPU с реальным роликом.',
        body: ['Добавь согласованные torch, torchvision, torchcodec и gradio. Веса скачаются при первом запуске; для более надёжного старта можно хранить их в репозитории модели и загружать явно.', 'Проверь время ответа и память на коротком ролике. Ограничь размер входа в инструкции и инфраструктуре. Для больших нагрузок понадобятся очередь и отдельный inference-сервис, но это выходит за учебный MVP.'],
        code: { title: 'README Space — важные поля', language: 'yaml', code: `---
title: Video Action Recognition
sdk: gradio
app_file: app.py
---

Короткие MP4, 32 кадра, R3D-18, Kinetics-400.
Не загружайте приватные видео. Модель может ошибаться.` },
        check: 'Space запускается без локального кэша, эталонный MP4 возвращает ожидаемый top-5, логи без ошибок.',
      },
    ],
    pitfalls: [
      { title: 'Неизвестное действие', text: 'Проверь список Kinetics-400. Для своих действий нужен свой размеченный датасет и fine-tune.' },
      { title: 'Не хватает памяти', text: 'Уменьши число кадров, разрешение и batch; обрабатывай клипы последовательно.' },
      { title: 'Видео не декодируется', text: 'Проверь кодек, установку TorchCodec и shared libraries FFmpeg. Для MVP стандартизируй вход в MP4/H.264.' },
    ],
    docs: [
      { label: 'TorchCodec VideoDecoder', url: 'https://docs.pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoDecoder.html' },
      { label: 'Torchvision video classification', url: 'https://docs.pytorch.org/vision/main/models.html' },
      { label: 'Gradio Video', url: 'https://www.gradio.app/docs/gradio/video' },
      { label: 'Hugging Face Spaces', url: 'https://huggingface.co/docs/hub/spaces-overview' },
    ],
  },
  {
    slug: 'digit-gan',
    mode: 'С нуля',
    title: 'DCGAN рисует новые цифры',
    shortTitle: 'Генерация · DCGAN',
    tagline: 'Два соперника учатся вместе: от случайного шума до собственной галереи MNIST.',
    description: 'Соберём генератор и дискриминатор, разделём шаги обучения, сохраним фиксированные примеры и опубликуем генератор.',
    level: 'Погружение',
    duration: '5–7 часов',
    modality: 'Генерация',
    stack: ['PyTorch', 'DCGAN', 'MNIST', 'Gradio'],
    result: 'Space генерирует сетку новых рукописных цифр из случайного 100-мерного шума.',
    prerequisites: ['Генеративные модели', 'Autograd', 'Dataset и DataLoader', 'Gradio'],
    steps: [
      {
        title: 'Готовим настоящие изображения',
        goal: 'Совместить MNIST с выходом генератора.',
        body: ['MNIST — маленькие чёрно-белые цифры, поэтому первый GAN можно обучить за разумное время. ToTensor даёт [0,1], а Normalize переводит в [-1,1] под Tanh генератора.', 'Сохраняй случайное зерно для воспроизводимости, но помни: разные устройства и библиотеки всё равно могут дать немного разные результаты.'],
        code: { title: 'Данные', language: 'python', code: `import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

torch.manual_seed(42)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
dataset = datasets.MNIST("data", train=True, download=True, transform=transform)
loader = DataLoader(dataset, batch_size=128, shuffle=True)

real, _ = next(iter(loader))
print(real.shape, real.min().item(), real.max().item())` },
        check: 'Батч имеет форму [128, 1, 28, 28], значения примерно в [-1, 1].',
      },
      {
        title: 'Собираем генератор и дискриминатор',
        goal: 'Проверить оба маршрута тензоров.',
        body: ['Генератор поднимает шум 100 → 7×7 → 14×14 → 28×28. Дискриминатор идёт в обратную сторону и выдаёт один логит.', 'BatchNorm и LeakyReLU следуют проверенной идее DCGAN. Мы используем компактный вариант и не обещаем качество больших современных diffusion-моделей.'],
        code: { title: 'src/models.py', language: 'python', code: `from torch import nn

LATENT = 100

generator = nn.Sequential(
    nn.Linear(LATENT, 256 * 7 * 7), nn.ReLU(),
    nn.Unflatten(1, (256, 7, 7)),
    nn.ConvTranspose2d(256, 128, 4, 2, 1),
    nn.BatchNorm2d(128), nn.ReLU(),
    nn.ConvTranspose2d(128, 1, 4, 2, 1), nn.Tanh(),
)

discriminator = nn.Sequential(
    nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2),
    nn.Conv2d(64, 128, 4, 2, 1),
    nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1),
)

z = torch.randn(16, LATENT)
fake = generator(z)
print(fake.shape, discriminator(fake).shape)` },
        check: 'fake имеет форму [16,1,28,28], выход D — [16,1], значения fake находятся в [-1,1].',
      },
      {
        title: 'Обучаем D и G по очереди',
        goal: 'Правильно направить градиенты двум игрокам.',
        body: ['На шаге D fake.detach() отрезает генератор. На шаге G используем исходный fake без detach, чтобы ошибка прошла через D к генератору.', 'Два Adam-оптимизатора с lr=2e-4 и betas=(0.5, 0.999) — стандартная отправная точка DCGAN. Сохраняй loss_D и loss_G, но оценивай ещё и картинки.'],
        code: { title: 'Один батч обучения', language: 'python', code: `loss_fn = nn.BCEWithLogitsLoss()
opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))

real = real.to(device)
generator, discriminator = generator.to(device), discriminator.to(device)
batch_size = len(real)

opt_d.zero_grad()
real_loss = loss_fn(discriminator(real), torch.ones(batch_size, 1, device=device))
fake = generator(torch.randn(batch_size, LATENT, device=device))
fake_loss = loss_fn(discriminator(fake.detach()), torch.zeros(batch_size, 1, device=device))
(real_loss + fake_loss).backward()
opt_d.step()

opt_g.zero_grad()
g_loss = loss_fn(discriminator(fake), torch.ones(batch_size, 1, device=device))
g_loss.backward()
opt_g.step()` },
        check: 'Оба loss конечные, меняются параметры обеих сетей, на шаге D генератор не обновляется.',
      },
      {
        title: 'Следим за развитием и сохраняем G',
        goal: 'Получить визуальную историю и пригодный для inference чекпоинт.',
        body: ['После каждой эпохи генерируем сетку из fixed_noise. Один и тот же шум позволяет увидеть развитие формы цифр.', 'Для публикации нужен только генератор и LATENT. Дискриминатор остаётся частью обучения. Это заметно уменьшает Space.'],
        code: { title: 'Сохранение результата', language: 'python', code: `from torchvision.utils import save_image

fixed_noise = torch.randn(64, LATENT, device=device)
generator.eval()
with torch.inference_mode():
    samples = generator(fixed_noise)
save_image(samples, "artifacts/history.png", nrow=8, normalize=True, value_range=(-1, 1))

torch.save({"generator": generator.state_dict(), "latent": LATENT}, "artifacts/generator.pt")
generator.train()` },
        check: 'Сетка после эпох становится разнообразнее и отчётливее; generator.pt открывается на CPU с weights_only=True.',
      },
      {
        title: 'Создаём генеративное демо',
        goal: 'Пользователь нажимает кнопку и получает новую сетку.',
        body: ['Функция загружает generator.pt, создаёт локальный генератор случайных чисел по seed и возвращает numpy-изображение. make_grid с value_range=(-1, 1) переводит выход Tanh в отображаемый диапазон [0,1].', 'Кнопка «Сгенерировать» вызывает функцию. Seed добавляем опционально: одинаковый seed помогает повторить понравившийся результат, но не гарантирует совпадение на разных устройствах.'],
        code: { title: 'app.py', language: 'python', code: `from pathlib import Path

import gradio as gr
import torch
import torchvision

from src.models import build_generator

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/generator.pt", map_location="cpu", weights_only=True)
LATENT = checkpoint["latent"]
generator = build_generator(LATENT)
generator.load_state_dict(checkpoint["generator"])
generator.eval()


def generate(seed):
    random_source = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(16, LATENT, generator=random_source)
    with torch.inference_mode():
        images = generator(noise).cpu()
    grid = torchvision.utils.make_grid(images, nrow=4, normalize=True, value_range=(-1, 1))
    return grid.permute(1, 2, 0).numpy()


demo = gr.Interface(
    generate,
    gr.Slider(0, 10000, value=42, step=1, label="Seed"),
    gr.Image(label="Сгенерированные цифры"),
    title="Генератор цифр DCGAN",
    description="Учебная модель создаёт MNIST-подобные цифры, а не произвольные изображения.",
)

if __name__ == "__main__":
    demo.launch()` },
        check: 'Разные seed меняют сетку, одинаковый seed на CPU повторяет результат, вывод отображается в оттенках серого.',
      },
      {
        title: 'Публикуем только inference',
        goal: 'Сделать лёгкий и быстрый Space.',
        body: ['Загрузи app.py, определение generator, generator.pt и requirements.txt. Не включай MNIST, историю обучения и дискриминатор.', 'После деплоя проверь два seed и сравни один из них с локальной сеткой. В README укажи, что модель генерирует только MNIST-подобные цифры, а не любые изображения.'],
        code: { title: 'Файлы Space', language: 'text', code: `space/
├── app.py
├── src/models.py
├── artifacts/generator.pt
├── requirements.txt
└── README.md

# requirements: torch, torchvision, gradio, numpy` },
        check: 'Space имеет Running, генерация занимает разумное время на CPU, ограничения и источник MNIST описаны.',
      },
    ],
    pitfalls: [
      { title: 'Все картинки одинаковые', text: 'Похоже на mode collapse. Проверь шаги оптимизаторов, баланс D/G и сохраняй больше промежуточных сеток.' },
      { title: 'D слишком быстро становится идеальным', text: 'Проверь метки и loss; попробуй меньше шагов D или аккуратно настрой скорость, меняя один параметр за раз.' },
      { title: 'В Space белый или чёрный квадрат', text: 'Проверь диапазон [-1,1], normalize=True при make_grid и загрузку именно весов G.' },
    ],
    docs: [
      { label: 'PyTorch DCGAN Tutorial', url: 'https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html' },
      { label: 'Torchvision save_image', url: 'https://docs.pytorch.org/vision/main/generated/torchvision.utils.save_image.html' },
      { label: 'Gradio Image', url: 'https://www.gradio.app/docs/gradio/image' },
    ],
  },
]
