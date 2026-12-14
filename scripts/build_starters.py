from __future__ import annotations

import ast
import shutil
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
STARTERS = ROOT / "public" / "starters"

PROJECTS: dict[str, dict] = {}


def project(slug: str, title: str, mode: str, requirements: str, commands: list[str], files: dict[str, str], notes: list[str]) -> None:
    PROJECTS[slug] = {
        "title": title,
        "mode": mode,
        "requirements": requirements,
        "commands": commands,
        "files": files,
        "notes": notes,
    }


project(
    "fashion-classifier",
    "Классификатор одежды FashionMNIST",
    "Обучение с нуля",
    """torch==2.11.*
torchvision==0.26.*
gradio>=6,<7
pillow>=11,<13
""",
    ["python -m src.train", "python app.py"],
    {
        "src/__init__.py": "",
        "src/model.py": """from torch import nn


class FashionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)
""",
        "src/data.py": """import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_loaders(batch_size=64):
    transform = transforms.ToTensor()
    full_train = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST("data", train=False, download=True, transform=transform)
    train_set, val_set = random_split(
        full_train, [45_000, 15_000], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)
    test_loader = DataLoader(test_set, batch_size=256)
    return train_loader, val_loader, test_loader, full_train.classes
""",
        "src/train.py": """from pathlib import Path

import torch
from torch import nn

from src.data import get_loaders
from src.model import FashionModel


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader, classes = get_loaders()
    model = FashionModel().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_accuracy = float("-inf")
    Path("artifacts").mkdir(exist_ok=True)

    images, labels = next(iter(train_loader))
    assert model(images.to(device)).shape == (images.size(0), 10)

    # Test не участвует в выборе эпохи или весов.
    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

        val_loss, accuracy = evaluate(model, val_loader, loss_fn, device)
        print(f"epoch={epoch + 1}: loss={val_loss:.4f}, accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {"model": model.state_dict(), "classes": classes},
                "artifacts/best.pt",
            )

    checkpoint = torch.load("artifacts/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_accuracy = evaluate(model, test_loader, loss_fn, device)
    print(f"Final test: loss={test_loss:.4f}, accuracy={test_accuracy:.4f}")


if __name__ == "__main__":
    main()
""",
        "app.py": """from pathlib import Path

import gradio as gr
import torch
from torchvision import transforms

from src.model import FashionModel

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/best.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
model = FashionModel()
model.load_state_dict(checkpoint["model"])
model.eval()
preprocess = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


def predict(image):
    if image is None:
        return {}
    with torch.inference_mode():
        probabilities = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
    return {classes[i]: float(probabilities[i]) for i in range(len(classes))}


demo = gr.Interface(
    predict,
    gr.Image(type="pil", label="Одежда на простом фоне"),
    gr.Label(num_top_classes=3),
    title="Классификатор FashionMNIST",
    description="Учебная модель знает 10 классов и лучше работает с предметом по центру.",
)

if __name__ == "__main__":
    demo.launch()
""",
    },
    ["Для Space скопируй app.py, src/, artifacts/best.pt, requirements.txt и README Space с YAML-метаданными."],
)

project(
    "transfer-classifier",
    "Свой классификатор на ResNet18",
    "Дообучение предобученной модели",
    """torch==2.11.*
torchvision==0.26.*
gradio>=6,<7
pillow>=11,<13
""",
    ["python -m src.train", "python app.py"],
    {
        "src/__init__.py": "",
        "src/data.py": """from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.models import ResNet18_Weights
from torchvision.transforms import v2


def get_loaders(batch_size=32):
    weights = ResNet18_Weights.DEFAULT
    base = weights.transforms()
    train_transform = v2.Compose([
        v2.RandomResizedCrop(224),
        v2.RandomHorizontalFlip(),
        v2.ToImage(),
        v2.ToDtype(v2.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_set = datasets.ImageFolder("data/train", transform=train_transform)
    val_set = datasets.ImageFolder("data/val", transform=base)
    test_set = datasets.ImageFolder("data/test", transform=base)
    assert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx
    loaders = (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size),
        DataLoader(test_set, batch_size=batch_size),
    )
    return loaders, train_set.classes
""",
        "src/train.py": """from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.data import get_loaders


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Замороженные BatchNorm не должны обновлять running mean/variance.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (train_loader, val_loader, test_loader), classes = get_loaders()
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    Path("artifacts").mkdir(exist_ok=True)
    best_val_accuracy = float("-inf")

    stages = [
        (torch.optim.Adam(model.fc.parameters(), lr=1e-3), 2, "head"),
        (None, 2, "layer4"),
    ]
    for optimizer, epochs, name in stages:
        if name == "layer4":
            for parameter in model.layer4.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.Adam([
                {"params": model.layer4.parameters(), "lr": 1e-5},
                {"params": model.fc.parameters(), "lr": 1e-4},
            ])
        for epoch in range(epochs):
            train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
            print(f"{name} {epoch + 1}: train={train_accuracy:.3f}, val={val_accuracy:.3f}")
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save({
                    "model": model.state_dict(),
                    "classes": classes,
                    "architecture": "resnet18",
                }, "artifacts/resnet.pt")

    checkpoint = torch.load("artifacts/resnet.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
    print(f"Final test: loss={test_loss:.4f}, accuracy={test_accuracy:.4f}")


if __name__ == "__main__":
    main()
""",
        "app.py": """from pathlib import Path

import gradio as gr
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
checkpoint = torch.load(ROOT / "artifacts/resnet.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model"])
model.eval()
preprocess = weights.transforms()


def predict(image):
    if image is None:
        return {}
    with torch.inference_mode():
        probabilities = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
    return {classes[i]: float(probabilities[i]) for i in range(len(classes))}


demo = gr.Interface(
    predict,
    gr.Image(type="pil", label="Фотография"),
    gr.Label(num_top_classes=min(3, len(classes))),
    title="Свой классификатор ResNet18",
    description="Модель знает только классы из учебного датасета и может ошибаться.",
)

if __name__ == "__main__":
    demo.launch()
""",
    },
    ["Перед обучением создай data/train, data/val и data/test с одинаковыми подпапками классов.", "Test используется один раз после выбора лучшего чекпоинта по validation."],
)

project(
    "text-sentiment",
    "Анализ тональности русского текста",
    "Дообучение предобученной модели",
    """torch==2.11.*
transformers>=4.46,<6
datasets>=3,<6
accelerate>=1,<3
numpy>=2,<3
gradio>=6,<7
""",
    ["python -m src.train", "python app.py"],
    {
        "src/__init__.py": "",
        "src/data.py": """from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

MODEL_ID = "cointegrated/rubert-tiny2"


def get_data():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dataset = load_dataset("csv", data_files={
        "train": "train.csv",
        "validation": "validation.csv",
        "test": "test.csv",
    })

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    encoded = dataset.map(tokenize, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return tokenizer, encoded, collator
""",
        "src/train.py": """import numpy as np
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

from src.data import MODEL_ID, get_data


def metrics(output):
    predictions, labels = output
    return {"accuracy": float((predictions.argmax(axis=1) == labels).mean())}


def main():
    tokenizer, encoded, collator = get_data()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )
    args = TrainingArguments(
        output_dir="artifacts/text-model",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=2,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=metrics,
    )
    trainer.train()
    test_metrics = trainer.evaluate(encoded["test"])
    print("Test:", test_metrics)

    prediction = trainer.predict(encoded["test"])
    predicted_labels = prediction.predictions.argmax(axis=1)
    errors = 0
    for index, (predicted, expected) in enumerate(zip(predicted_labels, prediction.label_ids)):
        if predicted == expected:
            continue
        logits = prediction.predictions[index]
        probabilities = np.exp(logits - logits.max())
        probabilities = probabilities / probabilities.sum()
        print({
            "text": encoded["test"][index]["text"],
            "expected": int(expected),
            "predicted": int(predicted),
            "confidence": float(probabilities[predicted]),
        })
        errors += 1
        if errors == 20:
            break

    trainer.save_model("artifacts/text-model/best")
    tokenizer.save_pretrained("artifacts/text-model/best")
    # После hf auth login и проверки файлов:
    # model.push_to_hub("ВАШ-ЛОГИН/rubert-review-classifier", private=True)
    # tokenizer.push_to_hub("ВАШ-ЛОГИН/rubert-review-classifier")


if __name__ == "__main__":
    main()
""",
        "app.py": """import gradio as gr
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
""",
        "train.csv": """text,label
"Всё понятно и отлично работает",1
"Не смог запустить пример",0
"Спасибо, очень полезный курс",1
"Слишком запутанное объяснение",0
""",
    },
    ["Замени пример train.csv настоящими train.csv, validation.csv и test.csv; двух строк на класс недостаточно для обучения.", "Перед app.py замени MODEL_ID на опубликованную модель или укажи локальный artifacts/text-model/best."],
)


project(
    "audio-commands",
    "Распознаватель голосовых команд",
    "Обучение с нуля",
    """torch==2.11.*
torchaudio==2.11.*
gradio>=6,<7
""",
    ["python -m src.train", "python app.py"],
    {
        "src/__init__.py": "",
        "src/features.py": """import torch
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
""",
        "src/data.py": """import torch
from torch.utils.data import DataLoader, Dataset
from torchaudio.datasets import SPEECHCOMMANDS

from src.features import extract_features

COMMANDS = ["yes", "no", "up", "down"]


class CommandDataset(Dataset):
    def __init__(self, subset, mel, config):
        self.base = SPEECHCOMMANDS("data", download=True, subset=subset)
        # get_metadata читает метку без декодирования всей волны.
        self.indices = [
            index for index in range(len(self.base))
            if self.base.get_metadata(index)[2] in COMMANDS
        ]
        if not self.indices:
            raise ValueError(f"В {subset} не найдено выбранных команд")
        self.mel = mel
        self.config = config

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        waveform, sample_rate, label, *_ = self.base[self.indices[index]]
        features = extract_features(waveform, sample_rate, self.mel, self.config)
        return features, COMMANDS.index(label)


def get_loaders(mel, config, batch_size=64):
    loaders = []
    for subset, shuffle in [("training", True), ("validation", False), ("testing", False)]:
        dataset = CommandDataset(subset, mel, config)
        print(subset, len(dataset))
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=shuffle))
    return loaders
""",
        "src/model.py": """from torch import nn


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
""",
        "src/train.py": """from pathlib import Path

import torch
from torch import nn

from src.data import COMMANDS, get_loaders
from src.features import FEATURE_CONFIG, make_mel
from src.model import AudioCNN


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(features)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mel = make_mel(FEATURE_CONFIG)
    train_loader, val_loader, test_loader = get_loaders(mel, FEATURE_CONFIG)
    model = AudioCNN(len(COMMANDS)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_accuracy = float("-inf")
    Path("artifacts").mkdir(exist_ok=True)

    features, labels = next(iter(train_loader))
    assert model(features.to(device)).shape == (features.size(0), len(COMMANDS))

    for epoch in range(3):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
        print(f"epoch={epoch + 1}: train={train_accuracy:.3f}, val={val_accuracy:.3f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({"model": model.state_dict(), "classes": COMMANDS, **FEATURE_CONFIG}, "artifacts/audio.pt")

    checkpoint = torch.load("artifacts/audio.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
    print(f"Final test: loss={test_loss:.4f}, accuracy={test_accuracy:.4f}")


if __name__ == "__main__":
    main()
""",
        "app.py": """from pathlib import Path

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
""",
    },
    ["Torchaudio 2.11 совместим с torch 2.11 и новее; здесь версии зафиксированы вместе для ясной отправной точки.", "В проекте нет классов unknown и silence: не используй его как настоящий голосовой помощник."],
)

project(
    "video-actions",
    "Распознаватель действий в видео",
    "Готовая предобученная модель, без обучения",
    """torch==2.11.*
torchvision==0.26.*
torchcodec==1.0.*
gradio>=6,<7
""",
    ["python app.py"],
    {
        "src/__init__.py": "",
        "src/video.py": """import torch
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
""",
        "src/predict.py": """import torch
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
    ]
""",
        "app.py": """import gradio as gr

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
""",
    },
    ["Для TorchCodec нужен FFmpeg с shared libraries; проверь официальную инструкцию установки для своей ОС.", "Модель и вход работают на CPU, поэтому перенос на GPU не требуется. Для CUDA перенеси и model, и batch на одно устройство."],
)

project(
    "digit-gan",
    "DCGAN рисует новые цифры",
    "Обучение с нуля",
    """torch==2.11.*
torchvision==0.26.*
gradio>=6,<7
numpy>=2,<3
""",
    ["python -m src.train", "python app.py"],
    {
        "src/__init__.py": "",
        "src/models.py": """from torch import nn


def build_generator(latent=100):
    return nn.Sequential(
        nn.Linear(latent, 256 * 7 * 7),
        nn.ReLU(),
        nn.Unflatten(1, (256, 7, 7)),
        nn.ConvTranspose2d(256, 128, 4, 2, 1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.ConvTranspose2d(128, 1, 4, 2, 1),
        nn.Tanh(),
    )


def build_discriminator():
    return nn.Sequential(
        nn.Conv2d(1, 64, 4, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(64, 128, 4, 2, 1),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 1),
    )
""",
        "src/train.py": """from pathlib import Path

import torch
from torch import nn
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

from src.models import build_discriminator, build_generator

LATENT = 100


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST("data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    generator = build_generator(LATENT).to(device)
    discriminator = build_discriminator().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    fixed_noise = torch.randn(64, LATENT, device=device)
    Path("artifacts").mkdir(exist_ok=True)

    for epoch in range(3):
        for real, _ in loader:
            real = real.to(device)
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
            opt_g.step()

        generator.eval()
        with torch.inference_mode():
            samples = generator(fixed_noise).cpu()
        save_image(samples, f"artifacts/epoch-{epoch + 1}.png", nrow=8, normalize=True, value_range=(-1, 1))
        torch.save({"generator": generator.state_dict(), "latent": LATENT}, "artifacts/generator.pt")
        generator.train()
        print(f"epoch={epoch + 1}: D={real_loss.item() + fake_loss.item():.4f}, G={g_loss.item():.4f}")


if __name__ == "__main__":
    main()
""",
        "app.py": """from pathlib import Path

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
    demo.launch()
""",
    },
    ["Для inference нужен только generator.pt; MNIST и дискриминатор в Space не загружай.", "model.eval() обязателен: BatchNorm в генераторе иначе будет обновлять статистики и нарушит повторяемость seed."],
)

project(
    "fastai-pets",
    "Классификатор питомцев на fastai",
    "Дообучение предобученной модели",
    """fastai>=2.7,<3
torch==2.11.*
gradio>=6,<7
pillow>=11,<13
""",
    ["python -m src.train", "python check_inference.py", "python app.py"],
    {
        "src/__init__.py": "",
        "pet_labels.py": """def pet_label(path):
    return "cat" if path.name[0].isupper() else "dog"
""",
        "src/train.py": """from pathlib import Path

from fastai.vision.all import (
    URLs, DataBlock, ImageBlock, CategoryBlock, RandomSplitter, Resize,
    aug_transforms, get_image_files, untar_data, vision_learner, resnet18,
    accuracy, error_rate, ClassificationInterpretation,
)

from pet_labels import pet_label


def main():
    path = untar_data(URLs.PETS) / "images"
    pets = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_items=get_image_files,
        get_y=pet_label,
        splitter=RandomSplitter(valid_pct=0.2, seed=42),
        item_tfms=Resize(224),
        batch_tfms=aug_transforms(),
    )
    dls = pets.dataloaders(path, bs=32)
    dls.show_batch(max_n=9, nrows=3)
    learn = vision_learner(dls, resnet18, metrics=[accuracy, error_rate])
    learn.fine_tune(1, base_lr=1e-3)
    print("Validation:", learn.validate())
    learn.save("pets-resnet18")

    interpretation = ClassificationInterpretation.from_learner(learn)
    interpretation.plot_confusion_matrix()
    interpretation.plot_top_losses(9, nrows=3)

    Path("artifacts").mkdir(exist_ok=True)
    learn.export("artifacts/pets.pkl")


if __name__ == "__main__":
    main()
""",
        "check_inference.py": """from fastai.vision.all import load_learner

from pet_labels import pet_label  # noqa: F401 — нужен для восстановления Learner

learn = load_learner("artifacts/pets.pkl", cpu=True)
print(learn.dls.vocab)
print(learn.predict("test.jpg"))
""",
        "app.py": """from pathlib import Path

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
""",
    },
    ["Для check_inference.py положи собственное test.jpg в корень проекта.", "seed=42 фиксирует split, но не гарантирует побитового повторения всех эпох на разных устройствах.", "Загружай только собственный доверенный pets.pkl: load_learner использует pickle."],
)


project(
    "text-char-generator",
    "Посимвольный генератор текста CharGRU",
    "Обучение с нуля",
    """torch==2.11.*
gradio>=6,<7
""",
    ["python -m src.train", "python app.py"],
    {
        "src/__init__.py": "",
        "src/corpus.py": """from pathlib import Path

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
""",
        "src/model.py": """from torch import nn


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
""",
        "src/train.py": """from pathlib import Path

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
    main()
""",
        "src/generate.py": """import torch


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

    return "".join(result)
""",
        "app.py": """from pathlib import Path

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
    demo.launch()
""",
    },
    ["Перед обучением положи разрешённый к публикации UTF-8 текст в data/corpus.txt. Обе части после разделения 90/10 должны быть длиннее 64 символов.", "Для Space нужны app.py, src/model.py, src/generate.py, artifacts/char_gru.pt и requirements.txt; обучающий корпус для inference не нужен."],
)

project(
    "musicgen-audio",
    "Генератор музыки MusicGen",
    "Готовая предобученная модель, без обучения",
    """torch==2.11.*
transformers>=4.46,<6
scipy>=1.14,<2
gradio>=6,<7
""",
    ["python app.py", "python benchmark.py"],
    {
        "src/__init__.py": "",
        "src/audio_model.py": """import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

MODEL_ID = "facebook/musicgen-small"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = MusicgenForConditionalGeneration.from_pretrained(MODEL_ID, dtype=dtype).to(device)
model.eval()

print("Device:", device)
print("Audio sample rate:", model.config.audio_encoder.sampling_rate)
""",
        "src/render.py": """import tempfile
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
""",
        "app.py": """import tempfile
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
    demo.queue(default_concurrency_limit=1).launch()
""",
        "benchmark.py": """import json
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
print("Записано измерений:", len(records))
""",
    },
    ["Первый запуск скачивает веса. На CPU генерация может занимать заметное время; измеряй её на целевом оборудовании.", "Веса MusicGen Small распространяются по CC-BY-NC 4.0. Проект предназначен для некоммерческого учебного демо; проверь актуальную карточку модели перед публикацией.", "Временные WAV старше часа удаляются при следующем запросе. Не используй приложение для долговременного хранения пользовательских данных."],
)

project(
    "wan-text-video",
    "Генератор видео Wan2.1",
    "Готовая предобученная модель, без обучения",
    """torch==2.11.*
diffusers>=0.36,<1
transformers>=4.49,<6
accelerate>=1.1,<2
sentencepiece>=0.2,<1
ftfy>=6,<7
imageio>=2.37,<3
imageio-ffmpeg>=0.6,<1
gradio>=6,<7
""",
    ["python app.py", "python benchmark.py"],
    {
        "src/__init__.py": "",
        "src/video_model.py": """import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

if not torch.cuda.is_available():
    raise RuntimeError("Для этого проекта нужна NVIDIA CUDA GPU")

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.float32)
pipe = WanPipeline.from_pretrained(MODEL_ID, vae=vae, dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
# По очереди переносит активные компоненты на GPU, снижая постоянный расход VRAM.
pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=False)
""",
        "src/render_video.py": """import tempfile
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
""",
        "app.py": """import tempfile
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
    demo.queue(max_size=4, default_concurrency_limit=1).launch()
""",
        "benchmark.py": """import json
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
print("Записано измерений:", len(records))
""",
    },
    ["Нужна NVIDIA GPU с поддержкой bfloat16. Не обещай бесплатный или практичный запуск на CPU; постоянный GPU Space может быть платным.", "13 ГБ VRAM из другого оптимизированного примера Diffusers нельзя автоматически считать требованием этой конфигурации 1.3B. Запусти benchmark.py и измерь allocated/reserved память на своей GPU.", "CPU offload снижает постоянное удержание компонентов в VRAM, но не гарантирует отсутствие OOM. Меньше diffusion-шагов означает меньше времени, а не надёжное снижение пиковой памяти.", "Проверь лицензию Apache 2.0 и правила использования в актуальной карточке модели. Временные MP4 старше часа удаляются при следующем запросе."],
)


from book_starters import register_book_projects


def build() -> None:
    register_book_projects(project)
    if len(PROJECTS) != 15:
        raise RuntimeError(f"Ожидалось 15 проектов, получено {len(PROJECTS)}")

    for directory in [EXAMPLES, STARTERS]:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    for slug, config in PROJECTS.items():
        destination = EXAMPLES / slug
        destination.mkdir()
        for relative_path, content in config["files"].items():
            target = destination / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            normalized = textwrap.dedent(content).lstrip("\n")
            if normalized and not normalized.endswith("\n"):
                normalized += "\n"
            target.write_text(normalized, encoding="utf-8")
            if target.suffix == ".py":
                ast.parse(normalized, filename=str(target))

        requirements = textwrap.dedent(config["requirements"]).strip() + "\n"
        (destination / "requirements.txt").write_text(requirements, encoding="utf-8")

        commands = "\n".join(f"{index}. `{command}`" for index, command in enumerate(config["commands"], 1))
        notes = "\n".join(f"- {note}" for note in config["notes"])
        readme = f"""# {config['title']}

Режим: **{config['mode']}**.

Это полный учебный исходный код проекта курса «Тензор». Датасеты, скачанные веса и обученные чекпоинты в архив не включены. Код проверен синтаксически, но обучение и генерация на этом компьютере не запускались.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Версии — отправная точка для совместимого окружения, а не универсальный lock-файл. После успешного запуска в своей ОС сохрани фактическое окружение: `pip freeze > requirements.lock`.

## Запуск

Выполняй команды из корня распакованного проекта:

{commands}

Смотри сообщения в терминале и требования к входным данным в коде. Для `app.py` сначала получи необходимый чекпоинт обучением или дождись загрузки предобученной модели.

## Важные ограничения

{notes}
"""
        (destination / "README.md").write_text(readme, encoding="utf-8")

        archive = STARTERS / f"{slug}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(destination.rglob("*")):
                if path.is_file():
                    bundle.write(path, arcname=str(Path(slug) / path.relative_to(destination)))

    print(f"Создано проектов: {len(PROJECTS)}")
    print(f"Исходники: {EXAMPLES}")
    print(f"Архивы: {STARTERS}")


if __name__ == "__main__":
    build()
