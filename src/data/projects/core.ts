import type { Project } from '@/types/course'

export const coreProjects: Project[] = [
  {
    slug: 'fashion-classifier',
    mode: 'С нуля',
    title: 'Классификатор одежды с нуля',
    shortTitle: 'Одежда · FashionMNIST',
    tagline: 'Первый полный цикл: 60 000 картинок, своя нейросеть и веб-демо.',
    description: 'Обучим компактную сеть различать 10 видов одежды. Без внешних API и готовых весов — только основной цикл PyTorch.',
    level: 'Старт',
    duration: '2–3 часа',
    modality: 'Изображения',
    stack: ['PyTorch', 'Torchvision', 'Matplotlib', 'Gradio'],
    result: 'Страница, где пользователь загружает изображение 28×28 и получает три самых вероятных класса.',
    prerequisites: ['Тензоры', 'Autograd', 'Первая модель', 'Dataset и DataLoader'],
    steps: [
      {
        title: 'Формулируем задачу и метрику',
        goal: 'Понять, что считать успехом до начала обучения.',
        body: ['Вход — чёрно-белое изображение 28×28, выход — один из десяти классов. Основная метрика — accuracy на отложенном тесте. Дополнительно смотрим ошибки по классам: общая цифра может прятать один слабый класс.', 'Создай папки src, data и artifacts. В README сразу запиши вход, выход и метрику.'],
        code: { title: 'Структура', language: 'text', code: `fashion-demo/
├── src/
│   ├── train.py
│   ├── model.py
│   └── predict.py
├── data/          # не коммитим
├── artifacts/     # веса и графики
├── app.py
└── requirements.txt` },
        check: 'Ты можешь одним предложением объяснить вход, выход и метрику проекта.',
      },
      {
        title: 'Загружаем и осматриваем данные',
        goal: 'Проверить форму, диапазон и смысл примеров.',
        body: ['ToTensor преобразует картинки в [1, 28, 28] и значения [0, 1]. Обучающий DataLoader перемешивает примеры, тестовый идёт по порядку.', 'Нарисуй сетку 16 примеров с подписями. Этот шаг ловит неправильные метки и преобразования раньше обучения.'],
        code: { title: 'src/data.py', language: 'python', code: `import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

transform = transforms.ToTensor()
full_train = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST("data", train=False, download=True, transform=transform)
train_set, val_set = random_split(
    full_train, [45_000, 15_000], generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256)
test_loader = DataLoader(test_set, batch_size=256)

classes = full_train.classes
images, labels = next(iter(train_loader))
assert images.shape == (64, 1, 28, 28)` },
        check: 'Первый батч имеет форму [64, 1, 28, 28], а подписи соответствуют картинкам.',
      },
      {
        title: 'Создаём модель и делаем дымовой тест',
        goal: 'Убедиться, что батч проходит через сеть.',
        body: ['Многослойный классификатор вытягивает картинку в 784 числа и постепенно уменьшает представление до десяти логитов. Dropout случайно отключает часть признаков только во время обучения и уменьшает зубрёжку.'],
        code: { title: 'src/model.py', language: 'python', code: `from torch import nn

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
        return self.net(x)` },
        check: 'model(images).shape равно [64, 10]; loss после первого батча — обычное конечное число.',
      },
      {
        title: 'Обучаем, проверяем и сохраняем',
        goal: 'Получить лучшую модель, а не просто последнюю.',
        body: ['Отделим 15 000 примеров от обучающей части FashionMNIST для validation. Официальный test не трогаем до самого конца: иначе выбор лучшей эпохи становится подгонкой под тест.', 'Сохраняем state_dict только когда validation accuracy улучшается. После обучения загружаем лучший чекпоинт и лишь затем один раз оцениваем test.'],
        code: { title: 'Ядро src/train.py', language: 'python', code: `model = FashionModel().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
best_accuracy = float("-inf")

for epoch in range(5):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()

    val_loss, accuracy = evaluate(model, val_loader, loss_fn, device)
    print(epoch + 1, val_loss, accuracy)
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save({"model": model.state_dict(), "classes": classes}, "artifacts/best.pt")

# Только после выбора лучшей модели:
checkpoint = torch.load("artifacts/best.pt", map_location=device, weights_only=True)
model.load_state_dict(checkpoint["model"])
test_loss, test_accuracy = evaluate(model, test_loader, loss_fn, device)
print("Final test:", test_loss, test_accuracy)` },
        check: 'Accuracy растёт, лучший чекпоинт создан, а новая модель после load_state_dict повторяет прогноз.',
      },
      {
        title: 'Делаем интерфейс Gradio',
        goal: 'Превратить чекпоинт в понятное демо.',
        body: ['Пользовательская фотография может быть цветной и любого размера. Поэтому приводим её к grayscale, меняем размер и применяем тот же ToTensor. Это учебный компромисс: FashionMNIST лучше работает с предметом по центру на простом фоне.'],
        code: { title: 'app.py', language: 'python', code: `import torch
import gradio as gr
from torchvision import transforms
from src.model import FashionModel

checkpoint = torch.load("artifacts/best.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
model = FashionModel().eval()
model.load_state_dict(checkpoint["model"])
preprocess = transforms.Compose([
    transforms.Grayscale(), transforms.Resize((28, 28)), transforms.ToTensor()
])

def predict(image):
    if image is None:
        return {}
    with torch.inference_mode():
        probabilities = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
    return {classes[i]: float(probabilities[i]) for i in range(10)}

demo = gr.Interface(predict, gr.Image(type="pil"), gr.Label(num_top_classes=3))
demo.launch()` },
        check: 'Приложение отвечает на изображение и корректно обрабатывает пустой вход.',
      },
      {
        title: 'Публикуем на Hugging Face Spaces',
        goal: 'Получить постоянную публичную ссылку.',
        body: ['Создай Space с SDK Gradio. Добавь app.py, src/model.py, artifacts/best.pt, requirements.txt и README с YAML-метаданными. Для маленькой модели CPU достаточно.', 'После push дождись Running и повтори один локальный тест на опубликованной странице. Если чекпоинт слишком большой для обычного Git, загрузи модель отдельно на Hub и читай её по идентификатору.'],
        code: { title: 'requirements.txt', language: 'text', code: `torch
torchvision
gradio
pillow

# После проверки зафиксируй версии:
# pip show torch torchvision gradio pillow` },
        check: 'Space имеет статус Running, публичный пример совпадает с локальным результатом, README описывает ограничения.',
      },
    ],
    pitfalls: [
      { title: 'Модель уверена, но не права', text: 'Собственные фотографии сильно отличаются от FashionMNIST. Это domain shift, а не обязательно ошибка кода.' },
      { title: 'NaN или рваный loss', text: 'Уменьши learning rate до 1e-4 и проверь диапазон входа [0, 1].' },
      { title: 'Не совпадают классы', text: 'Используй classes из чекпоинта, а не новый руками написанный список.' },
    ],
    docs: [
      { label: 'PyTorch Quickstart', url: 'https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html' },
      { label: 'Gradio Quickstart', url: 'https://www.gradio.app/guides/quickstart' },
    ],
  },
  {
    slug: 'transfer-classifier',
    mode: 'Дообучение',
    title: 'Свой классификатор на ResNet18',
    shortTitle: 'Transfer learning · Фото',
    tagline: 'Мало своих фотографий — используем знания большой предобученной модели.',
    description: 'Соберём датасет из двух папок, заменим голову ResNet18, дообучим и опубликуем распознаватель.',
    level: 'Уверенно',
    duration: '3–4 часа',
    modality: 'Изображения',
    stack: ['PyTorch', 'ResNet18', 'Transfer learning', 'Gradio'],
    result: 'Модель для двух собственных классов и Space с top-3 вероятностями.',
    prerequisites: ['Сверься с проектом FashionMNIST', 'Validation', 'Сохранение модели', 'Предобученные модели'],
    steps: [
      {
        title: 'Собираем честный датасет',
        goal: 'Получить разнообразные примеры без дубликатов между наборами.',
        body: ['Выбери два визуально различимых класса, например кружки и бутылки. Начни со 100–300 изображений на класс. Снимай разный фон, ракурс и освещение.', 'Раздели файлы на train/val/test до аугментаций. Похожие кадры одной серии держи в одном наборе.'],
        code: { title: 'Папки данных', language: 'text', code: `data/
├── train/
│   ├── cup/
│   └── bottle/
├── val/
│   ├── cup/
│   └── bottle/
└── test/
    ├── cup/
    └── bottle/` },
        check: 'В каждом наборе есть оба класса; дубликатов между train, val и test нет.',
      },
      {
        title: 'Готовим изображения',
        goal: 'Совместить свои данные с преобразованиями предобученной модели.',
        body: ['ImageFolder назначает метки по именам папок. Базовую нормализацию берём из ResNet18_Weights.DEFAULT.transforms(). Для train добавляем лёгкие аугментации до финальной нормализации.', 'Для простого старта используем Resize и RandomResizedCrop torchvision; при дообучении не забывай mean/std из weights.transforms.'],
        code: { title: 'Датасеты', language: 'python', code: `from torchvision import datasets
from torchvision.transforms import v2
from torchvision.models import ResNet18_Weights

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
print(train_set.class_to_idx)` },
        check: 'Сохранённый class_to_idx совпадает в train и val; несколько преобразованных картинок осмотрены глазами.',
      },
      {
        title: 'Учим новую голову',
        goal: 'Быстро получить рабочую отправную точку.',
        body: ['Замораживаем основу ResNet18 и заменяем fc на число своих классов. Оптимизатор получает только model.fc.parameters().', 'CrossEntropyLoss и обычный цикл остаются знакомыми. На validation модель переводим в eval и отключаем градиенты. Во время обучения замороженные BatchNorm тоже оставляем в eval, чтобы их running mean/variance не менялись.'],
        code: { title: 'Модель', language: 'python', code: `from torchvision.models import resnet18
from torch import nn

model = resnet18(weights=weights)
for parameter in model.parameters():
    parameter.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, len(train_set.classes))
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

def frozen_batchnorm_eval():
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()

# Вызывай после каждого model.train() на этапе обучения головы.
model.train()
frozen_batchnorm_eval()` },
        check: 'Validation accuracy выше случайного уровня 50% и лучший state_dict сохраняется.',
      },
      {
        title: 'Мягко дообучаем последний блок',
        goal: 'Улучшить признаки под свои фотографии, не стирая готовые знания.',
        body: ['Если голова дала стабильный результат, разморозь layer4. Поставь меньший learning rate 1e-5 и следи за validation. Если качество падает, вернись к лучшему чекпоинту.', 'Сохрани архитектуру, классы, лучшие веса и преобразования. Оцени финальную модель один раз на test.'],
        code: { title: 'Fine-tune', language: 'python', code: `for parameter in model.layer4.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 1e-5},
    {"params": model.fc.parameters(), "lr": 1e-4},
])

checkpoint = {
    "model": model.state_dict(),
    "classes": train_set.classes,
    "architecture": "resnet18",
}
torch.save(checkpoint, "artifacts/resnet.pt")` },
        check: 'Fine-tune сравнивается с замороженной версией по одному и тому же validation; test используется один раз после загрузки лучшего чекпоинта.',
      },
      {
        title: 'Собираем демо',
        goal: 'Скрыть подготовку входа внутри аккуратной функции.',
        body: ['Gradio передаёт PIL-изображение. Мы применяем weights.transforms(), добавляем batch dimension и возвращаем словарь классов и вероятностей.', 'Укажи в описании, на каких данных училась модель. Не выдавай уверенность за гарантию истины.'],
        code: { title: 'app.py — загрузка и прогноз', language: 'python', code: `import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

weights = ResNet18_Weights.DEFAULT
checkpoint = torch.load("artifacts/resnet.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model"])
model.eval()

def predict(image):
    if image is None:
        return {}
    with torch.inference_mode():
        probs = model(weights.transforms()(image).unsqueeze(0)).softmax(1)[0]
    return {classes[i]: float(probs[i]) for i in range(len(classes))}` },
        check: 'Тест нескольких новых фотографий работает локально, пустой вход не вызывает traceback.',
      },
      {
        title: 'Деплой и контроль версии',
        goal: 'Сделать воспроизводимый Space.',
        body: ['Загрузи app.py, модель и requirements.txt. В README перечисли классы, источник изображений, метрику и ограничения.', 'Сначала можно опубликовать приватный Space. После проверки открой доступ. Для обновлений используй осмысленные коммиты и не меняй одновременно данные, код и версии библиотек.'],
        code: { title: 'Проверка перед push', language: 'bash', code: `python -m venv .check
source .check/bin/activate
pip install -r requirements.txt
python app.py

git add app.py requirements.txt README.md artifacts/resnet.pt
git commit -m "Train and deploy custom image classifier"
git push space main` },
        check: 'Чистое окружение запускается, Space повторяет локальный прогноз, модель и классы версионируются вместе.',
      },
    ],
    pitfalls: [
      { title: 'Модель узнаёт фон', text: 'Если кружки сняты на столе, а бутылки на полу, модель выучит фон. Разнообразь условия.' },
      { title: 'Переобучение после разморозки', text: 'Уменьши learning rate и число эпох, вернись к лучшему validation чекпоинту.' },
      { title: 'Классы перепутаны', text: 'ImageFolder сортирует папки. Всегда бери classes из сохранённого чекпоинта.' },
    ],
    docs: [
      { label: 'Transfer Learning Tutorial', url: 'https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html' },
      { label: 'Torchvision models', url: 'https://docs.pytorch.org/vision/main/models.html' },
    ],
  },
  {
    slug: 'text-sentiment',
    mode: 'Дообучение',
    title: 'Анализ тональности русского текста',
    shortTitle: 'Текст · Transformers',
    tagline: 'Дообучаем RuBERT на своих отзывах, публикуем модель и интерфейс.',
    description: 'Пройдём путь от CSV с разметкой до Hugging Face Model Hub и Space. Токенизатор и данные станут частью воспроизводимого эксперимента.',
    level: 'Уверенно',
    duration: '4–5 часов',
    modality: 'Текст',
    stack: ['PyTorch', 'Transformers', 'Datasets', 'Hugging Face', 'Gradio'],
    result: 'Дообученная модель positive/negative, карточка на Hub и публичное текстовое демо.',
    prerequisites: ['Текст и эмбеддинги', 'Hugging Face', 'Gradio', 'Деплой'],
    steps: [
      {
        title: 'Размечаем отзывы',
        goal: 'Сделать однозначные примеры и избежать утечки.',
        body: ['Подготовь train.csv, validation.csv и test.csv с колонками text,label. Метка 0 — негативный отзыв, 1 — позитивный. Для начала достаточно нескольких сотен примеров, но нейтральные и смешанные тексты лучше исключить из бинарной задачи.', 'Не допускай одинаковых шаблонных отзывов в разных наборах. Проверь баланс классов и прочитай случайные примеры.'],
        code: { title: 'Пример CSV', language: 'csv', code: `text,label
"Всё понятно и отлично работает",1
"Не смог запустить пример",0
"Спасибо, очень полезный курс",1
"Слишком запутанное объяснение",0` },
        check: 'CSV читается, тексты не пустые, метки только 0 и 1, наборы не содержат дубликатов.',
      },
      {
        title: 'Токенизируем одним токенизатором',
        goal: 'Превратить тексты в входы выбранной модели.',
        body: ['Используем компактный многоязычный энкодер cointegrated/rubert-tiny2. Его AutoTokenizer знает subword-словарь модели. Другой токенизатор подключать нельзя.', 'Dynamic padding выполнит DataCollatorWithPadding: длинные пустые последовательности не будут создаваться заранее.'],
        code: { title: 'src/data.py', language: 'python', code: `from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

MODEL_ID = "cointegrated/rubert-tiny2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
dataset = load_dataset("csv", data_files={
    "train": "train.csv", "validation": "validation.csv", "test": "test.csv"
})

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

encoded = dataset.map(tokenize, batched=True)
collator = DataCollatorWithPadding(tokenizer=tokenizer)
print(encoded["train"][0].keys())` },
        check: 'В примере есть input_ids, attention_mask и label; число токенов не превышает max_length.',
      },
      {
        title: 'Настраиваем дообучение',
        goal: 'Обучить классификационную голову и подстроить энкодер.',
        body: ['AutoModelForSequenceClassification добавляет два выхода. id2label и label2id делают карточку и прогнозы понятными.', 'Trainer управляет циклом, но мы всё равно выбираем validation и сохраняем лучшую модель по accuracy. Точные аргументы могут отличаться в старых версиях Transformers — зафиксируй проверенную версию.'],
        code: { title: 'src/train.py', language: 'python', code: `import numpy as np
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, num_labels=2,
    id2label={0: "negative", 1: "positive"},
    label2id={"negative": 0, "positive": 1},
)

def metrics(output):
    predictions, labels = output
    return {"accuracy": float((predictions.argmax(axis=1) == labels).mean())}

args = TrainingArguments(
    output_dir="artifacts/text-model",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=2,
    report_to="none",
)

trainer = Trainer(
    model=model, args=args,
    train_dataset=encoded["train"], eval_dataset=encoded["validation"],
    data_collator=collator, processing_class=tokenizer,
    compute_metrics=metrics,
)
trainer.train()` },
        check: 'Validation метрика сохраняется каждую эпоху, а лучший чекпоинт загружается после обучения.',
      },
      {
        title: 'Оцениваем ошибки и публикуем модель',
        goal: 'Проверить не только accuracy, но и реальные промахи.',
        body: ['Прогони test один раз. Выведи 20 примеров, где модель ошиблась, вместе с уверенностью. Часто там видны двусмысленная разметка, сарказм или смешанная тональность.', 'После проверки сохрани модель и токенизатор. Для push_to_hub нужна авторизация hf auth login и токен с write. Начни с приватного репозитория.'],
        code: { title: 'Сохранение и Hub', language: 'python', code: `test_metrics = trainer.evaluate(encoded["test"])
print(test_metrics)

trainer.save_model("artifacts/text-model/best")
tokenizer.save_pretrained("artifacts/text-model/best")

# Замени логин и сначала проверь файлы:
# model.push_to_hub("ВАШ-ЛОГИН/rubert-review-classifier", private=True)
# tokenizer.push_to_hub("ВАШ-ЛОГИН/rubert-review-classifier")` },
        check: 'Test accuracy записана, ошибки разобраны, Hub содержит config, веса, токенизатор и карточку модели.',
      },
      {
        title: 'Делаем Gradio Space',
        goal: 'Дать пользователю ясный прогноз и ограничения.',
        body: ['Pipeline читает опубликованную модель. Модель загружается один раз при старте приложения. Возвращаем обе метки в виде словаря, чтобы человек видел не только ответ, но и альтернативу.', 'Не обещай анализ эмоций человека: модель классифицирует тональность текста по обучающим примерам и может не понимать сарказм.'],
        code: { title: 'app.py', language: 'python', code: `import gradio as gr
from transformers import pipeline

MODEL_ID = "ВАШ-ЛОГИН/rubert-review-classifier"
classifier = pipeline("text-classification", model=MODEL_ID)

def predict(text):
    if not text or not text.strip():
        return {}
    results = classifier(text, truncation=True, max_length=256, top_k=None)[0]
    return {item["label"]: float(item["score"]) for item in results}

demo = gr.Interface(
    predict, gr.Textbox(lines=4, label="Отзыв"), gr.Label(label="Тональность"),
    examples=[["Всё получилось, спасибо!"], ["Пример совсем не запускается"]],
    title="Тональность отзыва",
    description="Учебная модель: возможны ошибки на сарказме и неоднозначных текстах.",
)
demo.launch()` },
        check: 'Оба примера и пустой текст работают локально; ответ модели из Hub совпадает с локальным best.',
      },
      {
        title: 'Публикуем и проверяем из чистого профиля',
        goal: 'Убедиться, что Space самостоятельно скачивает всё нужное.',
        body: ['В requirements.txt добавь torch, transformers, gradio и huggingface_hub с проверенными версиями. В README Space укажи sdk: gradio и app_file: app.py.', 'После Running открой публичную ссылку в приватном окне браузера. Так ты проверишь, что приложение не зависит от твоей локальной авторизации. Для приватной модели Space потребуется отдельный read token в Secrets; публичную модель можно читать без него.'],
        code: { title: 'Публикация', language: 'bash', code: `git init -b main
git add app.py requirements.txt README.md
git commit -m "Deploy Russian sentiment classifier"
git remote add space https://huggingface.co/spaces/ВАШ-ЛОГИН/text-sentiment
git push space main` },
        check: 'Space работает без локальных файлов и секретов в коде, приватное окно получает прогноз, логи чистые.',
      },
    ],
    pitfalls: [
      { title: 'Модель отвечает LABEL_0', text: 'Проверь id2label в config и загрузку именно дообученной модели.' },
      { title: 'Все ответы одного класса', text: 'Проверь баланс, разметку, learning rate и что тексты действительно различаются.' },
      { title: 'Не хватает памяти', text: 'Уменьши batch_size и max_length, используй более компактную модель.' },
    ],
    docs: [
      { label: 'Transformers: Text classification', url: 'https://huggingface.co/docs/transformers/tasks/sequence_classification' },
      { label: 'Datasets: CSV', url: 'https://huggingface.co/docs/datasets/loading' },
      { label: 'Hugging Face Spaces', url: 'https://huggingface.co/docs/hub/spaces-overview' },
    ],
  },
]
