import type { Lesson } from '@/types/course'

export const module4Lessons: Lesson[] = [
  {
    slug: 'pretrained',
    title: 'Предобученные модели: не начинаем с нуля',
    eyebrow: 'Transfer learning без лишней работы',
    description: 'Возьмём знания ResNet18, заменим последний слой и правильно применим его преобразования.',
    duration: 35,
    module: 4,
    outcomes: ['Загружать современные weights', 'Заменять классификационную голову', 'Выбирать freeze и fine-tune'],
    sections: [
      {
        heading: 'Готовая модель уже умеет видеть признаки',
        body: [
          'ResNet18 обучена на ImageNet и умеет выделять края, текстуры и части объектов. Для своих классов не нужно заново учить всё: заменим последний слой и дообучим модель на своих примерах.',
          'Объект weights хранит не только ссылку на веса, но и transforms() с правильной подготовкой входа и список исходных категорий.',
          'В книгах также встречаются AlexNet, GAN/CycleGAN и image captioning. Это разные задачи: классификация отвечает «что», CycleGAN преобразует изображение, captioning соединяет зрение с генерацией текста. Torch Hub и Hugging Face Hub — способы загрузки, а не гарантии качества: перед использованием читаем источник, лицензию и входной контракт.',
        ],
        bullets: ['AlexNet — исторически важная CNN; ResNet добавляет residual-связи и обычно является более практичной отправной точкой.', 'Для CycleGAN и captioning выбирай конкретный поддерживаемый репозиторий и проверяй его preprocessing; интерфейс resnet18 к ним не подходит.', 'torch.hub.load выполняет код выбранного репозитория: фиксируй источник и ревизию, доверяй только проверенному коду.'],
        code: {
          title: 'Быстрый прогноз изображения',
          language: 'python',
          code: `from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).eval()
preprocess = weights.transforms()

image = Image.open("cat.jpg").convert("RGB")
batch = preprocess(image).unsqueeze(0)

with torch.inference_mode():
    probabilities = model(batch).softmax(1)[0]
    index = probabilities.argmax().item()

print(weights.meta["categories"][index], probabilities[index].item())`,
        },
      },
      {
        heading: 'Заменяем голову под свою задачу',
        body: [
          'У исходной ResNet18 последний слой выдаёт 1000 логитов. Нам, например, нужны два: кошка или собака. Число входных признаков берём из model.fc.in_features, не угадываем.',
          'Сначала замораживаем всю основу и учим только новый слой. Это быстрый и устойчивый старт на небольшом наборе данных.',
        ],
        code: {
          title: 'Новый классификатор',
          language: 'python',
          code: `from torch import nn

model = resnet18(weights=weights)
for parameter in model.parameters():
    parameter.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 2)
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Обучаемых параметров:", trainable)`,
        },
      },
      {
        heading: 'Когда размораживать всю сеть',
        body: ['Если новая голова обучилась, а качеству не хватает точности, можно разморозить несколько последних блоков или всю сеть. Тогда learning rate делают меньше, чтобы не стереть полезные знания одним большим шагом.'],
        bullets: ['Мало данных и похожая задача — учи только голову.', 'Много данных или другой тип изображений — попробуй fine-tune последних блоков.', 'Всегда используй transforms из тех же weights.', 'Названия своих классов сохрани в отдельном classes.json.'],
        code: {
          title: 'Мягкое дообучение',
          language: 'python',
          code: `for parameter in model.layer4.parameters():
    parameter.requires_grad = True
for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.Adam(
    (p for p in model.parameters() if p.requires_grad),
    lr=1e-5,
)`,
        },
      },
    ],
    task: {
      title: 'Пять классов вместо двух',
      instructions: 'Создай ResNet18 с пятью выходами, заморозь основу и проверь, какие параметры попадут в оптимизатор.',
      hint: 'Новый fc создаётся уже с requires_grad=True.',
      solution: `model.fc = nn.Linear(model.fc.in_features, 5)
print(model.fc.out_features)  # 5
print(sum(p.requires_grad for p in model.parameters()))`,
    },
    docs: [
      { label: 'Transfer Learning for Computer Vision', url: 'https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html' },
      { label: 'Torchvision models and weights', url: 'https://docs.pytorch.org/vision/main/models.html' },
    ],
  },
  {
    slug: 'huggingface',
    title: 'Hugging Face: библиотека готовых знаний',
    eyebrow: 'Hub, Transformers, Datasets и токены',
    description: 'Найдём модель, проверим её задачу и лицензию, сделаем pipeline и научимся публиковать своё.',
    duration: 45,
    module: 4,
    outcomes: ['Запускать pipeline', 'Читать карточку модели', 'Сохранять и отправлять модель на Hub'],
    sections: [
      {
        heading: 'Pipeline — короткий путь к первому результату',
        body: [
          'Hugging Face Hub хранит модели, датасеты и демо. Transformers умеет загружать архитектуру, веса и токенизатор одним идентификатором.',
          'Pipeline скрывает подготовку входа и разбор выхода. Для первого эксперимента это идеально, а для дообучения мы откроем внутренние компоненты.',
        ],
        code: {
          title: 'Классификация текста',
          language: 'python',
          code: `# pip install transformers torch
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)
result = classifier("This course is clear and useful!")[0]
print(result)  # {'label': 'POSITIVE', 'score': ...}`,
        },
        note: {
          tone: 'warning',
          title: 'Модель должна знать язык',
          text: 'Пример выше обучен английским отзывам. Для русского выбирай многоязычную или русскоязычную модель и проверяй описание задачи в её карточке.',
        },
      },
      {
        heading: 'Перед скачиванием читаем карточку',
        body: ['Hub — не волшебный ящик одинаково надёжных моделей. Карточка помогает понять, что именно ты запускаешь. Доверие к автору и безопасность файлов важны так же, как accuracy.'],
        bullets: ['Задача и язык — совпадают с твоими?', 'Лицензия — разрешает учебное или коммерческое использование?', 'Данные и ограничения — нет ли опасных смещений?', 'Размер и устройство — поместится ли модель в память?', 'Идентификатор и ревизия — можешь ли повторить загрузку?'],
        code: {
          title: 'Датасет с явной конфигурацией',
          language: 'python',
          code: `# pip install datasets
from datasets import load_dataset

dataset = load_dataset("stanfordnlp/imdb")
print(dataset)
print(dataset["train"][0])`,
        },
      },
      {
        heading: 'Публикуем модель без секретов',
        body: [
          'Для записи на Hub нужен access token с правом write. Храни его в менеджере авторизации или переменной окружения, но не в коде и не в Git.',
          'save_pretrained сохраняет модель и токенизатор локально. push_to_hub отправляет их в репозиторий модели. Добавь README с примером, метриками, лицензией и ограничениями.',
        ],
        code: {
          title: 'Авторизация и публикация',
          language: 'bash',
          code: `pip install -U huggingface_hub
hf auth login

# После save_pretrained(model_dir):
hf upload ваш-логин/my-text-model ./model_dir`,
        },
        note: {
          tone: 'tip',
          title: 'Сначала приватно',
          text: 'Если Hub предлагает выбор видимости, начни с private. Проверь файлы, лицензию и отсутствие приватных данных, затем открой публичный доступ.',
        },
      },
    ],
    task: {
      title: 'Сравни два pipeline',
      instructions: 'Найди на Hub две модели анализа тональности, прогони три одинаковых английских предложения и сравни не только метки, но и уверенность.',
      hint: 'Не используй trust_remote_code=True без чтения и доверия к исходному коду модели.',
      solution: `for text in ["I love it", "It was okay", "Never again"]:
    print(text, classifier(text)[0])`,
    },
    docs: [
      { label: 'Transformers: Pipelines', url: 'https://huggingface.co/docs/transformers/main_classes/pipelines' },
      { label: 'Hugging Face Hub: Models', url: 'https://huggingface.co/docs/hub/models' },
      { label: 'Datasets documentation', url: 'https://huggingface.co/docs/datasets/index' },
    ],
  },
  {
    slug: 'gradio',
    title: 'Gradio: у модели появляется лицо',
    eyebrow: 'Интерфейс без JavaScript',
    description: 'Обернём функцию прогноза в веб-интерфейс, добавим примеры и аккуратную обработку ошибок.',
    duration: 35,
    module: 4,
    outcomes: ['Создавать Interface', 'Подключать изображения и текст', 'Отличать временную ссылку от постоянного хостинга'],
    sections: [
      {
        heading: 'Вся магия — обычная Python-функция',
        body: [
          'Gradio получает вход пользователя, вызывает функцию и показывает возвращённое значение. Начни с функции, которую можно проверить в терминале без интерфейса.',
          'inputs и outputs описывают компоненты. examples даёт готовые примеры, чтобы человек сразу понял, что отправлять.',
        ],
        code: {
          title: 'app.py',
          language: 'python',
          code: `import gradio as gr

def classify_text(text):
    if not text.strip():
        return {"Введите текст": 1.0}
    result = classifier(text)[0]
    return {result["label"]: float(result["score"])}

demo = gr.Interface(
    fn=classify_text,
    inputs=gr.Textbox(label="Отзыв", lines=4),
    outputs=gr.Label(label="Предсказание"),
    title="Анализ отзыва",
    description="Учебная модель. Не используйте личные данные.",
    examples=[["This course is clear"], ["I did not understand it"]],
)

if __name__ == "__main__":
    demo.launch()`,
        },
      },
      {
        heading: 'Модель загружаем один раз',
        body: [
          'Тяжёлую модель создаём вне функции прогноза. Иначе каждый клик будет заново скачивать или читать веса. Для изображения функция получает PIL.Image, если компонент настроен с type="pil".',
        ],
        code: {
          title: 'Изображение → метки',
          language: 'python',
          code: `def predict_image(image):
    if image is None:
        return None
    batch = preprocess(image).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(batch).softmax(1)[0]
    return {classes[i]: float(probabilities[i]) for i in range(len(classes))}

image_demo = gr.Interface(
    predict_image,
    gr.Image(type="pil", label="Фотография"),
    gr.Label(num_top_classes=3),
)`,
        },
        note: {
          tone: 'idea',
          title: 'Проверь два состояния',
          text: 'Попробуй нормальный вход и пустой/неправильный. Хороший интерфейс объясняет проблему, а не показывает длинный traceback пользователю.',
        },
      },
      {
        heading: 'Поделиться сейчас или разместить навсегда',
        body: [
          'demo.launch(share=True) создаёт временную публичную ссылку, но вычисления остаются на твоём компьютере: закроешь процесс — демо перестанет работать. Никогда не открывай так доступ к приватным файлам или командам.',
          'Для постоянной ссылки используем Hugging Face Spaces. Это следующий урок и финал каждого проекта курса.',
        ],
        code: {
          title: 'Локальный запуск',
          language: 'bash',
          code: `pip install gradio
python app.py
# Локальный адрес появится в терминале, обычно:
# http://127.0.0.1:7860`,
        },
      },
    ],
    task: {
      title: 'Сделай интерфейс с проверкой',
      instructions: 'Создай приложение, которое принимает текст и число от 1 до 5, а возвращает повторённый текст. Пустой текст должен давать понятное сообщение.',
      hint: 'Для числа подойдёт gr.Slider(minimum=1, maximum=5, step=1).',
      solution: `def repeat(text, count):
    if not text.strip():
        return "Введите текст"
    return " ".join([text] * int(count))

demo = gr.Interface(repeat, ["text", gr.Slider(1, 5, step=1)], "text")`,
    },
    docs: [
      { label: 'Gradio Quickstart', url: 'https://www.gradio.app/guides/quickstart' },
      { label: 'Gradio Interface', url: 'https://www.gradio.app/docs/gradio/interface' },
    ],
  },
  {
    slug: 'deployment',
    title: 'Деплой: путь от app.py до ссылки',
    eyebrow: 'Hugging Face Spaces и воспроизводимость',
    description: 'Подготовим зависимости, проверим запуск с нуля, опубликуем Space и настроим обновления из GitHub.',
    duration: 45,
    module: 4,
    outcomes: ['Собирать файлы Space', 'Публиковать через Git или Gradio CLI', 'Проверять публичный прогноз и логи'],
    sections: [
      {
        heading: 'Минимальный Space — три файла',
        body: [
          'app.py запускает интерфейс, requirements.txt перечисляет Python-зависимости, README.md содержит метаданные и описание. Модель можно хранить рядом или загружать из Hub.',
          'Не отправляй .venv, данные, токены и огромные временные файлы. Версии зависимостей фиксируй после успешной локальной проверки.',
        ],
        code: {
          title: 'README.md для Space',
          language: 'yaml',
          code: `---
title: My PyTorch Demo
emoji: 🧠
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.0.0
app_file: app.py
pinned: false
---

# My PyTorch Demo
Что делает модель, на каких данных обучена и где её ограничения.`,
        },
        note: {
          tone: 'tip',
          title: 'Версия — пример, не закон',
          text: 'Возьми sdk_version из установленной и проверенной версии Gradio: pip show gradio. Не копируй номер слепо, если локально используется другая.',
        },
      },
      {
        heading: 'Публикация через Git',
        body: [
          'В интерфейсе Hugging Face создай Space с SDK Gradio, затем добавь его как отдельный Git remote. Публикация обычным push сохраняет историю и не требует ручной загрузки файлов.',
          'Можно также выполнить gradio deploy в папке приложения. Он проведёт через создание Space и загрузку файлов.',
        ],
        code: {
          title: 'Отправка в Space',
          language: 'bash',
          code: `git init -b main
git add app.py requirements.txt README.md
git commit -m "Deploy PyTorch demo"
git remote add space https://huggingface.co/spaces/ВАШ-ЛОГИН/my-demo
git push space main

# Альтернатива:
# gradio deploy`,
        },
        note: {
          tone: 'warning',
          title: 'Токен не в URL',
          text: 'Не вписывай HF token в адрес remote и не сохраняй его в репозитории. Используй hf auth login или менеджер учётных данных.',
        },
      },
      {
        heading: 'Деплой заканчивается проверкой, а не push',
        body: ['Открой страницу Space и дождись Running. Если статус Error, смотри Logs: чаще всего не хватает зависимости, неверно указан app_file или модель не помещается в бесплатную память.'],
        bullets: ['Отправь один заранее известный вход и сверь ответ с локальным.', 'Проверь пустой и слишком большой файл.', 'Убедись, что логи не печатают токены и личные данные.', 'Добавь в README лицензию, ограничения и пример запуска.', 'Для GitHub → Spaces можно настроить синхронизацию через GitHub Actions, но токен храни только в Secrets.'],
        code: {
          title: 'Проверка зависимостей',
          language: 'bash',
          code: `python -m venv .deploy-check
source .deploy-check/bin/activate
pip install -r requirements.txt
python app.py
# Открой локальный адрес и сделай реальный прогноз`,
        },
      },
    ],
    task: {
      title: 'Чек-лист перед публикацией',
      instructions: 'Создай requirements.txt, проверь приложение в чистом окружении и составь README с задачей, примером входа, ограничениями и лицензией.',
      hint: 'Начни с небольшого списка прямых зависимостей. Полный pip freeze сохрани отдельно только после успешного запуска в чистом окружении.',
      solution: `requirements = [
    "torch==2.11.*",
    "gradio>=6,<7",
]
# После успешной локальной проверки сохрани фактическое окружение:
# pip freeze > requirements.lock
# Для Transformers добавь совместимую проверенную версию отдельно.`,
    },
    docs: [
      { label: 'Gradio: Sharing Your App', url: 'https://www.gradio.app/guides/sharing-your-app' },
      { label: 'Hugging Face Spaces Overview', url: 'https://huggingface.co/docs/hub/spaces-overview' },
      { label: 'GitHub Actions для Spaces', url: 'https://huggingface.co/docs/hub/spaces-github-actions' },
    ],
  },
]
