import type { Lesson } from '@/types/course'

export const module5Lessons: Lesson[] = [
  {
    slug: 'fastai-intro',
    title: 'fastai: сначала результат, потом детали',
    eyebrow: 'Знакомство с философией fast.ai',
    description: 'Посмотрим, как устроен официальный курс fast.ai, установим библиотеку и обучим первый классификатор без длинного цикла.',
    duration: 40,
    module: 5,
    outcomes: ['Объяснять top-down подход', 'Ориентироваться в официальном курсе', 'Запускать Pets classifier'],
    sections: [
      {
        heading: 'Сначала строим дом, потом изучаем каждый кирпич',
        body: [
          'Официальный Practical Deep Learning for Coders 2022, part 1 — бесплатный курс fast.ai из девяти уроков примерно по 90 минут. Он рассчитан на людей с опытом программирования и не требует университетской математики.',
          'Его подход называется top-down: сначала ты обучаешь полезную модель на своих данных, а затем постепенно открываешь внутренние механизмы. Наш курс шёл снизу вверх — от тензоров к приложению. Теперь оба маршрута встречаются, и короткий код fastai перестаёт быть магией.',
        ],
        bullets: [
          'Начало курса: компьютерное зрение, собственный датасет и деплой через Gradio.',
          'Далее: NLP, табличные данные, рекомендации и случайный лес.',
          'Основы: SGD, линейные модели, нейросеть и обучающий цикл с нуля.',
          'Part 2: diffusion-модели, собственные архитектуры и небольшой фреймворк miniai.',
        ],
        note: {
          tone: 'idea',
          title: 'Как совмещать курсы',
          text: 'Смотри официальный урок fast.ai, а непонятный механизм проверяй в наших главах о тензорах, autograd и цикле обучения. Это не дословная копия чужого курса, а практический мост между ним и PyTorch.',
        },
      },
      {
        heading: 'Первый классификатор занимает несколько строк',
        body: [
          'Сначала установи подходящий PyTorch по официальной инструкции, затем fastai в отдельное окружение. Пример ниже скачивает Oxford-IIIT Pet: 7 349 изображений 37 пород кошек и собак. Для первого запуска мы упрощаем задачу до двух классов — кошка или собака.',
          'В этом датасете имена файлов кошек начинаются с заглавной буквы. Это соглашение конкретного набора данных, а не способ распознавать животных по имени файла в реальном приложении.',
        ],
        code: {
          title: 'Установка и первый запуск',
          language: 'python',
          code: `# В терминале после установки PyTorch:
# pip install fastai

from fastai.vision.all import *

path = untar_data(URLs.PETS) / "images"

def is_cat(name):
    return name[0].isupper()

files = get_image_files(path)
dls = ImageDataLoaders.from_name_func(
    path,
    files,
    valid_pct=0.2,
    seed=42,
    label_func=is_cat,
    item_tfms=Resize(224),
)

learn = vision_learner(dls, resnet34, metrics=error_rate)
learn.fine_tune(1)

print(dls.vocab)`,
        },
        note: {
          tone: 'tip',
          title: 'Дай компьютеру время',
          text: 'Первый запуск скачивает датасет и веса предобученной модели. На CPU обучение может быть медленным, поэтому для эксперимента подойдут Colab или другая GPU-среда. Сначала проверь, что код запускается, и только потом увеличивай число эпох.',
        },
      },
      {
        heading: 'Короткая запись не отменяет PyTorch',
        body: [
          'DataLoaders поставляет батчи, Learner соединяет данные, модель, loss, оптимизатор и метрики. Метод fine_tune запускает знакомые forward, loss, backward и optimizer.step, добавляя стратегию дообучения предобученной сети.',
          'Внутри learn.model находится обычная PyTorch-модель. А события callbacks показывают, что вместо рукописного цикла появилась система аккуратных точек расширения.',
        ],
        code: {
          title: 'Открываем капот',
          language: 'python',
          code: `print(type(learn.model))
print(learn.loss_func)

# Показывает этапы цикла и события callbacks:
learn.show_training_loop()

# Проверяем вход и устройство модели привычным способом:
images, labels = dls.one_batch()
print(images.shape, labels.shape)
print(next(learn.model.parameters()).device)`,
        },
      },
    ],
    task: {
      title: 'Докажи, что первый прогон повторяется',
      instructions: 'Запусти Pets classifier с seed=42, выпиши dls.vocab и сохрани значение error_rate после одной эпохи. Затем сделай прогноз для одного изображения из validation.',
      hint: 'Для прогноза можно передать learn.predict путь к файлу. Индекс 0 обозначает класс, 1 — его номер, 2 — вероятности.',
      solution: `sample = dls.valid_ds.items[0]
label, index, probabilities = learn.predict(sample)
print("Классы:", dls.vocab)
print("Прогноз:", label)
print("Уверенность:", probabilities[index].item())`,
    },
    docs: [
      { label: 'Официальный курс fast.ai', url: 'https://course.fast.ai/' },
      { label: 'Lesson 1: Getting started', url: 'https://course.fast.ai/Lessons/lesson1.html' },
      { label: 'fastai Quick Start', url: 'https://docs.fast.ai/quick_start.html' },
    ],
  },
  {
    slug: 'fastai-data',
    title: 'DataLoaders и DataBlock: данные по полочкам',
    eyebrow: 'Вход, метка, разбиение и преобразования',
    description: 'Соберём понятный конвейер изображений, посмотрим батч глазами и не дадим одинаковым примерам попасть в train и validation.',
    duration: 40,
    module: 5,
    outcomes: ['Настраивать DataBlock', 'Проверять батчи и классы', 'Выбирать честный validation split'],
    sections: [
      {
        heading: 'DataLoaders — два организованных потока',
        body: [
          'Объект dls одновременно хранит обучающий и проверочный потоки: dls.train и dls.valid. Он знает классы, преобразования и устройство, поэтому Learner получает не просто картинки, а согласованный способ работы с ними.',
          'Перед обучением всегда посмотри один батч. Форма тензора и числа меток — быстрый способ заметить неверный размер, порядок классов или случайное смешение данных.',
        ],
        code: {
          title: 'Осмотр готовых DataLoaders',
          language: 'python',
          code: `print("Классы:", dls.vocab)
print("Батчей train / valid:", len(dls.train), len(dls.valid))

images, labels = dls.one_batch()
print("Изображения:", images.shape)
print("Первые метки:", labels[:8])

dls.show_batch(max_n=9, nrows=3)`,
        },
        note: {
          tone: 'idea',
          title: 'Смотри не только на красивые картинки',
          text: 'На show_batch проверь, соответствует ли подпись содержимому, не обрезаны ли важные части объекта и не слишком ли сильны аугментации. Числа метрик не заменяют этот осмотр.',
        },
      },
      {
        heading: 'DataBlock — рецепт из пяти ответов',
        body: [
          'DataBlock отвечает на простые вопросы: где взять элементы, как получить вход и метку, как разделить данные и как преобразовать один элемент и целый батч. Для Pets входом будет изображение, выходом — категория.',
          'Функцию pet_label держим в отдельном импортируемом файле pet_labels.py. Так её проще проверить, а экспортированную модель — загрузить в приложении.',
        ],
        code: {
          title: 'pet_labels.py и train.py',
          language: 'python',
          code: `# pet_labels.py
def pet_label(path):
    return "cat" if path.name[0].isupper() else "dog"

# train.py
from fastai.vision.all import *
from pet_labels import pet_label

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
dls.show_batch(max_n=6)`,
        },
      },
      {
        heading: 'Случайное разбиение не всегда честное',
        body: [
          'RandomSplitter удобен для знакомства, но похожие кадры одного животного могут попасть в обе части. Тогда validation покажет слишком радужный результат: модель видела почти тот же пример во время обучения.',
          'Если в данных есть группы — один человек, пациент, видеоролик или источник — разделяй по группам. Для последовательностей во времени обычно проверяют на более позднем отрезке. Главное правило: validation должен походить на будущие данные, но не пересекаться с train.',
        ],
        bullets: [
          'valid_pct=0.2 означает примерно 20% примеров для проверки.',
          'seed фиксирует случайное разбиение, а не гарантирует отсутствие утечки.',
          'item_tfms применяется к одному элементу, batch_tfms — к батчу.',
          'Проверочные данные не используй для подбора бесконечного числа вариантов: иначе они постепенно станут частью обучения.',
        ],
        note: {
          tone: 'warning',
          title: 'Сначала раздели, потом улучшай',
          text: 'Нельзя удалять дубликаты из validation после того, как посмотрел результат, лишь ради красивой метрики. Исправь правило разбиения и заново проведи весь эксперимент.',
        },
      },
    ],
    task: {
      title: 'Собери DataBlock для своих папок',
      instructions: 'Представь данные data/train и data/valid с подпапками cat и dog. Создай DataBlock, который берёт все изображения и получает метку из имени родительской папки.',
      hint: 'Для готового разбиения по папкам train/valid подойдёт GrandparentSplitter, а для имени папки — parent_label.',
      solution: `block = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    get_y=parent_label,
    splitter=GrandparentSplitter(
        train_name="train", valid_name="valid"
    ),
    item_tfms=Resize(224),
)
dls = block.dataloaders("data", bs=16)
print(dls.vocab)`,
    },
    docs: [
      { label: 'Vision tutorial', url: 'https://docs.fast.ai/tutorials/beginner/tutorial.vision.html' },
      { label: 'Data Block API', url: 'https://docs.fast.ai/data/data.block.html' },
      { label: 'DataLoaders', url: 'https://docs.fast.ai/data/data.load.html' },
    ],
  },
  {
    slug: 'fastai-training',
    title: 'Learner: дообучаем и разбираем ошибки',
    eyebrow: 'fine_tune, learning rate и callbacks',
    description: 'Обучим ResNet18, подберём скорость обучения и посмотрим не только на accuracy, но и на конкретные неудачные изображения.',
    duration: 45,
    module: 5,
    outcomes: ['Использовать fine_tune и fit_one_cycle', 'Применять lr_find с проверкой', 'Строить confusion matrix и top losses'],
    sections: [
      {
        heading: 'Сначала новая голова, затем вся сеть',
        body: [
          'vision_learner берёт предобученную архитектуру и подставляет классификатор под число классов в dls. Метод fine_tune сначала обучает новую голову, а затем осторожно дообучает остальную сеть.',
          'Это та же идея transfer learning из модуля 4, только заморозка, разморозка и скорости обучения уже собраны в проверенный сценарий.',
        ],
        code: {
          title: 'Дообучение ResNet18',
          language: 'python',
          code: `from fastai.vision.all import *

learn = vision_learner(
    dls,
    resnet18,
    metrics=[accuracy, error_rate],
)

learn.fine_tune(2, base_lr=1e-3)

# Обычная оценка на validation:
print(learn.validate())

# Внутри остаётся nn.Module из PyTorch:
print(type(learn.model))`,
        },
        note: {
          tone: 'tip',
          title: 'Одна эпоха — тоже эксперимент',
          text: 'Сначала сделай короткий прогон и проверь весь маршрут. Увеличивай эпохи только после того, как убедился в данных, метриках и сохранении модели.',
        },
      },
      {
        heading: 'Learning rate — размер шага, а не волшебное число',
        body: [
          'Слишком большой шаг раскачивает обучение, слишком маленький делает его мучительно медленным. lr_find пробует разные значения и рисует график loss. Он предлагает ориентир, но решение остаётся за тобой: смотри на устойчивый участок, а не выбирай точку вслепую.',
          'После unfreeze можно использовать fit_one_cycle. Он плавно меняет learning rate по расписанию, вместо того чтобы держать одно значение всё обучение.',
        ],
        code: {
          title: 'Поиск скорости и дообучение',
          language: 'python',
          code: `learn.unfreeze()
suggestion = learn.lr_find()
print("Ориентир:", suggestion.valley)

learn.fit_one_cycle(
    2,
    lr_max=suggestion.valley,
)

# Вернуться к обучению только новой головы:
learn.freeze()`,
        },
        note: {
          tone: 'warning',
          title: 'График важнее одного числа',
          text: 'Если кривая шумная или почти плоская, не копируй suggestion.valley автоматически. Проверь данные, попробуй консервативный learning rate и сравни эксперименты на одинаковом split.',
        },
      },
      {
        heading: 'Ошибки — это подсказки с адресом',
        body: [
          'Accuracy говорит, как часто модель права, но не объясняет, где именно она путается. Матрица ошибок показывает пары классов, а top losses помогает найти самые тяжёлые примеры.',
          'Callbacks позволяют вмешаться в цикл на событиях before_batch, after_loss, before_step и других, не переписывая его целиком. Для начала достаточно знать, что это те самые точки, в которые подключаются логирование, расписания learning rate и дополнительные проверки.',
        ],
        code: {
          title: 'Интерпретация классификатора',
          language: 'python',
          code: `interp = ClassificationInterpretation.from_learner(learn)
interp.plot_confusion_matrix()
interp.plot_top_losses(9, nrows=3)

# Посмотреть список событий цикла:
learn.show_training_loop()`,
        },
      },
    ],
    task: {
      title: 'Сравни две стратегии дообучения',
      instructions: 'Сохрани результат одной эпохи с замороженной основой. Затем разморозь сеть, выполни короткий fit_one_cycle и сравни validation metrics. Запиши, какие изображения стали ошибочными.',
      hint: 'Сравнивать нужно на одном и том же dls.valid. Не выбирай победителя только по одному случайному изображению.',
      solution: `learn.freeze()
learn.fit_one_cycle(1, lr_max=1e-3)
frozen_metrics = learn.validate()

learn.unfreeze()
learn.fit_one_cycle(1, lr_max=1e-4)
unfrozen_metrics = learn.validate()

print("Frozen:", frozen_metrics)
print("Unfrozen:", unfrozen_metrics)`,
    },
    docs: [
      { label: 'Learner', url: 'https://docs.fast.ai/training/learner.html' },
      { label: 'vision_learner', url: 'https://docs.fast.ai/vision/vision.learner.html' },
      { label: 'Interpretation', url: 'https://docs.fast.ai/training/interpret.html' },
    ],
  },
  {
    slug: 'fastai-deploy',
    title: 'Экспорт fastai и безопасный деплой',
    eyebrow: 'От Learner до Gradio Space',
    description: 'Сохраним модель для inference, загрузим её на CPU и опубликуем интерфейс, который не принимает опасные файлы от пользователей.',
    duration: 40,
    module: 5,
    outcomes: ['Отличать save от export', 'Загружать собственный Learner', 'Выбирать fastai, PyTorch или Transformers'],
    sections: [
      {
        heading: 'save сохраняет состояние, export собирает inference',
        body: [
          'learn.save полезен во время обучения для сохранения весов и состояния. learn.export сохраняет Learner вместе с DataLoaders и преобразованиями, необходимыми для прогноза, но без обучающих items и состояния оптимизатора.',
          'load_learner(cpu=True) позволяет открыть собственный экспорт на машине без GPU. predict возвращает расшифрованный класс, его индекс и вероятности.',
        ],
        code: {
          title: 'Экспорт и проверка прогноза',
          language: 'python',
          code: `from pathlib import Path
from fastai.vision.all import *

Path("artifacts").mkdir(exist_ok=True)
learn.export("artifacts/pets.pkl")

from pet_labels import pet_label  # noqa: F401
inference = load_learner("artifacts/pets.pkl", cpu=True)
label, index, probabilities = inference.predict("cat.jpg")

print(label)
print(probabilities[index].item())`,
        },
        note: {
          tone: 'warning',
          title: 'Pickle — не формат для чужих файлов',
          text: 'load_learner использует pickle, который может выполнить произвольный код при загрузке. Открывай только собственный доверенный .pkl. Никогда не принимай его от пользователей Gradio и не скачивай из неизвестных источников.',
        },
      },
      {
        heading: 'Gradio загружает модель один раз',
        body: [
          'Функция classify получает PIL-изображение и возвращает словарь классов и вероятностей. Список классов берём из learn.dls.vocab, чтобы порядок совпадал с обучением.',
          'Пользовательские функции и трансформации должны находиться в импортируемом модуле с тем же именем и расположением, что при обучении. Поэтому pet_labels.py отправляется в Space рядом с app.py; lambda и функции из __main__ для экспортируемого Learner — плохой выбор.',
        ],
        code: {
          title: 'app.py',
          language: 'python',
          code: `from pathlib import Path
import gradio as gr
from fastai.vision.all import load_learner
from pet_labels import pet_label  # noqa: F401 — нужен при загрузке Learner

model_path = Path(__file__).parent / "artifacts" / "pets.pkl"
learn = load_learner(model_path, cpu=True)

def classify(image):
    if image is None:
        return {}
    _, _, probabilities = learn.predict(image)
    return {
        str(label): float(probability)
        for label, probability in zip(learn.dls.vocab, probabilities)
    }

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Фотография"),
    outputs=gr.Label(num_top_classes=2),
    title="Кошка или собака?",
    description="Учебная модель знает только два класса и может ошибаться.",
)

if __name__ == "__main__":
    demo.launch()`,
        },
      },
      {
        heading: 'Какой инструмент выбрать для следующей задачи',
        body: [
          'fastai удобен, когда нужен короткий высокоуровневый маршрут: DataLoaders, Learner, дообучение и экспорт. Чистый PyTorch даёт максимальный контроль над нестандартным циклом и архитектурой. Hugging Face Transformers — основной выбор для современных предобученных моделей текста и мультимодальных задач.',
          'Эти инструменты не соперники: fastai построен поверх PyTorch, а знание тензоров помогает работать со всеми тремя. Для Space подготовь app.py, доверенный pets.pkl, pet_labels.py, requirements.txt и README.md.',
        ],
        bullets: [
          'Быстрый baseline на изображениях или таблицах — fastai.',
          'Своя сложная логика обучения — явный цикл PyTorch.',
          'Готовые трансформеры и Hub — Transformers.',
          'Версии зависимостей фиксируй после успешной локальной проверки.',
        ],
        code: {
          title: 'Минимальные файлы Space',
          language: 'text',
          code: `space/
├── app.py
├── artifacts/
│   └── pets.pkl      # только собственный доверенный экспорт
├── pet_labels.py
├── requirements.txt
└── README.md

# Прямые зависимости, без непроверенных номеров:
# fastai
# torch
# gradio
# pillow`,
        },
      },
    ],
    task: {
      title: 'Проведи ревизию перед публикацией',
      instructions: 'Проверь, что модель загружается на CPU в новом процессе, pet_labels.py доступен приложению, а Gradio принимает только изображение, но не .pkl. Сделай один эталонный прогноз до и после экспорта.',
      hint: 'Проверка в том же ноутбуке может скрыть отсутствующий импорт. Запускай app.py отдельным процессом.',
      solution: `# В отдельном процессе, с собственным файлом:
from fastai.vision.all import load_learner
from pet_labels import pet_label  # noqa: F401

learn = load_learner("artifacts/pets.pkl", cpu=True)
print(learn.dls.vocab)
print(learn.predict("cat.jpg"))

# pet_labels.py должен быть рядом с app.py и в Space.
# Компонент загрузки .pkl от пользователей не создаём.`,
    },
    docs: [
      { label: 'Learner: export и load_learner', url: 'https://docs.fast.ai/training/learner.html' },
      { label: 'fast.ai Lesson 2: Deployment', url: 'https://course.fast.ai/Lessons/lesson2.html' },
      { label: 'Hugging Face Spaces', url: 'https://huggingface.co/docs/hub/spaces-overview' },
    ],
  },
]
