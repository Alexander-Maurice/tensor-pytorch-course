import type { Project } from '@/types/course'

export const fastaiProjects: Project[] = [
  {
    slug: 'fastai-pets',
    mode: 'Дообучение',
    title: 'Классификатор питомцев на fastai',
    shortTitle: 'fastai · Pets · Gradio',
    tagline: 'Короткий путь от Oxford-IIIT Pet до публичного приложения — с проверкой данных, ошибок и безопасного экспорта.',
    description: 'Соберём двухклассовый классификатор кошек и собак, дообучим ResNet18, найдём тяжёлые изображения и опубликуем собственный Learner через Gradio на Hugging Face Spaces.',
    level: 'Уверенно',
    duration: '2–4 часа',
    modality: 'Изображения',
    stack: ['fastai', 'PyTorch', 'ResNet18', 'Gradio', 'Spaces'],
    result: 'Веб-приложение принимает фотографию и показывает вероятности двух классов: cat и dog.',
    prerequisites: ['Предобученные модели', 'DataLoaders и DataBlock', 'Learner и fine_tune', 'Gradio и Spaces'],
    steps: [
      {
        title: 'Формулируем задачу и осматриваем данные',
        goal: 'Понять, какие именно ответы модель имеет право выдавать.',
        body: [
          'Oxford-IIIT Pet содержит 7 349 изображений и 37 пород. Для короткого проекта мы не угадываем породу: по соглашению датасета имена файлов кошек начинаются с заглавной буквы, поэтому задача сводится к cat/dog.',
          'Правило метки выносим в pet_labels.py уже сейчас. При экспорте fastai сохранит ссылку на функцию, поэтому тот же импортируемый файл понадобится приложению.',
        ],
        code: {
          title: 'pet_labels.py и первый осмотр',
          language: 'python',
          code: `# pet_labels.py
def pet_label(path):
    return "cat" if path.name[0].isupper() else "dog"

# explore.py
from fastai.vision.all import *
from pet_labels import pet_label

path = untar_data(URLs.PETS) / "images"
files = get_image_files(path)

print("Изображений:", len(files))
print("Пример:", files[0].name)
print("Метка:", pet_label(files[0]))`,
        },
        check: 'Датасет скачан, число файлов соответствует Oxford-IIIT Pet, а функция возвращает только cat или dog.',
      },
      {
        title: 'Собираем DataLoaders и смотрим батч',
        goal: 'Зафиксировать разбиение, преобразования и порядок классов.',
        body: [
          'DataBlock связывает пути к файлам, функцию метки и RandomSplitter. Resize приводит изображения к размеру 224, а aug_transforms добавляет умеренные изменения обучающего батча.',
          'На show_batch убедись, что подписи соответствуют животным и важные части изображения не исчезают. Случайный split удобен для учебного примера, но похожие снимки одного животного могут сделать проверку слишком оптимистичной.',
        ],
        code: {
          title: 'train.py — данные',
          language: 'python',
          code: `from fastai.vision.all import *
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
print("Классы:", dls.vocab)
print("Train / valid:", len(dls.train_ds), len(dls.valid_ds))
dls.show_batch(max_n=9, nrows=3)`,
        },
        check: 'Train и valid не пустые, классы в ожидаемом порядке, батч читается и подписи визуально верны.',
      },
      {
        title: 'Дообучаем ResNet18',
        goal: 'Получить воспроизводимый baseline без написания ручного цикла.',
        body: [
          'vision_learner подставляет новую классификационную голову под два класса. fine_tune сначала обучает голову, затем дообучает сеть. Начни с одной эпохи: цель первого прогона — проверить весь маршрут, а не выжать максимум.',
          'Сохрани вывод метрик и seed в заметках эксперимента. accuracy показывает долю верных ответов, error_rate — долю ошибок; вместе они должны давать единицу с точностью до округления.',
        ],
        code: {
          title: 'train.py — обучение',
          language: 'python',
          code: `learn = vision_learner(
    dls,
    resnet18,
    metrics=[accuracy, error_rate],
)

learn.fine_tune(1, base_lr=1e-3)
print("Validation:", learn.validate())

# Отдельное сохранение состояния для продолжения обучения:
learn.save("pets-resnet18")`,
        },
        check: 'Обучение завершается без NaN, validation возвращает метрики, а тип learn.model — PyTorch nn.Module.',
      },
      {
        title: 'Разбираем ошибки и экспортируем',
        goal: 'Проверить не только среднюю метрику, но и конкретные неудачи.',
        body: [
          'Матрица ошибок и top losses помогают найти неправильные метки, необычный фон и слишком сильную обрезку. Не удаляй неудобные validation-примеры ради красивого числа: сначала выясни причину.',
          'export создаёт файл для inference. Сразу проверь его в новом процессе на CPU. Загружать можно только собственный доверенный .pkl: pickle способен выполнить произвольный код, поэтому чужие файлы и пользовательская загрузка модели запрещены.',
        ],
        code: {
          title: 'Ошибки, экспорт и новый процесс',
          language: 'python',
          code: `interp = ClassificationInterpretation.from_learner(learn)
interp.plot_confusion_matrix()
interp.plot_top_losses(9, nrows=3)

from pathlib import Path
Path("artifacts").mkdir(exist_ok=True)
learn.export("artifacts/pets.pkl")

# В отдельном check_inference.py:
# from fastai.vision.all import load_learner
# from pet_labels import pet_label  # noqa: F401
# inference = load_learner("artifacts/pets.pkl", cpu=True)
# print(inference.predict("test.jpg"))`,
        },
        check: 'Эталонное изображение даёт осмысленный прогноз в новом процессе, pet_labels.py импортируется, чужие .pkl не используются.',
      },
      {
        title: 'Создаём Gradio-приложение',
        goal: 'Загрузить модель один раз и вернуть понятные вероятности.',
        body: [
          'gr.Image(type="pil") передаёт функции PIL-изображение. learn.predict возвращает класс, индекс и тензор вероятностей. Для gr.Label превращаем его в словарь, используя классы из learn.dls.vocab.',
          'Приложение принимает только изображение, не файл Learner. В описании честно указано, что модель знает только кошек и собак: для лисы она всё равно вынуждена выбрать один из двух знакомых классов.',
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

def predict(image):
    if image is None:
        return {}
    _, _, probabilities = learn.predict(image)
    return {
        str(label): float(probability)
        for label, probability in zip(learn.dls.vocab, probabilities)
    }

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Фотография питомца"),
    outputs=gr.Label(num_top_classes=2),
    title="Кошка или собака?",
    description="fastai + ResNet18. Только два класса; модель может ошибаться.",
)

if __name__ == "__main__":
    demo.launch()`,
        },
        check: 'Пустой вход возвращает пустой результат, обычное фото показывает cat/dog, а веса не загружаются заново при каждом клике.',
      },
      {
        title: 'Публикуем Space и повторяем прогноз',
        goal: 'Доказать, что приложение работает без ноутбука и локального кэша.',
        body: [
          'Создай Space с SDK Gradio и загрузи app.py, pet_labels.py, собственный artifacts/pets.pkl, requirements.txt и README.md. В requirements перечисли прямые зависимости; точные версии зафиксируй после успешной проверки в чистом окружении.',
          'Деплой заканчивается не git push, а проверкой: дождись Running, отправь эталонное фото и сверь ответ с локальным. Если статус Error, читай логи — часто причина в отсутствующем pet_labels.py, несовместимых версиях или нехватке памяти.',
        ],
        code: {
          title: 'Файлы и публикация',
          language: 'bash',
          code: `# requirements.txt до фиксации проверенных версий:
# fastai
# torch
# gradio
# pillow

python app.py
# Сделай локальный эталонный прогноз

git init -b main
git add app.py pet_labels.py artifacts/pets.pkl requirements.txt README.md
git commit -m "Deploy fastai pets classifier"
git remote add space https://huggingface.co/spaces/ВАШ-ЛОГИН/fastai-pets
git push space main
# Затем проверь Running и эталонный прогноз в Space`,
        },
        check: 'Space находится в Running, эталонный ответ совпадает с локальным, README описывает данные, два класса и ограничения.',
      },
    ],
    pitfalls: [
      { title: 'load_learner не находит pet_label', text: 'Добавь pet_labels.py с исходной функцией и запускай приложение так, чтобы этот модуль импортировался. Не заменяй её lambda или копией в __main__.' },
      { title: 'Пользователь предлагает свою модель .pkl', text: 'Не загружай её. Pickle может выполнить произвольный код; приложение принимает только изображения, а Learner остаётся собственным доверенным файлом.' },
      { title: 'Validation почти идеальна, свои фото плохие', text: 'Проверь похожие изображения в train/valid и различие доменов. Учебный random split не доказывает качество на любом новом снимке.' },
      { title: 'На другом животном уверенный неверный ответ', text: 'Это ожидаемое ограничение закрытого набора из двух классов, а не доказательство, что модель распознала новый вид.' },
    ],
    docs: [
      { label: 'fast.ai Lesson 2: Deployment', url: 'https://course.fast.ai/Lessons/lesson2.html' },
      { label: 'fastai Vision tutorial', url: 'https://docs.fast.ai/tutorials/beginner/tutorial.vision.html' },
      { label: 'Learner: export и load_learner', url: 'https://docs.fast.ai/training/learner.html' },
      { label: 'Hugging Face Spaces', url: 'https://huggingface.co/docs/hub/spaces-overview' },
    ],
  },
]
