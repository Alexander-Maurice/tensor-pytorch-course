import type { Lesson } from '@/types/course'

export const module1Lessons: Lesson[] = [
  {
    slug: 'start',
    title: 'Подготовка и первый запуск',
    eyebrow: 'Настраиваем рабочее место',
    description: 'Установим PyTorch, создадим изолированное окружение и проверим, что тензоры действительно считаются.',
    duration: 20,
    module: 1,
    outcomes: ['Создавать виртуальное окружение', 'Проверять версию PyTorch и устройство', 'Запускать первый тензорный расчёт'],
    sections: [
      {
        heading: 'Зачем нужно отдельное окружение',
        body: [
          'Представь, что каждый проект — отдельный рюкзак. Библиотеки для курса лежат в одном рюкзаке и не смешиваются с инструментами других проектов. Такой рюкзак называется виртуальным окружением.',
          'Нужен Python 3.11 или новее. Команды ниже выполняются в терминале: сначала создаём окружение .venv, затем активируем его и устанавливаем три основные библиотеки курса.',
        ],
        code: {
          title: 'Терминал — macOS / Linux',
          language: 'bash',
          code: `python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio matplotlib`,
        },
        note: {
          tone: 'tip',
          title: 'Windows',
          text: 'Активация в PowerShell: .venv\\Scripts\\Activate.ps1. Для NVIDIA GPU возьми команду в официальном установщике PyTorch: она подберёт нужную сборку CUDA.',
        },
      },
      {
        heading: 'Проверяем не установку, а вычисление',
        body: [
          'Номер версии сам по себе мало что доказывает. Поэтому создадим два тензора, сложим их и посмотрим, какое устройство доступно. CUDA — ускоритель NVIDIA, MPS — ускоритель Apple Silicon, CPU есть всегда.',
        ],
        code: {
          title: 'check.py',
          language: 'python',
          code: `import torch

print("PyTorch:", torch.__version__)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

x = torch.tensor([1., 2., 3.], device=device)
y = torch.tensor([10., 20., 30.], device=device)
print("Устройство:", device)
print("Результат:", x + y)`,
        },
        note: {
          tone: 'idea',
          title: 'Что должно получиться',
          text: 'Строка Результат: tensor([11., 22., 33.]). Устройство может быть cpu — для первых уроков его достаточно.',
        },
      },
      {
        heading: 'Устраиваем проект так, чтобы не потеряться',
        body: ['Начни с простой структуры. Код, данные и сохранённые модели не должны лежать в одной куче. Папку data обычно не отправляют в Git: датасеты тяжёлые и скачиваются заново.'],
        bullets: ['course/ — корень проекта', 'course/src/ — Python-код', 'course/data/ — локальные данные', 'course/artifacts/ — обученные веса и графики'],
        code: {
          title: '.gitignore',
          language: 'gitignore',
          code: `.venv/
__pycache__/
data/
artifacts/
.DS_Store`,
        },
      },
    ],
    task: {
      title: 'Собери свой стартовый набор',
      instructions: 'Создай окружение, запусти check.py и измени пример так, чтобы он считал среднее трёх чисел вместо сложения.',
      hint: 'Сложи x и y, а затем вызови у результата метод .mean().',
      solution: `result = (x + y).mean()
print("Среднее:", result.item())`,
    },
    docs: [
      { label: 'Официальный установщик PyTorch', url: 'https://pytorch.org/get-started/locally/' },
      { label: 'PyTorch: Learn the Basics', url: 'https://docs.pytorch.org/tutorials/beginner/basics/intro.html' },
    ],
  },
  {
    slug: 'tensors',
    title: 'Тензоры: коробки с числами',
    eyebrow: 'Фундамент PyTorch',
    description: 'Создание, форма, типы, индексация и матричные операции — всё, чтобы уверенно управлять данными.',
    duration: 35,
    module: 1,
    outcomes: ['Читать shape и dtype', 'Отличать поэлементное умножение от матричного', 'Менять форму без изменения данных'],
    sections: [
      {
        heading: 'Один тензор — много размеров',
        body: [
          'Скаляр — одно число. Вектор — строка чисел. Матрица — таблица. Тензор — общее название для такой коробки любой размерности. Изображение, например, часто хранится как [каналы, высота, ширина].',
          'Два свойства помогают понять любой тензор: shape описывает размеры коробки, dtype — тип чисел внутри. Нейросети обычно работают с float32.',
        ],
        code: {
          title: 'Создание и осмотр',
          language: 'python',
          code: `import torch

vector = torch.tensor([1., 2., 3.])
matrix = torch.tensor([[1., 2., 3.],
                       [4., 5., 6.]])
image = torch.rand(3, 64, 64)

print(matrix.shape)  # torch.Size([2, 3])
print(matrix.dtype)  # torch.float32
print(image.shape)   # torch.Size([3, 64, 64])

zeros = torch.zeros(2, 3)
ones = torch.ones(3)
sequence = torch.arange(12)`,
        },
        note: {
          tone: 'warning',
          title: 'Частая ошибка',
          text: 'torch.tensor([1, 2, 3]) создаст целочисленный int64. Для обучения явно добавь dtype=torch.float32 или точки после чисел.',
        },
      },
      {
        heading: 'Операции: позиция к позиции или строка на столбец',
        body: [
          'Знаки + и * работают поэлементно: первый элемент складывается с первым, второй — со вторым. Матричное умножение обозначается @. Именно оно соединяет признаки с весами нейросети.',
        ],
        code: {
          title: 'Три разных умножения',
          language: 'python',
          code: `x = torch.tensor([1., 2., 3.])
y = torch.tensor([10., 20., 30.])

print(x * y)   # [10., 40., 90.] — поэлементно
print(x * 5)   # [ 5., 10., 15.] — со скаляром
print(x @ y)   # 140. — скалярное произведение

A = torch.tensor([[1., 2.], [3., 4.]])
B = torch.tensor([[5., 6.], [7., 8.]])
print(A @ B)   # [[19., 22.], [43., 50.]]
print(A.mean())`,
        },
      },
      {
        heading: 'Достаём части и меняем форму',
        body: [
          'Индексация похожа на списки Python, а двоеточие означает «возьми всё по этой оси». reshape только перекладывает те же элементы в новую форму: произведение размеров должно остаться прежним.',
        ],
        code: {
          title: 'Индексация и reshape',
          language: 'python',
          code: `m = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])

print(m[0])       # [1, 2, 3] — первая строка
print(m[1, 2])    # 6
print(m[:, 0])    # [1, 4] — первый столбец

t = torch.arange(12)
print(t.reshape(3, 4))
print(t.reshape(2, -1))  # -1: PyTorch вычислит размер сам`,
        },
        note: {
          tone: 'tip',
          title: 'Правило спасения',
          text: 'Если модель ругается на размеры, напечатай x.shape до входа в слой и после него. Большинство ошибок становятся очевидными на этом шаге.',
        },
      },
    ],
    task: {
      title: 'Матрица от 1 до 9',
      instructions: 'Создай матрицу 3×3 со значениями от 1 до 9, умножь её на 10, найди сумму и выведи последний столбец.',
      hint: 'arange(1, 10) создаёт девять чисел; reshape(3, 3) складывает их в матрицу.',
      solution: `m = torch.arange(1, 10).reshape(3, 3)
scaled = m * 10
print(scaled.sum())   # tensor(450)
print(scaled[:, -1])  # tensor([30, 60, 90])`,
    },
    docs: [
      { label: 'PyTorch: Tensors', url: 'https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html' },
      { label: 'Справочник torch', url: 'https://docs.pytorch.org/docs/stable/torch.html' },
    ],
  },
  {
    slug: 'autograd',
    title: 'Autograd: след из производных',
    eyebrow: 'Как модель понимает, куда двигаться',
    description: 'На одном числе увидим, как PyTorch запоминает операции и автоматически вычисляет градиенты.',
    duration: 30,
    module: 1,
    outcomes: ['Включать отслеживание requires_grad', 'Запускать backward', 'Правильно очищать градиенты'],
    sections: [
      {
        heading: 'Градиент — подсказка, а не страшная математика',
        body: [
          'Представь, что спускаешься с горы в тумане. Видно только наклон под ногами. Градиент — этот наклон: он подсказывает, как изменить параметр, чтобы ошибка уменьшилась.',
          'Если у тензора включён requires_grad=True, PyTorch запоминает операции. Вызов backward() проходит по ним в обратную сторону и складывает производные в поле .grad.',
        ],
        code: {
          title: 'Одна формула и её производная',
          language: 'python',
          code: `import torch

x = torch.tensor(3.0, requires_grad=True)
y = 2 * x ** 2 + 1

print(y)  # tensor(19., grad_fn=<AddBackward0>)
y.backward()
print(x.grad)  # tensor(12.): dy/dx = 4x = 12`,
        },
        note: {
          tone: 'idea',
          title: 'Проверь вручную',
          text: 'Производная 2x² + 1 равна 4x. При x=3 получаем 12 — ровно то, что посчитал autograd.',
        },
      },
      {
        heading: 'Почему градиенты очищают',
        body: [
          'PyTorch не заменяет старый градиент новым, а прибавляет. Это удобно для продвинутых приёмов, но в обычном цикле обучения старые значения нужно стирать. Иначе модель слушается эхо предыдущих шагов.',
        ],
        code: {
          title: 'Два шага без очистки',
          language: 'python',
          code: `x = torch.tensor(3.0, requires_grad=True)

(2 * x ** 2).backward()
print(x.grad)  # 12

(2 * x ** 2).backward()
print(x.grad)  # 24 — градиенты сложились

x.grad.zero_()
print(x.grad)  # 0 — теперь можно считать заново`,
        },
        note: {
          tone: 'warning',
          title: 'В реальном обучении',
          text: 'Обычно пишут optimizer.zero_grad() перед backward(). Это очищает градиенты всех параметров, переданных оптимизатору.',
        },
      },
      {
        heading: 'Когда история операций не нужна',
        body: [
          'Во время проверки модели мы не обновляем веса. Значит, можно отключить построение графа: будет меньше расход памяти и быстрее расчёт. Для этого служит torch.no_grad() или torch.inference_mode().',
        ],
        code: {
          title: 'Прогноз без обучения',
          language: 'python',
          code: `x = torch.tensor(3.0, requires_grad=True)

with torch.no_grad():
    prediction = 2 * x ** 2

print(prediction.requires_grad)  # False
# prediction.backward() здесь не вызываем`,
        },
      },
    ],
    task: {
      title: 'Поймай производную',
      instructions: 'Для x = 2 вычисли y = x³ + 4x и найди градиент. Проверь результат формулой 3x² + 4.',
      hint: 'Не забудь requires_grad=True при создании x.',
      solution: `x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 4 * x
y.backward()
print(y.item())  # 16.0
print(x.grad)    # tensor(16.)`,
    },
    docs: [
      { label: 'A Gentle Introduction to torch.autograd', url: 'https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html' },
      { label: 'Autograd mechanics', url: 'https://docs.pytorch.org/docs/stable/notes/autograd.html' },
    ],
  },
  {
    slug: 'first-training',
    title: 'Первая модель учится правилу',
    eyebrow: 'Полный цикл за 25 строк',
    description: 'Модель сама откроет правило y = 3x + 1: предсказание, ошибка, backward и маленький шаг.',
    duration: 40,
    module: 1,
    outcomes: ['Собирать nn.Linear', 'Считать MSELoss', 'Повторять цикл обучения и проверять веса'],
    sections: [
      {
        heading: 'Дадим модели примеры, но не ответ',
        body: [
          'Мы знаем правило y = 3x + 1, а модель — нет. Она начнёт со случайных weight и bias. Каждый цикл будет немного приближать их к 3 и 1.',
          'Линейный слой nn.Linear(1, 1) означает: один признак входит, одно число выходит. Внутри живут два обучаемых параметра.',
        ],
        code: {
          title: 'Данные и модель',
          language: 'python',
          code: `import torch
from torch import nn

torch.manual_seed(42)
x = torch.linspace(0, 1, 20).reshape(-1, 1)
y = 3 * x + 1

model = nn.Linear(1, 1)
print(list(model.parameters()))`,
        },
      },
      {
        heading: 'Пять движений обучения',
        body: [
          'Оптимизатор SGD получает параметры и скорость обучения. MSELoss измеряет средний квадрат ошибки: большие промахи наказываются сильнее.',
          'Порядок важен: обнулить градиенты → сделать прогноз → посчитать ошибку → найти градиенты → обновить параметры. Этот порядок останется почти неизменным во всех проектах курса.',
        ],
        code: {
          title: 'train.py',
          language: 'python',
          code: `loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for step in range(101):
    optimizer.zero_grad()
    prediction = model(x)
    loss = loss_fn(prediction, y)
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print(f"{step=}: loss={loss.item():.6f}")

weight = model.weight.item()
bias = model.bias.item()
print(f"Найденное правило: y = {weight:.3f}x + {bias:.3f}")`,
        },
        note: {
          tone: 'idea',
          title: 'Как понять, что получилось',
          text: 'Loss должен заметно снижаться, а найденные weight и bias — приблизиться к 3 и 1. Это и есть обучение в миниатюре.',
        },
      },
      {
        heading: 'Прогноз — отдельный режим',
        body: ['После обучения отключаем градиенты. Метод item() достаёт обычное число Python из тензора с одним элементом.'],
        code: {
          title: 'Проверка нового значения',
          language: 'python',
          code: `with torch.no_grad():
    test_x = torch.tensor([[2.0]])
    test_y = model(test_x)

print(test_y.item())  # ожидаем примерно 7`,
        },
      },
    ],
    task: {
      title: 'Измени секретное правило',
      instructions: 'Пусть модель выучит y = -2x + 5. Измени только генерацию y, запусти обучение и сравни найденные параметры.',
      hint: 'Если обучение идёт медленно, увеличь число шагов до 201.',
      solution: `y = -2 * x + 5
# После обучения:
# model.weight ≈ -2, model.bias ≈ 5`,
    },
    docs: [
      { label: 'PyTorch: Optimization', url: 'https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html' },
      { label: 'Learning PyTorch with Examples', url: 'https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html' },
    ],
  },
]
