import type { Lesson } from '@/types/course'

export const module2Lessons: Lesson[] = [
  {
    slug: 'nn-module',
    title: 'Собираем модель как конструктор',
    eyebrow: 'nn.Module и логиты',
    description: 'Разберём слои, forward, параметры и почему перед CrossEntropyLoss не нужен softmax.',
    duration: 35,
    module: 2,
    outcomes: ['Описывать архитектуру классом', 'Проверять размеры между слоями', 'Получать класс из логитов'],
    sections: [
      {
        heading: 'Два места: что есть и как работает',
        body: [
          'В __init__ перечисляем детали модели. В forward описываем маршрут данных через эти детали. PyTorch вызывает forward автоматически, когда пишешь model(x).',
          'Flatten превращает картинку в длинный вектор. Linear смешивает признаки. ReLU оставляет положительные значения и обнуляет отрицательные, добавляя модели гибкость.',
        ],
        code: {
          title: 'Маленький классификатор FashionMNIST',
          language: 'python',
          code: `import torch
from torch import nn

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.network(x)

model = Classifier()
x = torch.rand(8, 1, 28, 28)  # 8 картинок
logits = model(x)
print(logits.shape)  # [8, 10]`,
        },
        note: {
          tone: 'tip',
          title: 'Как читать [8, 10]',
          text: 'Для каждой из восьми картинок модель выдала десять оценок — по одной на класс. Это ещё не вероятности.',
        },
      },
      {
        heading: 'Логиты, вероятности и ответ',
        body: [
          'Логиты могут быть любыми числами. CrossEntropyLoss сама применяет нужное преобразование внутри, поэтому softmax в конце модели не добавляем.',
          'Для отображения ответа можно превратить логиты в вероятности. Для выбора класса достаточно argmax: он возвращает позицию наибольшего числа.',
        ],
        code: {
          title: 'Обучение и предсказание',
          language: 'python',
          code: `labels = torch.randint(0, 10, (8,))
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, labels)  # softmax уже внутри

with torch.no_grad():
    probabilities = torch.softmax(logits, dim=1)
    predicted_classes = probabilities.argmax(dim=1)

print(predicted_classes.shape)  # [8]`,
        },
        note: {
          tone: 'warning',
          title: 'Не двойной softmax',
          text: 'Модель возвращает сырые logits во время обучения. Softmax применяй только для отображения вероятностей после обучения.',
        },
      },
      {
        heading: 'Проверяем модель до дорогого обучения',
        body: ['Один случайный батч — дымовой тест. Он быстро ловит несовпадение размеров и типов. Ещё полезно посчитать параметры: огромная модель на маленьком датасете часто только запоминает примеры.'],
        code: {
          title: 'Диагностика',
          language: 'python',
          code: `print(model)
parameter_count = sum(p.numel() for p in model.parameters())
print(f"Параметров: {parameter_count:,}")

for name, layer in model.network.named_children():
    x = layer(x)
    print(name, x.shape)`,
        },
      },
    ],
    task: {
      title: 'Добавь скрытый слой',
      instructions: 'Сделай сеть 784 → 256 → 64 → 10 с ReLU после первых двух Linear. Проверь форму выхода на батче из четырёх картинок.',
      hint: 'Каждый следующий in_features должен совпадать с out_features предыдущего слоя.',
      solution: `self.network = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 256), nn.ReLU(),
    nn.Linear(256, 64), nn.ReLU(),
    nn.Linear(64, 10),
)`,
    },
    docs: [
      { label: 'Build the Neural Network', url: 'https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html' },
      { label: 'Neural Networks', url: 'https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html' },
    ],
  },
  {
    slug: 'datasets',
    title: 'Данные приходят батчами',
    eyebrow: 'Dataset, DataLoader и transforms',
    description: 'Отделим хранение примеров от их упаковки и соберём надёжный конвейер данных.',
    duration: 40,
    module: 2,
    outcomes: ['Загружать FashionMNIST', 'Объяснять батч и shuffle', 'Создавать собственный Dataset'],
    sections: [
      {
        heading: 'Dataset знает примеры, DataLoader подаёт их',
        body: [
          'Dataset отвечает на два вопроса: сколько всего примеров и как получить один. DataLoader собирает примеры в батчи, перемешивает и при необходимости загружает параллельно.',
          'ToTensor превращает изображение в тензор и масштабирует значения пикселей в диапазон [0, 1].',
        ],
        code: {
          title: 'Готовый датасет',
          language: 'python',
          code: `from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=transform
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

images, labels = next(iter(train_loader))
print(images.shape)  # [64, 1, 28, 28]
print(labels.shape)  # [64]`,
        },
      },
      {
        heading: 'Собственный Dataset — три метода',
        body: [
          'Для своих файлов не нужна новая магия. Список путей и меток уже можно превратить в Dataset. В __getitem__ загружаем один пример, применяем преобразования и возвращаем вход с правильным ответом.',
        ],
        code: {
          title: 'Датасет из списка файлов',
          language: 'python',
          code: `from PIL import Image
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples  # [(path, label), ...]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label`,
        },
        note: {
          tone: 'idea',
          title: 'Почему читаем внутри __getitem__',
          text: 'Так не приходится держать все изображения в памяти одновременно. Загружается только нужный батч.',
        },
      },
      {
        heading: 'Аугментации — только для обучения',
        body: [
          'Случайный поворот или отражение создаёт вариации знакомой картинки и помогает модели не зубрить. На проверке данные должны быть стабильными, поэтому там случайность отключаем.',
        ],
        code: {
          title: 'Разные преобразования',
          language: 'python',
          code: `train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

test_transform = transforms.ToTensor()`,
        },
        note: {
          tone: 'warning',
          title: 'Аугментация должна сохранять смысл',
          text: 'Горизонтальное отражение кота оставляет котом, но переворачивает дорожный знак и меняет рукописные символы. Смотри на примеры глазами.',
        },
      },
    ],
    task: {
      title: 'Познакомься с одним батчем',
      instructions: 'Загрузи FashionMNIST, возьми первый батч и выведи диапазон значений изображений, форму меток и названия трёх первых классов.',
      hint: 'У датасета есть .classes, у тензора — .min() и .max().',
      solution: `images, labels = next(iter(train_loader))
print(images.min().item(), images.max().item())
print(labels[:3])
print([train_data.classes[i] for i in labels[:3]])`,
    },
    docs: [
      { label: 'Datasets & DataLoaders', url: 'https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html' },
      { label: 'Torchvision transforms', url: 'https://docs.pytorch.org/vision/main/transforms.html' },
    ],
  },
  {
    slug: 'validation',
    title: 'Не верим модели на слово',
    eyebrow: 'Train, validation, test и метрики',
    description: 'Разделим данные, посчитаем accuracy и поймём разницу между обучением и запоминанием.',
    duration: 45,
    module: 2,
    outcomes: ['Разделять датасет без утечки', 'Писать проверку без градиентов', 'Читать train и validation кривые'],
    sections: [
      {
        heading: 'Три набора — три разных вопроса',
        body: [
          'Train: «чему учиться?». Validation: «какие настройки выбрать?». Test: «насколько хороша готовая модель?». Тестовый набор открываем в самом конце, иначе ответы незаметно влияют на наши решения.',
        ],
        code: {
          title: 'Отделяем validation от train',
          language: 'python',
          code: `import torch
from torch.utils.data import random_split, DataLoader

generator = torch.Generator().manual_seed(42)
train_set, val_set = random_split(
    train_data, [50_000, 10_000], generator=generator
)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256)`,
        },
        note: {
          tone: 'warning',
          title: 'Утечка данных',
          text: 'Не допускай одинаковых или почти одинаковых примеров в train и test. Для видео разделяй по роликам, а не отдельным кадрам.',
        },
      },
      {
        heading: 'Функции train и eval',
        body: [
          'model.train() включает обучающее поведение слоёв, model.eval() — проверочное. Градиенты на validation не нужны. Accuracy — доля правильных ответов, а loss показывает качество более плавно.',
        ],
        code: {
          title: 'Один проход проверки',
          language: 'python',
          code: `def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total

# val_loss, val_accuracy = evaluate(model, val_loader, loss_fn, device)`,
        },
      },
      {
        heading: 'Читаем историю обучения',
        body: ['Сохраняй train_loss и val_loss после каждой эпохи. Одно число accuracy не рассказывает историю, а две кривые показывают типичные сценарии.'],
        bullets: ['Обе ошибки снижаются — обучение идёт нормально.', 'Train падает, validation растёт — переобучение.', 'Обе ошибки высокие и почти неподвижные — недообучение, ошибка в данных или слишком маленький шаг.', 'Loss стал NaN — проверь learning rate, входные значения и деление на ноль.'],
        code: {
          title: 'Журнал эпох',
          language: 'python',
          code: `history = {"train_loss": [], "val_loss": [], "val_accuracy": []}

# После каждой эпохи:
history["train_loss"].append(train_loss)
history["val_loss"].append(val_loss)
history["val_accuracy"].append(val_accuracy)
print(f"epoch={epoch}: train={train_loss:.4f}, val={val_loss:.4f}")`,
        },
      },
    ],
    task: {
      title: 'Поймай переобучение',
      instructions: 'Обучи модель на 1000 примерах 15 эпох, сохрани train и validation loss. Найди эпоху, после которой проверка перестала улучшаться.',
      hint: 'Для маленького train можно создать Subset(train_data, range(1000)).',
      solution: `best_epoch = min(
    range(len(history["val_loss"])),
    key=lambda i: history["val_loss"][i]
)
print("Лучшая эпоха:", best_epoch + 1)`,
    },
    docs: [
      { label: 'Optimization Loop', url: 'https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html' },
      { label: 'Training a Classifier', url: 'https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html' },
    ],
  },
  {
    slug: 'save-debug',
    title: 'Сохраняем результат и чиним обучение',
    eyebrow: 'state_dict, чекпоинты и спокойная диагностика',
    description: 'Сохраним не только веса, но и всё нужное для повторения, а ошибки разложим по понятным симптомам.',
    duration: 35,
    module: 2,
    outcomes: ['Сохранять и загружать state_dict', 'Возобновлять обучение', 'Проверять модель на одном батче'],
    sections: [
      {
        heading: 'Веса отдельно, архитектура отдельно',
        body: [
          'state_dict — словарь обученных параметров. При загрузке сначала создаём модель той же архитектуры, затем переносим веса и переводим в eval для прогноза.',
          'map_location="cpu" помогает открыть модель на компьютере без того ускорителя, где она обучалась.',
        ],
        code: {
          title: 'Сохранение и загрузка',
          language: 'python',
          code: `import torch

torch.save(model.state_dict(), "artifacts/model.pt")

restored = Classifier()
state = torch.load("artifacts/model.pt", map_location="cpu", weights_only=True)
restored.load_state_dict(state)
restored.eval()`,
        },
        note: {
          tone: 'warning',
          title: 'Не публикуй неизвестные .pt',
          text: 'Файлы весов могут использовать небезопасную сериализацию. Загружай только доверенные источники и применяй weights_only=True, когда нужны только тензоры.',
        },
      },
      {
        heading: 'Чекпоинт позволяет продолжить путь',
        body: ['Если хочешь продолжить обучение, одних весов мало: нужны состояние оптимизатора, номер эпохи и лучшие метрики. Названия классов тоже сохраняем отдельно — без них число 3 не скажет, какой это предмет.'],
        code: {
          title: 'Полный чекпоинт',
          language: 'python',
          code: `checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "epoch": epoch,
    "classes": train_data.classes,
    "best_val_loss": best_val_loss,
}
torch.save(checkpoint, "artifacts/checkpoint.pt")

# В новом процессе сначала загружаем файл:
loaded = torch.load("artifacts/checkpoint.pt", map_location="cpu", weights_only=True)
model.load_state_dict(loaded["model"])
optimizer.load_state_dict(loaded["optimizer"])
start_epoch = loaded["epoch"] + 1`,
        },
      },
      {
        heading: 'Диагностика от простого к сложному',
        body: ['Не меняй пять настроек одновременно. Сначала проверь один батч и попробуй почти идеально выучить его. Если даже это не выходит, проблема в коде, данных или связи слоёв, а не в размере датасета.'],
        bullets: ['Неправильная форма — печатай shape на каждой границе.', 'Loss не меняется — проверь lr, requires_grad, optimizer.step() и правильные метки.', 'Loss = NaN — уменьши lr и проверь входные данные.', 'Модель отлична на train, плоха на val — добавь данные, аугментации или уменьши модель.', 'Всё медленно — проверь, что модель и каждый батч находятся на одном device.'],
        code: {
          title: 'Мини-тест: переобучить один батч',
          language: 'python',
          code: `images, labels = next(iter(train_loader))
model.train()
for step in range(100):
    optimizer.zero_grad()
    loss = loss_fn(model(images), labels)
    loss.backward()
    optimizer.step()
print(loss.item())  # должно стать очень маленьким`,
        },
      },
    ],
    task: {
      title: 'Собери восстанавливаемый чекпоинт',
      instructions: 'Сохрани модель, оптимизатор и эпоху. Создай модель заново, загрузи чекпоинт и убедись, что прогноз одного батча совпадает.',
      hint: 'Сравнить два тензора можно torch.allclose(a, b). Перед прогнозом обе модели переведи в eval().',
      solution: `checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "epoch": epoch,
}
torch.save(checkpoint, "artifacts/checkpoint.pt")

restored = Classifier()
restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
loaded = torch.load("artifacts/checkpoint.pt", map_location="cpu", weights_only=True)
restored.load_state_dict(loaded["model"])
restored_optimizer.load_state_dict(loaded["optimizer"])
start_epoch = loaded["epoch"] + 1

restored.eval()
model.eval()
with torch.inference_mode():
    same = torch.allclose(model(images), restored(images))
print(same)  # True
print("Следующая эпоха:", start_epoch)`,
    },
    docs: [
      { label: 'Save and Load the Model', url: 'https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html' },
      { label: 'torch.load: безопасность и weights_only', url: 'https://docs.pytorch.org/docs/stable/generated/torch.load.html' },
    ],
  },
]
