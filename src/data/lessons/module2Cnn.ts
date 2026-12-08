import type { Lesson } from '@/types/course'

export const module2CnnLessons: Lesson[] = [
  {
    slug: 'cnn-basics',
    title: 'CNN: маленькие окна на изображении',
    eyebrow: 'Conv2d, каналы и pooling',
    description: 'Поймём, как свёртка рассматривает соседние пиксели, зачем нужны каналы и как уменьшить карту признаков перед классификацией.',
    duration: 40,
    module: 2,
    outcomes: ['Читать форму NCHW', 'Проверять выход Conv2d и MaxPool2d', 'Собирать компактную CNN без угадывания размера Linear'],
    sections: [
      {
        heading: 'Свёртка ищет локальный узор',
        body: [
          'Linear сразу смешивает все пиксели, поэтому соседство пикселей почти исчезает. Conv2d движет по изображению маленькое окно — kernel — и на каждом участке ищет один обучаемый узор: край, угол или текстуру.',
          'На вход подаём батч NCHW: количество примеров, каналы, высоту и ширину. У чёрно-белого изображения один канал, у цветного обычно три. Каждый выходной канал Conv2d отвечает за свой обучаемый фильтр.',
        ],
        code: {
          title: 'cnn_shapes.py — полный пример',
          language: 'python',
          code: `import torch
from torch import nn

images = torch.randn(8, 1, 28, 28)  # NCHW
conv = nn.Conv2d(
    in_channels=1,
    out_channels=16,
    kernel_size=3,
    padding=1,
)
features = conv(images)
print(features.shape)  # [8, 16, 28, 28]

# Без padding при kernel_size=3 края уменьшатся на один пиксель:
no_padding = nn.Conv2d(1, 16, kernel_size=3)
print(no_padding(images).shape)  # [8, 16, 26, 26]`,
        },
        note: {
          tone: 'tip',
          title: 'Не заучивай формулу раньше времени',
          text: 'Сначала печатай shape. padding=1 при kernel=3 сохраняет высоту и ширину; без padding они уменьшаются на 2. Stride показывает шаг окна: stride=2 обычно уменьшает пространственный размер примерно вдвое.',
        },
      },
      {
        heading: 'Pooling уменьшает карту, а не число каналов',
        body: [
          'После ReLU признаки уже нелинейны. MaxPool2d(2) берёт максимум из окна 2×2 и уменьшает высоту и ширину вдвое. Так модель получает более компактное представление и становится менее чувствительной к маленькому сдвигу объекта.',
          'AdaptiveAvgPool2d(1) усредняет каждую карту до одного числа. Благодаря ему перед Linear не нужно вручную вычислять итоговые высоту и ширину.',
        ],
        code: {
          title: 'cnn_model.py — полный пример',
          language: 'python',
          code: `import torch
from torch import nn

class SmallCNN(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),       # 28×28 → 14×14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),          # [N, 32]
            nn.Linear(32, classes),
        )

    def forward(self, x):
        return self.net(x)

model = SmallCNN()
images = torch.randn(8, 1, 28, 28)
logits = model(images)
assert logits.shape == (8, 10)
print(logits.shape)`,
        },
      },
      {
        heading: 'Как перенести идею на звук и генерацию',
        body: [
          'В аудиопроекте спектрограмма становится одноканальной картинкой: вместо высоты у неё частоты, а вместо ширины — время. Поэтому та же CNN может классифицировать короткие команды.',
          'ConvTranspose2d в DCGAN выполняет обратную по форме операцию: увеличивает карту 7×7 до 14×14, а затем до 28×28. BatchNorm нормализует признаки в батче, поэтому на inference обязательно вызываем model.eval().',
        ],
        bullets: [
          'Conv2d: локальные узоры и обучаемые фильтры.',
          'ReLU: нелинейность после свёртки.',
          'MaxPool2d: уменьшение высоты и ширины.',
          'AdaptiveAvgPool2d(1): один признак на канал независимо от размера карты.',
          'BatchNorm: разное поведение в train() и eval(); не забывай переключать режим.',
        ],
        note: {
          tone: 'warning',
          title: 'Свёртка не понимает объект целиком автоматически',
          text: 'Первые слои видят маленькие участки. Более глубокие слои комбинируют их в крупные признаки. Если объект не помещается в контекст модели или аугментация вырезает важную часть, архитектура сама ошибку не исправит.',
        },
      },
    ],
    task: {
      title: 'Предскажи форму до запуска',
      instructions: 'Для входа [4, 3, 64, 64] примени Conv2d(3, 8, kernel_size=3, padding=1), MaxPool2d(2) и AdaptiveAvgPool2d(1). Запиши ожидаемые формы, затем проверь их кодом.',
      hint: 'Conv2d с padding=1 сохранит 64×64, MaxPool2d(2) уменьшит обе пространственные оси вдвое.',
      solution: `x = torch.randn(4, 3, 64, 64)
block = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1),  # [4, 8, 64, 64]
    nn.MaxPool2d(2),                # [4, 8, 32, 32]
    nn.AdaptiveAvgPool2d(1),        # [4, 8, 1, 1]
    nn.Flatten(),                   # [4, 8]
)
assert block(x).shape == (4, 8)`,
    },
    docs: [
      { label: 'PyTorch: Conv2d', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html' },
      { label: 'PyTorch: AdaptiveAvgPool2d', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html' },
      { label: 'Training a Classifier', url: 'https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html' },
    ],
  },
]
