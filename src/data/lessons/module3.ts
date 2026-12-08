import type { Lesson } from '@/types/course'

export const module3Lessons: Lesson[] = [
  {
    slug: 'text',
    title: 'Текст: из слов в числа',
    eyebrow: 'Токены, эмбеддинги и смысл',
    description: 'Построим маленький словарь, превратим предложение в тензоры и поймём, зачем словам координаты.',
    duration: 45,
    module: 3,
    outcomes: ['Разбивать текст на токены', 'Объяснять embedding', 'Собирать простой классификатор текста'],
    sections: [
      {
        heading: 'Модель читает не буквы, а номера токенов',
        body: [
          'Токен — кусочек текста: слово, часть слова или знак. Словарь ставит каждому токену номер. Неизвестный токен получает номер UNK, а PAD заполняет пустые места при выравнивании батча.',
          'Наш учебный словарь намеренно простой. Современные модели используют subword-токенизаторы, поэтому редкие слова можно собрать из частей.',
        ],
        code: {
          title: 'Мини-токенизатор',
          language: 'python',
          code: `import re
import torch

texts = ["курс понятный", "курс сложный", "очень понятный урок"]
vocab = {"PAD": 0, "UNK": 1}

for text in texts:
    for token in re.findall(r"\\w+", text.lower()):
        vocab.setdefault(token, len(vocab))

def encode(text):
    tokens = re.findall(r"\\w+", text.lower())
    return torch.tensor([vocab.get(t, vocab["UNK"]) for t in tokens])

ids = encode("очень понятный курс")
print(ids)
print(ids.shape)`,
        },
      },
      {
        heading: 'Эмбеддинг — адрес смысла',
        body: [
          'Номер токена сам по себе ничего не говорит: слово 7 не «больше» слова 2. Embedding заменяет номер обучаемым вектором. Во время обучения слова в похожих контекстах могут получить похожие координаты.',
          'EmbeddingBag удобен для первого классификатора: он превращает индексы в векторы и усредняет их. Получается один вектор всего предложения.',
        ],
        code: {
          title: 'Классификатор одного предложения',
          language: 'python',
          code: `from torch import nn

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, classes=2):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, 32, mode="mean")
        self.head = nn.Linear(32, classes)

    def forward(self, token_ids):
        features = self.embedding(token_ids)
        return self.head(features)

model = TextClassifier(len(vocab))
logits = model(ids)
print(logits.shape)  # [1, 2]`,
        },
        note: {
          tone: 'idea',
          title: 'Ограничение модели',
          text: 'Усреднение не различает порядок слов. Для фраз «кот увидел собаку» и «собака увидел кота» признаки будут одинаковыми. Порядок учитывают RNN и Transformer.',
        },
      },
      {
        heading: 'Что добавляет Transformer',
        body: [
          'Transformer смотрит на связи токенов через attention: при обработке слова «он» модель может обратить внимание на имя человека раньше в тексте. Это не человеческое понимание, а обучаемое взвешивание контекста.',
          'В проекте с отзывами мы не будем строить Transformer вручную. Возьмём предобученный и дообучим на своих метках — так меньше данных и быстрее результат.',
        ],
        bullets: ['Классификация — один ярлык на текст.', 'Named Entity Recognition — ярлык на каждый токен.', 'Генерация — вероятность следующего токена.', 'Поиск по смыслу — вектор всего фрагмента.'],
      },
    ],
    task: {
      title: 'Поймай неизвестное слово',
      instructions: 'Закодируй фразу «понятный PyTorch». Добавь PyTorch в словарь и сравни результаты до и после.',
      hint: 'До добавления слова encode вернёт номер UNK, то есть 1.',
      solution: `before = encode("понятный PyTorch")
vocab["pytorch"] = len(vocab)
after = encode("понятный PyTorch")
print(before, after)`,
    },
    docs: [
      { label: 'Hugging Face: Tokenizers', url: 'https://huggingface.co/docs/tokenizers/index' },
      { label: 'Hugging Face: NLP Course', url: 'https://huggingface.co/learn/nlp-course/chapter1/1' },
    ],
  },
  {
    slug: 'audio',
    title: 'Звук: слушаем глазами',
    eyebrow: 'Волна, спектрограмма и классификация',
    description: 'Превратим аудио в тензор, увидим частоты на спектрограмме и подготовим вход для модели.',
    duration: 45,
    module: 3,
    outcomes: ['Читать waveform и sample rate', 'Выравнивать длительность', 'Строить лог-мел-спектрограмму'],
    sections: [
      {
        heading: 'Аудио — очень длинная последовательность измерений',
        body: [
          'Микрофон много раз в секунду измеряет давление воздуха. sample_rate=16000 означает 16 000 значений в секунду. waveform обычно имеет форму [каналы, время].',
          'Модели удобнее получать одинаковое число значений. Поэтому обрезаем длинную запись или дополняем короткую нулями. Стерео можно усреднить до моно.',
        ],
        code: {
          title: 'Одна секунда моно',
          language: 'python',
          code: `import torch
import torchaudio

waveform, sample_rate = torchaudio.load("sound.wav")
waveform = waveform.mean(dim=0)  # [время]

target_length = sample_rate
if waveform.numel() > target_length:
    waveform = waveform[:target_length]
else:
    waveform = torch.nn.functional.pad(
        waveform, (0, target_length - waveform.numel())
    )

print(waveform.shape)  # [sample_rate]`,
        },
        note: {
          tone: 'tip',
          title: 'Разные sample rate',
          text: 'Если записи имеют разную частоту дискретизации, приведи их к одной через torchaudio.transforms.Resample до вычисления спектрограммы.',
        },
      },
      {
        heading: 'Спектрограмма показывает, какие частоты звучат',
        body: [
          'Длинную волну делят на короткие окна. Для каждого окна измеряют силу частот: получается «картинка звука». Мел-шкала ближе к человеческому слуху, а логарифм сжимает слишком большой диапазон громкости.',
          'После этого звуковую классификацию можно строить почти как классификацию изображений.',
        ],
        code: {
          title: 'Волна → мел-спектрограмма',
          language: 'python',
          code: `mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_fft=1024,
    hop_length=256,
    n_mels=64,
)

spectrogram = mel(waveform)
log_spectrogram = torch.log(spectrogram + 1e-6)
print(log_spectrogram.shape)  # [64, число окон]`,
        },
        note: {
          tone: 'warning',
          title: 'Логарифм нуля',
          text: 'Маленькое 1e-6 защищает log от нулевых значений. Без него можно получить -inf и испортить обучение.',
        },
      },
      {
        heading: 'Не потеряй смысл при аугментации',
        body: ['Шум и небольшое изменение громкости обычно помогают. Но случайная обрезка может удалить само слово, а сильное изменение скорости — сделать команду неузнаваемой.'],
        bullets: ['Нормализуй громкость и проверяй тишину.', 'Следи, чтобы один и тот же говорящий не оказался одновременно в train и test, если проверяешь общность.', 'Перед обучением нарисуй несколько спектрограмм и прослушай исходники.', 'Храни параметры n_fft, hop_length и n_mels вместе с моделью.'],
      },
    ],
    task: {
      title: 'Измерь запись',
      instructions: 'Загрузи любой WAV, выведи длительность в секундах, число каналов и форму спектрограммы. Затем приведи запись к одной секунде.',
      hint: 'Длительность до преобразования в моно: waveform.shape[1] / sample_rate.',
      solution: `waveform, sr = torchaudio.load("sound.wav")
print("Длительность:", waveform.shape[1] / sr)
print("Каналы:", waveform.shape[0])

mono = waveform.mean(dim=0)
if mono.numel() > sr:
    mono = mono[:sr]
else:
    mono = torch.nn.functional.pad(mono, (0, sr - mono.numel()))

mel = torchaudio.transforms.MelSpectrogram(sr, n_mels=64)
print("Спектрограмма:", mel(mono).shape)
assert mono.shape[0] == sr`,
    },
    docs: [
      { label: 'Torchaudio documentation', url: 'https://docs.pytorch.org/audio/stable/index.html' },
      { label: 'Hugging Face: Audio Course', url: 'https://huggingface.co/learn/audio-course/chapter1/1' },
    ],
  },
  {
    slug: 'video',
    title: 'Видео: время становится измерением',
    eyebrow: 'Кадры, клипы и 3D-свёртки',
    description: 'Соберём короткий клип из кадров и получим предсказание действия предобученной моделью.',
    duration: 40,
    module: 3,
    outcomes: ['Читать видео как TCHW', 'Объяснять разницу 2D и 3D CNN', 'Запускать предобученный R3D-18'],
    sections: [
      {
        heading: 'Видео — не просто папка картинок',
        body: [
          'У видео есть порядок кадров. Если перемешать их, действие может исчезнуть. TorchCodec с dimension_order="NCHW" возвращает форму TCHW: время, каналы, высота, ширина. Пакет torchvision.io.read_video здесь не используем: он удалён из новых версий Torchvision.',
          'Модель обычно получает не весь фильм, а короткий клип. Например, 16 или 32 кадра. Между клипами делают равномерные шаги, чтобы охватить ролик.',
        ],
        code: {
          title: 'Читаем 32 равномерно выбранных кадра',
          language: 'python',
          code: `import torch
from torchcodec.decoders import VideoDecoder

# FFmpeg нужен TorchCodec для декодирования видео.
decoder = VideoDecoder("action.mp4", dimension_order="NCHW")
frame_count = decoder.metadata.num_frames
if not frame_count:
    raise ValueError("Видео не содержит кадров")

indices = torch.linspace(0, frame_count - 1, 32).long().tolist()
clip = decoder.get_frames_at(indices).data

print(clip.shape)  # [32, C, H, W], то есть TCHW
print(decoder.metadata.average_fps)`,
        },
        note: {
          tone: 'warning',
          title: 'Не разделяй кадры одного ролика',
          text: 'Если кадры одного видео попадут и в train, и в test, проверка будет слишком оптимистичной. Разделяй целые видео.',
        },
      },
      {
        heading: '3D-свёртка ищет движение',
        body: [
          '2D-свёртка ходит по высоте и ширине. 3D-свёртка добавляет ось времени: она может заметить, что контур не просто есть, а движется определённым образом.',
          'Предобученный R3D-18 знает действия из Kinetics-400. Его собственные weights.transforms() применяют нужный ресайз и нормализацию — самому их выдумывать не надо.',
        ],
        code: {
          title: 'Готовый распознаватель действий',
          language: 'python',
          code: `from torchvision.models.video import r3d_18, R3D_18_Weights

weights = R3D_18_Weights.DEFAULT
model = r3d_18(weights=weights).eval()
preprocess = weights.transforms()

batch = preprocess(clip).unsqueeze(0)
with torch.inference_mode():
    probabilities = model(batch).softmax(dim=1)[0]

index = probabilities.argmax().item()
label = weights.meta["categories"][index]
print(label, probabilities[index].item())`,
        },
      },
      {
        heading: 'Память заканчивается быстрее, чем кажется',
        body: ['Видео умножает размер изображения на число кадров. Поэтому начинаем с маленького клипа, batch_size=1 или 2 и невысокого разрешения.'],
        bullets: ['Декодируй только нужный фрагмент, если ролик длинный.', 'Используй одинаковый способ выбора кадров при обучении и проверке.', 'Сохраняй fps: одинаковые 16 кадров при 10 и 30 fps покрывают разное время.', 'Для интерфейса ограничивай размер и длительность загружаемого файла.'],
      },
    ],
    task: {
      title: 'Сравни два клипа',
      instructions: 'Возьми начало и середину одного видео, получи top-3 действия для каждого и сравни результаты.',
      hint: 'torch.topk(probabilities, 3) вернёт значения и индексы.',
      solution: `values, indices = torch.topk(probabilities, 3)
for value, index in zip(values, indices):
    print(weights.meta["categories"][index], value.item())`,
    },
    docs: [
      { label: 'TorchCodec VideoDecoder', url: 'https://docs.pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoDecoder.html' },
      { label: 'Torchvision video models', url: 'https://docs.pytorch.org/vision/main/models.html' },
      { label: 'Hugging Face: Video classification', url: 'https://huggingface.co/docs/transformers/tasks/video_classification' },
    ],
  },
  {
    slug: 'generative',
    title: 'Генеративная сеть: учимся создавать',
    eyebrow: 'Шум → генератор → новая цифра',
    description: 'Разберём игру генератора и дискриминатора и соберём компактный DCGAN для MNIST.',
    duration: 55,
    module: 3,
    outcomes: ['Объяснять роли G и D', 'Разделять два шага обучения', 'Сохранять сетку сгенерированных примеров'],
    sections: [
      {
        heading: 'Два игрока с разными целями',
        body: [
          'Генератор G получает случайный шум и рисует пример. Дискриминатор D получает изображение и оценивает, настоящее оно или сгенерированное. G учится обманывать D, а D — не поддаваться.',
          'Это не одна модель с одним циклом. Нужны два оптимизатора и аккуратное чередование шагов.',
        ],
        code: {
          title: 'Генератор MNIST',
          language: 'python',
          code: `import torch
from torch import nn

LATENT = 100

generator = nn.Sequential(
    nn.Linear(LATENT, 256 * 7 * 7),
    nn.ReLU(),
    nn.Unflatten(1, (256, 7, 7)),
    nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 7 → 14
    nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.ConvTranspose2d(128, 1, 4, 2, 1),    # 14 → 28
    nn.Tanh(),
)

z = torch.randn(16, LATENT)
print(generator(z).shape)  # [16, 1, 28, 28]`,
        },
        note: {
          tone: 'tip',
          title: 'Почему Tanh',
          text: 'Выход Tanh лежит в [-1, 1], поэтому обучающие MNIST-изображения нормализуем в тот же диапазон.',
        },
      },
      {
        heading: 'Сначала учим D, затем G',
        body: [
          'На шаге D отсоединяем fake.detach(), чтобы градиенты не ушли в генератор. На шаге G detach не используем: сигнал должен пройти через D обратно к генератору.',
          'Для BCEWithLogitsLoss дискриминатор возвращает один логит на изображение. Настоящим примерам ставим метку 1, сгенерированным — 0. Генератор хочет, чтобы его примеры получили метку 1.',
        ],
        code: {
          title: 'Схема двух шагов',
          language: 'python',
          code: `# 1. Дискриминатор
opt_d.zero_grad()
real_loss = loss_fn(discriminator(real), torch.ones(len(real), 1))
fake = generator(torch.randn(len(real), LATENT))
fake_loss = loss_fn(discriminator(fake.detach()), torch.zeros(len(real), 1))
(real_loss + fake_loss).backward()
opt_d.step()

# 2. Генератор
opt_g.zero_grad()
generator_loss = loss_fn(discriminator(fake), torch.ones(len(real), 1))
generator_loss.backward()
opt_g.step()`,
        },
        note: {
          tone: 'warning',
          title: 'Один и тот же fake',
          text: 'В этом компактном примере fake создан один раз до обоих шагов. Главное — не делать detach на шаге генератора.',
        },
      },
      {
        heading: 'Как оценивать генератор',
        body: ['Одна цифра loss не показывает красоту и разнообразие. Сохраняй сетку изображений из одного и того же фиксированного шума после эпох: так видно развитие, а не случайную удачу.'],
        code: {
          title: 'Сетка результатов',
          language: 'python',
          code: `from torchvision.utils import save_image

fixed_noise = torch.randn(64, LATENT)
generator.eval()
with torch.inference_mode():
    samples = generator(fixed_noise).cpu()

save_image(samples, "artifacts/samples.png", normalize=True, nrow=8)
generator.train()`,
        },
        bullets: ['Mode collapse: генератор повторяет почти одну картинку.', 'D слишком силён: генератор не получает полезный сигнал.', 'Шум на картинках: проверь нормализацию и архитектуру.', 'Начни с MNIST: лица и большие изображения потребуют гораздо больше ресурсов.'],
      },
    ],
    task: {
      title: 'Найди правильный путь градиента',
      instructions: 'Объясни словами, почему fake.detach() нужен при обучении D и вреден при обучении G. Затем закомментируй detach на шаге D и посмотри, какие параметры получат градиенты.',
      hint: 'Detach отрезает историю операций между fake и генератором.',
      solution: `# На шаге D меняем только D, поэтому путь к G отрезаем.
# На шаге G параметры D заморожены целью, но градиент
# должен пройти через D к G — поэтому detach не нужен.`,
    },
    docs: [
      { label: 'Официальный DCGAN Tutorial', url: 'https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html' },
      { label: 'Hugging Face: Diffusion Course', url: 'https://huggingface.co/learn/diffusion-course/unit0/1' },
    ],
  },
]
