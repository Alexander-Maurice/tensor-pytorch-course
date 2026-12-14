import { defineExpandedLessons } from './defineExpanded'

export const trainingExpanded = defineExpandedLessons([
  {
    slug: 'regularization', title: 'Как не дать модели зазубрить', eyebrow: 'Dropout, augmentation, weight decay и early stopping',
    description: 'Сравним четыре способа улучшить обобщение и поймём, почему каждый выбирают по validation, а не по train loss.', duration: 45, module: 3,
    outcomes: ['Читать разрыв train/validation', 'Применять Dropout и weight decay', 'Использовать augmentation только на train'],
    guide: {
      problem: 'Модель может идеально запомнить обучающие примеры и плохо работать на новых. Нужно ограничить зубрёжку и выбрать момент остановки по независимым данным.',
      analogy: 'Хороший ученик решает новые задачи, а не пересказывает ответы из тетради. Аугментации меняют задачи, Dropout мешает полагаться на одну подсказку.',
      connection: 'Цикл и чекпоинты уже умеют сохранять лучший результат. Теперь сделаем само сравнение осмысленным; далее метрики покажут, где именно ошибается модель.',
      result: 'У тебя будет экспериментальный план: baseline, одно изменение, одинаковый split и выбор по validation.',
      practiceCheck: 'Dropout выключен в eval, augmentation отсутствует в validation, ранняя остановка возвращает лучший чекпоинт, а не последний.',
    },
    sections: [
      {
        heading: 'Сначала диагноз: недообучение или переобучение',
        body: ['Если train и validation ошибки обе большие, модели не хватает способности или обучения. Если train ошибка падает, а validation растёт, начинается переобучение.', 'Не добавляй все приёмы сразу: иначе невозможно узнать, что помогло. Сохрани baseline и меняй один фактор за эксперимент.'],
        code: { title: 'Журнал эксперимента', language: 'python', code: `history = [
    {"epoch": 1, "train_loss": 0.70, "val_loss": 0.72},
    {"epoch": 2, "train_loss": 0.45, "val_loss": 0.50},
    {"epoch": 3, "train_loss": 0.25, "val_loss": 0.61},
]
best = min(history, key=lambda row: row["val_loss"])
print("Лучшая эпоха:", best["epoch"])  # 2` },
        guide: {
          why: 'Форма кривых подсказывает следующий эксперимент. Здесь третья эпоха улучшает train, но ухудшает validation — типичный сигнал зубрёжки.',
          steps: ['history хранит пару метрик для каждой эпохи, а не только train loss.', 'Сравнение второй и третьей строк показывает растущий разрыв.', 'min по val_loss выбирает вторую эпоху.', 'В реальном цикле лучший state_dict сохраняется сразу, потому что старые веса перезаписываются следующими шагами.'],
          expected: 'Печатается эпоха 2. Для реальных данных выбор метрики может быть val loss, F1 или другой заранее заданный критерий.',
          fix: 'Если validation сильно скачет, проверь маленький размер набора, shuffle и дисбаланс. Не выбирай эпоху по test и не сравнивай эксперименты на разных разбиениях.',
        },
      },
      {
        heading: 'Dropout и weight decay действуют по-разному',
        body: ['Dropout во время train случайно обнуляет часть активаций, мешая сети полагаться на один путь. В eval он автоматически выключается при model.eval().', 'Weight decay в оптимизаторе штрафует слишком большие веса через обновление. Это гиперпараметр, а не гарантия улучшения: сравни его с нулевым baseline.'],
        code: { title: 'Модель и оптимизатор', language: 'python', code: `import torch
from torch import nn

model = nn.Sequential(
    nn.Linear(64, 64), nn.ReLU(), nn.Dropout(p=0.2), nn.Linear(64, 3)
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
x = torch.randn(8, 64)

model.train()
train_output = model(x)
model.eval()
eval_output_1 = model(x)
eval_output_2 = model(x)
assert torch.equal(eval_output_1, eval_output_2)` },
        guide: {
          why: 'Dropout влияет на маршрут активаций, weight decay — на обновление параметров. Проверка eval показывает, почему режим модели важен для повторяемого инференса.',
          steps: ['Dropout(p=0.2) обнуляет примерно пятую часть промежуточных активаций в train.', 'AdamW получает weight_decay отдельно от learning rate.', 'model.train включает случайность Dropout; два train-прохода обычно различаются.', 'model.eval отключает Dropout, поэтому два прогноза на одном x совпадают.'],
          expected: 'assert проходит; train_output имеет форму [8,3], как и eval-выходы. При одних весах train и eval значения могут отличаться.',
          fix: 'Если повторный inference меняется, проверь eval и случайные операции вне Dropout. Не вызывай dropout вручную на validation: оценка должна быть стабильной.',
        },
      },
      {
        heading: 'Аугментация и ранняя остановка защищают по-разному',
        body: ['Аугментация создаёт правдоподобные варианты train-объектов: поворот, кроп или шум. Она не должна менять смысл метки. Например, горизонтальный поворот цифры 6 может сделать её другим классом.', 'Early stopping прекращает обучение после заданного числа эпох без улучшения validation и восстанавливает лучший чекпоинт. Он не заменяет регуляризацию, а ограничивает лишние эпохи.'],
        code: { title: 'Счётчик терпения', language: 'python', code: `best_loss = float("inf")
patience = 3
wait = 0
best_state = None

# Внутри цикла после evaluate:
# if val_loss < best_loss:
#     best_loss = val_loss
#     best_state = {k: v.detach().cpu().clone()
#                   for k, v in model.state_dict().items()}
#     wait = 0
# else:
#     wait += 1
#     if wait >= patience:
#         break

# После цикла: model.load_state_dict(best_state)` },
        guide: {
          why: 'Patience позволяет пережить случайные колебания, но не ждать бесконечно. Копия тензоров нужна, чтобы best_state не менялся вместе с моделью.',
          steps: ['best_loss хранит лучший результат, wait — число эпох без улучшения.', 'При улучшении state_dict клонируется на CPU и счётчик сбрасывается.', 'Иначе wait растёт; при достижении patience цикл останавливается.', 'После остановки лучшие веса загружаются обратно перед test или экспортом.'],
          expected: 'После трёх подряд неудачных эпох обучение прекращается, а модель содержит параметры лучшей, не последней эпохи.',
          fix: 'Если best_state None, первичная метрика не была конечной или код загрузки выполнен до первой итерации. Если лучший файл оказался последним, проверь clone и условие строгого улучшения.',
        },
      },
    ],
    task: { title: 'Честный эксперимент', instructions: 'Составь четыре запуска: baseline, только Dropout, только weight decay и оба вместе. Запиши, какой split и метрику используешь.', hint: 'Меняется один компонент за раз, validation остаётся неизменным.', solution: `experiments = [\n    {"name": "baseline", "dropout": 0.0, "weight_decay": 0.0},\n    {"name": "dropout", "dropout": 0.2, "weight_decay": 0.0},\n    {"name": "decay", "dropout": 0.0, "weight_decay": 1e-4},\n    {"name": "both", "dropout": 0.2, "weight_decay": 1e-4},\n]` },
    docs: [{ label: 'Dropout', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html' }, { label: 'AdamW', url: 'https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html' }],
  },
  {
    slug: 'metrics', title: 'Метрики: где именно ошиблась модель', eyebrow: 'Precision, recall, F1 и дисбаланс',
    description: 'Разберём матрицу ошибок и поймём, почему accuracy 95% может быть бесполезной при редком важном классе.', duration: 50, module: 3,
    outcomes: ['Считать TP, FP, FN и TN', 'Выбирать precision или recall по цене ошибки', 'Оценивать дисбаланс и порог'],
    guide: {
      problem: 'Одна средняя цифра скрывает типы ошибок. Для редкого класса модель может всегда отвечать «нет» и иметь высокую accuracy, не решая задачу.',
      analogy: 'Сигнализация, которая никогда не звонит, тиха и почти всегда «права», но пропускает каждое происшествие. Recall спрашивает, сколько происшествий она нашла.',
      connection: 'Мы научились выбирать модель по validation. Теперь выберем метрику по смыслу ошибки; в сегментации появится похожая Dice для областей.',
      result: 'Ты построишь confusion matrix, посчитаешь precision/recall/F1 и сравнишь accuracy с baseline мажоритарного класса.',
      practiceCheck: 'Для примера урока TP=2, FP=1, FN=1; precision=2/3, recall=2/3, F1=2/3, а accuracy=0.8.',
    },
    sections: [
      {
        heading: 'Четыре исхода вместо одного «правильно»',
        body: ['Положительный класс — тот, который мы ищем, а не обязательно «хороший». TP — верно найден, FP — ложная тревога, FN — пропуск, TN — верно пропущенный отрицательный пример.', 'Матрицу строят на отложенных предсказаниях. До выбора порогов и стратегии важно зафиксировать, какой класс считается положительным.'],
        code: { title: 'Матрица ошибок вручную', language: 'python', code: `import torch

y_true = torch.tensor([1, 1, 1, 0, 0])
y_pred = torch.tensor([1, 1, 0, 1, 0])
TP = int(((y_true == 1) & (y_pred == 1)).sum())
FP = int(((y_true == 0) & (y_pred == 1)).sum())
FN = int(((y_true == 1) & (y_pred == 0)).sum())
TN = int(((y_true == 0) & (y_pred == 0)).sum())
print(TP, FP, FN, TN)  # 2 1 1 1` },
        guide: {
          why: 'Ручной расчёт делает определения видимыми и даёт эталон для проверки библиотечной метрики.',
          steps: ['y_true содержит правильные бинарные метки, y_pred — решения модели после порога.', 'Каждая маска сравнивает одновременно истину и прогноз.', 'sum считает True в булевой маске, int превращает одноэлементный тензор в число Python.', 'Сумма TP+FP+FN+TN должна равняться общему числу примеров.'],
          expected: 'Получаются 2,1,1,1, сумма 5. Третий положительный пример пропущен, первый отрицательный дал ложную тревогу.',
          fix: 'Если метрика неожиданно хороша, проверь, не перепутаны ли 0 и 1 и не посчитан ли y_pred как вероятность вместо решения. Сначала примени порог явно.',
        },
      },
      {
        heading: 'Precision и recall отвечают на разные вопросы',
        body: ['Precision: какая доля выбранных моделью положительных действительно положительна. Recall: какую долю всех настоящих положительных модель нашла. F1 — гармоническое среднее, полезное как один компромисс, но не замена анализу цены ошибок.', 'Повышение порога часто уменьшает FP и увеличивает FN; снижение порога делает наоборот. Универсально правильного 0.5 нет.'],
        code: { title: 'Считаем метрики', language: 'python', code: `precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * precision * recall / (precision + recall)
accuracy = (TP + TN) / (TP + FP + FN + TN)
majority_accuracy = max((y_true == 0).float().mean(), (y_true == 1).float().mean())
print(precision, recall, f1, accuracy, majority_accuracy.item())` },
        guide: {
          why: 'Формулы связывают выбор метрики с конкретными ошибками, а majority baseline показывает, даёт ли модель что-то сверх простого постоянного ответа.',
          steps: ['precision делит верные находки на все положительные прогнозы TP+FP.', 'recall делит их на все истинно положительные TP+FN.', 'F1 сильно падает, если одна из двух метрик близка к нулю.', 'accuracy сравнивается с долей самого частого класса на тех же данных.'],
          expected: 'precision=recall=F1≈0.667, accuracy=0.8, majority accuracy=0.6 для сбалансированного примера.',
          fix: 'Деление на ноль означает отсутствие прогнозов или объектов класса. Не заменяй его нулём молча: отметь неопределённость и используй zero_division осознанно в библиотеке.',
        },
      },
      {
        heading: 'Дисбаланс требует особого контроля',
        body: ['Если положительный класс встречается в 1% примеров, постоянный ответ 0 даёт accuracy 99%. Нужны recall/precision для важного класса, stratified или групповой split и анализ порога.', 'Class weights усиливают вклад редких примеров в loss, balanced sampler чаще показывает их модели. Оба метода меняют обучение, но не исправляют плохую разметку и не разрешают дублировать примеры в test.'],
        code: { title: 'Веса классов из train', language: 'python', code: `train_labels = torch.tensor([0] * 98 + [1] * 2)
counts = torch.bincount(train_labels, minlength=2).float()
weights = counts.sum() / (2 * counts)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
print(counts, weights)

# Веса вычисляются только по train и передаются на то же device,
# что и logits при обучении.` },
        guide: {
          why: 'Без весов редкий класс почти не влияет на средний loss. Обратные веса увеличивают его вклад, сохраняя исходные данные без дублирования.',
          steps: ['train_labels создаёт наглядный дисбаланс 98 к 2.', 'bincount считает объекты каждого класса, minlength гарантирует два значения.', 'Формула N/(C·count) даёт больший вес редкому классу.', 'CrossEntropyLoss использует веса при суммировании ошибки примеров.'],
          expected: 'counts=[98,2], weights примерно [0.51,25]. Второй класс влияет на loss существенно сильнее.',
          fix: 'Если класс отсутствует в train, вес бесконечен: нужно исправить split/данные. Не вычисляй counts по test и не забывай weights.to(device).',
        },
        note: { tone: 'tip', title: 'Многоклассовая задача', text: 'Смотри метрики по каждому классу и confusion matrix. Macro average одинаково взвешивает классы, weighted — учитывает их частоту; выбор нужно называть.' },
      },
    ],
    task: { title: 'Посчитай цену пропуска', instructions: 'Для y_true=[1,1,0,0,1], y_pred=[1,0,0,0,1] найди TP, FP, FN, TN, precision и recall.', hint: 'Положительный класс — 1.', solution: `TP, FP, FN, TN = 2, 0, 1, 2\nprecision = TP / (TP + FP)  # 1.0\nrecall = TP / (TP + FN)     # 2/3` },
    docs: [{ label: 'sklearn classification metrics', url: 'https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics' }, { label: 'WeightedRandomSampler', url: 'https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler' }],
  },
  {
    slug: 'transfer-learning', title: 'Transfer learning без разрушения знаний', eyebrow: 'Freeze → голова → мягкий fine-tune',
    description: 'Выберем стратегию дообучения по сходству данных и размеру набора, сохранив преобразования и контроль BatchNorm.', duration: 45, module: 4,
    outcomes: ['Различать feature extraction и fine-tune', 'Настраивать learning rate по группам', 'Сохранять preprocessing как контракт'],
    guide: {
      problem: 'Готовая модель полезна, но большой learning rate или неверная нормализация может быстро разрушить её признаки. Дообучение должно быть поэтапным и сравнимым.',
      analogy: 'Специалист учит новую терминологию: сначала слушает и пользуется старыми знаниями, потом осторожно меняет привычки, а не забывает профессию за один день.',
      connection: 'Предобученный ResNet уже загружен, а регуляризация знакома. Теперь систематизируем стратегию перед проектом transfer-classifier.',
      result: 'Baseline с замороженной основой сравнивается с layer4 fine-tune по одному validation; preprocessing и классы сохраняются вместе с весами.',
      practiceCheck: 'Оптимизатор содержит layer4 и fc с разными lr, замороженные ранние параметры не обновляются, validation transforms не случайны.',
    },
    sections: [
      {
        heading: 'Сначала проверяем соответствие исходной и новой задачи',
        body: ['ImageNet-признаки хорошо подходят обычным фотографиям, но рентген или спутниковые снимки могут потребовать более глубокой адаптации. Число своих примеров и сходство домена определяют старт.', 'При малом похожем наборе начинают с feature extraction. При большем или другом домене fine-tune полезнее, но риск переобучения выше.'],
        code: { title: 'План стратегии', language: 'python', code: `strategy = {
    "small_similar_data": "train_new_head",
    "larger_or_different_data": "head_then_last_blocks",
    "validation_rule": "same_split_and_metric",
}
print(strategy["small_similar_data"])

# Baseline сначала: без него нельзя доказать пользу fine-tune.` },
        guide: {
          why: 'Архитектура не выбирает стратегию сама. Явное правило не даёт сразу разморозить всё только потому, что GPU позволяет.',
          steps: ['small_similar_data описывает небольшой набор из похожего визуального домена.', 'larger_or_different_data предлагает последовательный fine-tune после обучения головы.', 'Одинаковый split и метрика обязательны для сравнения.', 'Baseline сохраняется до второго этапа, чтобы можно было вернуться.'],
          expected: 'В журнале эксперимента есть отдельный результат frozen head и fine-tune. Решение принимается по validation, не по красивому train loss.',
          fix: 'Если данных мало и fine-tune ухудшает результат, вернись к frozen baseline. Если домен сильно другой, проверь preprocessing и источник весов, а не только число эпох.',
        },
      },
      {
        heading: 'Новой голове — больше шаг, старой основе — меньше',
        body: ['Новый классификатор начинает со случайных весов и может учиться быстрее. Предобученные слои уже полезны, поэтому им задают меньший learning rate.', 'Параметры с requires_grad=False не должны попадать в оптимизатор. При замороженной основе BatchNorm переводят в eval, чтобы его статистики не менялись на маленьких батчах.'],
        code: { title: 'Две группы параметров', language: 'python', code: `from torchvision.models import resnet18, ResNet18_Weights
from torch import nn, optim

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
for parameter in model.parameters():
    parameter.requires_grad = False
for parameter in model.layer4.parameters():
    parameter.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, 4)

optimizer = optim.AdamW([
    {"params": model.layer4.parameters(), "lr": 1e-5},
    {"params": model.fc.parameters(), "lr": 1e-4},
])` },
        guide: {
          why: 'Разные lr защищают готовые признаки и позволяют новой голове быстро приспособиться. Порядок заморозки и замены fc обеспечивает обучаемость новой головы.',
          steps: ['Все исходные параметры сначала замораживаются.', 'layer4 отдельно размораживается как последний смысловой блок ResNet18.', 'Новый fc создаётся после заморозки и имеет четыре выхода.', 'AdamW получает две группы: 1e-5 для layer4 и 1e-4 для fc.'],
          expected: 'optimizer.param_groups содержит две разные скорости; ранние слои отсутствуют. fc.out_features равен 4.',
          fix: 'Если голова не учится, проверь, что optimizer создан после замены fc. При size mismatch на инференсе создай fc с тем же числом классов до load_state_dict.',
        },
      },
      {
        heading: 'Препроцессинг — часть модели',
        body: ['Веса ожидают конкретный размер, масштаб и нормализацию. weights.transforms() сохраняет этот контракт для inference. Train-аугментации добавляют до той же финальной нормализации.', 'Сохрани идентификатор архитектуры, список классов, версии библиотек и описание transforms. Одного state_dict недостаточно для самостоятельного восстановления продукта.'],
        code: { title: 'Манифест чекпоинта', language: 'python', code: `import torch

checkpoint = {
    "architecture": "resnet18",
    "weights_source": "ResNet18_Weights.DEFAULT",
    "classes": ["bottle", "cup", "plate", "spoon"],
    "model": model.state_dict(),
    "input_contract": "RGB; weights.transforms(); NCHW float32",
}
torch.save(checkpoint, "artifacts/resnet-finetuned.pt")
print(checkpoint["input_contract"])` },
        guide: {
          why: 'Модель с правильными весами и неправильным входом всё равно работает неверно. Манифест делает неявные знания обучения доступными инференсу.',
          steps: ['architecture позволяет создать нужную сеть до загрузки параметров.', 'weights_source фиксирует происхождение предобученной основы.', 'classes сохраняет порядок индексов, model содержит сами веса.', 'input_contract напоминает цвет, преобразования и форму; полный код transforms остаётся в репозитории.'],
          expected: 'Чекпоинт загружается в новом процессе, создаётся четырёхклассовая ResNet18 и эталонный прогноз повторяется.',
          fix: 'Если ответы после публикации другие, сравни классы, transforms и версии, а не только файл весов. Для строгой воспроизводимости зафиксируй ревизию окружения.',
        },
      },
    ],
    task: { title: 'Три класса и только голова', instructions: 'Создай frozen ResNet18 с тремя классами и оптимизатором только для fc.', hint: 'Замораживай до замены fc.', solution: `model = resnet18(weights=weights)\nfor p in model.parameters():\n    p.requires_grad = False\nmodel.fc = nn.Linear(model.fc.in_features, 3)\noptimizer = optim.AdamW(model.fc.parameters(), lr=1e-3)` },
    docs: [{ label: 'Transfer Learning Tutorial', url: 'https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html' }, { label: 'Torchvision weights', url: 'https://docs.pytorch.org/vision/stable/models.html' }],
  },
  {
    slug: 'segmentation', title: 'Сегментация: класс каждого пикселя', eyebrow: 'U-Net, маски и Dice',
    description: 'Перейдём от одной метки изображения к маске, разберём skip connections и оценим совпадение областей через Dice.', duration: 55, module: 4,
    outcomes: ['Читать форму изображения и маски', 'Объяснять encoder-decoder', 'Считать Dice и ограничивать кропы'],
    guide: {
      problem: 'Классификация отвечает «что есть», но не «где». Сегментация должна сохранить пространственный выход и работать с сильным дисбалансом фона и объекта.',
      analogy: 'Классификатор подписывает всю открытку, сегментатор раскрашивает нужную область. U-Net сначала понимает смысл, затем восстанавливает контуры.',
      connection: 'CNN и метрики уже известны. Теперь метка станет маской, а следующий урок соединит сегментацию с поиском и классификацией кандидатов.',
      result: 'Бинарная модель выдаёт логит на пиксель, BCEWithLogitsLoss получает float-маску, а Dice сравнивает области после порога.',
      practiceCheck: 'Для пересечения 40 и площадей 60 и 80 Dice=80/140≈0.571; выход модели имеет форму [N,1,H,W].',
    },
    sections: [
      {
        heading: 'Метка — такая же пространственная сетка',
        body: ['Для бинарной сегментации вход [N,3,H,W], маска [N,1,H,W]. Каждый элемент маски отвечает пикселю входа. Изменять размер маски нужно nearest-neighbor, чтобы не появились дробные классы.', 'В 3D-задачах большие объёмы часто режут на кропы: полный CT может не поместиться в память. Координаты кропа сохраняют для обратной сборки.'],
        code: { title: 'Контракт бинарной маски', language: 'python', code: `import torch
from torch import nn

images = torch.randn(4, 3, 64, 64)
masks = torch.randint(0, 2, (4, 1, 64, 64)).float()
model = nn.Conv2d(3, 1, kernel_size=1)  # минимальный учебный выход
logits = model(images)
loss = nn.BCEWithLogitsLoss()(logits, masks)
print(logits.shape, loss.item())` },
        guide: {
          why: 'Conv1×1 не является U-Net, но честно проверяет контракт «один логит на пиксель» без тяжёлой архитектуры.',
          steps: ['images содержит четыре RGB-изображения 64×64.', 'masks имеет один канал и float-значения 0 или 1 для BCE.', 'Conv2d(3,1,1) сохраняет H,W и выдаёт один канал логитов.', 'BCEWithLogitsLoss принимает сырые логиты и маску той же формы.'],
          expected: 'logits.shape=[4,1,64,64], loss конечен. Случайные данные проверяют механику, а не качество сегментации.',
          fix: 'При mismatch проверь interpolation и crop маски. Не используй long-метки с BCEWithLogitsLoss; для многоклассовой сегментации контракт другой: logits [N,C,H,W], mask [N,H,W] long.',
        },
      },
      {
        heading: 'U-Net сохраняет детали через skip connections',
        body: ['Encoder уменьшает пространственный размер и увеличивает число признаков: сеть понимает всё более крупный контекст. Decoder восстанавливает разрешение.', 'Skip connections переносят детали из encoder в decoder. Иначе тонкие границы теряются после pooling. При concat число каналов складывается, а H и W должны совпадать.'],
        code: { title: 'Идея одного skip-блока', language: 'python', code: `import torch.nn.functional as F

# skip: [N, 64, 64, 64], decoded: [N, 32, 32, 32]
# decoded = F.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
# joined = torch.cat([skip, decoded], dim=1)  # [N, 96, 64, 64]
# refined = nn.Conv2d(96, 64, kernel_size=3, padding=1)(joined)` },
        guide: {
          why: 'Skip соединяет «что находится в области» с «где именно край». interpolate по размеру skip избегает ошибки нечётных размеров.',
          steps: ['decoded сначала увеличивается до H,W конкретного skip-тензора.', 'bilinear подходит непрерывным признакам, но не исходной дискретной маске.', 'cat(dim=1) соединяет каналы: 64+32=96.', 'Conv3×3 обрабатывает объединённые признаки и сохраняет размер благодаря padding=1.'],
          expected: 'joined имеет [N,96,64,64], refined — [N,64,64,64]. Все пространственные размеры совпадают.',
          fix: 'Sizes must match — используй явный size вместо одного scale_factor и проверь порядок NCHW. Не concat по dim=0: это смешает примеры батча.',
        },
      },
      {
        heading: 'Dice измеряет перекрытие, а не число пикселей',
        body: ['Dice = 2·пересечение / (площадь прогноза + площадь истины). При идеальном совпадении равен 1, при пустом пересечении — 0.', 'Accuracy на маске может быть обманчиво высокой из-за фона. Dice фокусируется на объекте; для пустых масок нужно заранее определить отдельное правило.'],
        code: { title: 'Dice для батча', language: 'python', code: `with torch.inference_mode():
    predicted = (logits.sigmoid() > 0.5).float()

intersection = (predicted * masks).sum(dim=(1, 2, 3))
denominator = predicted.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
dice = (2 * intersection) / denominator.clamp_min(1e-6)
print(dice.shape)  # [4], отдельно для каждого примера` },
        guide: {
          why: 'Порог превращает вероятности в область, а суммирование только по пространственным осям сохраняет результат для каждого примера.',
          steps: ['sigmoid переводит логиты в [0,1], порог 0.5 создаёт бинарную маску.', 'Произведение predicted*masks оставляет единицы только в пересечении.', 'sum(dim=(1,2,3)) складывает канал,H,W, но не батч.', 'clamp_min предотвращает деление на ноль, хотя случай двух пустых масок нужно анализировать отдельно.'],
          expected: 'dice содержит четыре числа. Для случайного примера качество не интерпретируем; форма и отсутствие NaN проверяют реализацию.',
          fix: 'Если Dice везде ноль, проверь порог, единицы маски и alignment. clamp скрывает 0/0 как ноль; если обе маски пусты и это правильный ответ, учитывай такой случай по заранее выбранному правилу.',
        },
      },
    ],
    task: { title: 'Dice на двух областях', instructions: 'Прогноз содержит 60 положительных пикселей, истина 80, пересечение 40. Посчитай Dice.', hint: 'Умножь пересечение на два.', solution: `intersection = 40\npredicted_area = 60\ntrue_area = 80\ndice = 2 * intersection / (predicted_area + true_area)\nprint(dice)  # 0.571428...` },
    docs: [{ label: 'BCEWithLogitsLoss', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html' }, { label: 'Torchvision segmentation', url: 'https://docs.pytorch.org/vision/main/models.html#semantic-segmentation' }],
  },
])
