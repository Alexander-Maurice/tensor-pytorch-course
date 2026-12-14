import { defineExpandedLessons } from './defineExpanded'

export const visionSequenceExpanded = defineExpandedLessons([
  {
    slug: 'vision-pipeline', title: 'Сквозной vision-конвейер', eyebrow: 'Кандидаты → классификация → итог',
    description: 'Соединим сегментацию, группировку и классификацию, сохранив координаты, отсутствие утечек и сквозную оценку.', duration: 55, module: 4,
    outcomes: ['Проектировать каскад моделей', 'Оценивать ошибки всей цепочки', 'Строить patient-level split и end-to-end метрику'],
    guide: {
      problem: 'Отдельная хорошая сегментация ещё не гарантирует полезный ответ системы. Ошибка кандидатов может не дойти до классификатора, а локальная метрика это скроет.',
      analogy: 'Цепочка не крепче самого слабого звена: идеальный архивист не поможет, если письмо потерялось до его стола.',
      connection: 'U-Net уже создаёт маску. Теперь превратим её в кандидатов и оценим всю систему; этот шаблон лежит в основе segmentation-pipeline проекта.',
      result: 'Ты сможешь описать контракт каждого этапа, посчитать recall кандидатов и итоговую метрику на независимых группах.',
      practiceCheck: 'Ложный кандидат может быть отброшен классификатором, но пропущенный на первом этапе объект не восстанавливается автоматически.',
    },
    sections: [
      {
        heading: 'Сегментация предлагает области, не окончательный ответ',
        body: ['После порога маски связные пиксели группируются в области. Для каждой области сохраняют центр, размер и ссылку на источник. Затем кроп попадает в классификатор.', 'Группировка может быть классической обработкой изображения: connected components не требует ещё одной нейросети. Простой этап легче визуально проверить.'],
        code: { title: 'Паспорт кандидата', language: 'python', code: `candidate = {
    "source_id": "scan-17",
    "center_voxel": (42, 110, 96),
    "bbox_voxel": (32, 100, 86, 52, 120, 106),
    "crop_shape": (1, 32, 32, 32),
}
assert candidate["source_id"] == "scan-17"
# Перед классификацией кроп визуально сравнивают с маской.` },
        guide: {
          why: 'Паспорт позволяет вернуться от прогноза к исходной области. Без координат ошибку невозможно локализовать.',
          steps: ['source_id связывает кандидата с исходным объектом.', 'center и bbox записаны в воксельной системе и не смешаны с миллиметрами.', 'crop_shape задаёт ожидаемый вход классификатора.', 'Визуальная проверка маски и кропа выполняется до обучения следующего этапа.'],
          expected: 'По candidate можно вырезать тот же кроп повторно и показать его вместе с исходной маской.',
          fix: 'Если кандидат смещён, проверь порядок осей и границы bbox. Не исправляй смещение случайной константой для одного примера.',
        },
      },
      {
        heading: 'Каскад имеет два разных recall',
        body: ['Recall кандидатов отвечает: сколько нужных объектов вообще дошло до классификатора. Итоговый recall учитывает и пропуски кандидатов, и ошибки классификатора.', 'Поэтому нельзя улучшить итог, обучая только второй этап, если первый пропускает большинство объектов. Нужно измерять оба уровня.'],
        code: { title: 'Две метрики цепочки', language: 'python', code: `true_objects = 100
candidates_found = 92
final_true_positives = 80
candidate_recall = candidates_found / true_objects
end_to_end_recall = final_true_positives / true_objects
print(candidate_recall, end_to_end_recall)  # 0.92 0.8` },
        guide: {
          why: 'Разложение итоговой ошибки показывает, какой этап улучшать. Здесь 8 объектов потеряны до классификации и ещё 12 — внутри каскада.',
          steps: ['true_objects задаёт знаменатель всех реальных объектов.', 'candidates_found считает найденные первым этапом, а не все предложенные области.', 'final_true_positives включает только объекты, прошедшие всю цепочку.', 'Разница метрик помогает распределить работу между генератором кандидатов и классификатором.'],
          expected: 'candidate recall 0.92, end-to-end recall 0.80. Итоговый не может превысить кандидатный без другого способа находить объекты.',
          fix: 'Если итоговый recall выше кандидатного, вероятно, нарушен подсчёт соответствий или дубликаты посчитаны несколько раз. Проверь сопоставление object_id.',
        },
      },
      {
        heading: 'Финальная проверка воспроизводит весь путь',
        body: ['Train/validation/test разделяют по пациенту или другому независимому источнику. Все этапы обучаются только на train; validation помогает выбрать пороги и веса.', 'На test запускают полный путь от исходного входа. Нельзя подавать идеальные размеченные кропы, если в реальном приложении их создаёт сегментация.'],
        code: { title: 'Сквозной inference-контракт', language: 'python', code: `def predict_pipeline(volume, segmenter, classifier, threshold=0.5):
    mask = segmenter(volume)             # логиты/вероятности области
    candidates = group_candidates(mask, threshold)
    results = []
    for item in candidates:
        crop = make_crop(volume, item["bbox_voxel"])
        score = classifier(crop)
        results.append({**item, "score": score})
    return results

# group_candidates и make_crop — отдельно тестируемые функции проекта.` },
        guide: {
          why: 'Сквозная функция фиксирует реальный маршрут данных и позволяет оценить систему так, как её увидит пользователь.',
          steps: ['segmenter получает исходный объём, а не готовую маску из разметки.', 'group_candidates применяет выбранный на validation порог.', 'make_crop использует сохранённые координаты каждой области.', 'classifier добавляет score, но исходный паспорт остаётся в результате.'],
          expected: 'Для одного test-входа возвращаются области с координатами и score. Метрики считаются по сопоставлению с независимой разметкой.',
          fix: 'NameError напоминает, что пример — архитектурный каркас: вспомогательные функции нужно реализовать и протестировать. Не заменяй их ground-truth масками при финальном тесте.',
        },
        note: { tone: 'warning', title: 'AUC и медицинские выводы', text: 'ROC-AUC оценивает ранжирование при разных порогах, но не выбирает рабочий порог и не доказывает клиническую пользу. Учебный каскад нельзя использовать для диагноза.' },
      },
    ],
    task: { title: 'Найди слабое звено', instructions: 'Из 50 объектов кандидаты нашли 45, итог содержит 30 верных. Посчитай candidate recall и end-to-end recall.', hint: 'Оба знаменателя равны 50.', solution: `candidate_recall = 45 / 50  # 0.90\nend_to_end_recall = 30 / 50  # 0.60\nprint(candidate_recall, end_to_end_recall)` },
    docs: [{ label: 'Connected components в OpenCV', url: 'https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html' }, { label: 'sklearn ROC AUC', url: 'https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html' }],
  },
  {
    slug: 'text-preparation', title: 'Подготовка текста без потери смысла', eyebrow: 'Очистка, CSV/JSON, OOV и padding',
    description: 'Соберём воспроизводимый путь от сырых документов к последовательностям и узнаем, почему удаление стоп-слов не всегда полезно.', duration: 50, module: 5,
    outcomes: ['Читать CSV и JSON с проверкой', 'Обрабатывать HTML и OOV', 'Выравнивать последовательности маской'],
    guide: {
      problem: 'Текст содержит разметку, пропуски, разную длину и неизвестные слова. Агрессивная очистка может удалить сам сигнал, а padding без маски — стать ложным признаком.',
      analogy: 'Мы моем ингредиенты, а не выбрасываем соль и перец только потому, что они маленькие. Правила зависят от блюда — задачи.',
      connection: 'До embeddings нужно получить надёжные ID. Здесь подготовим корпус; в следующем уроке эмбеддинги придадим токенам векторный смысл.',
      result: 'Сырые записи проходят явные проверки, словарь имеет PAD/UNK, а collate_fn дополняет батч и создаёт маску.',
      practiceCheck: 'PAD не учитывается маской, OOV заменяется UNK, а исходный порядок слов после паддинга не меняется.',
    },
    sections: [
      {
        heading: 'Очистка должна решать конкретную проблему',
        body: ['HTML-теги обычно удаляют как технический шум. Пунктуация и стоп-слова — по задаче: «не» критично для тональности, а восклицательный знак может быть сигналом.', 'Для Transformer обычно используют исходный текст и родной токенизатор модели, а не самодельную чистку. Всегда сравнивай очищенный вариант с baseline.'],
        code: { title: 'Минимальная HTML-очистка', language: 'python', code: `from html.parser import HTMLParser

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
    def handle_data(self, data):
        self.parts.append(data)

raw = "<p>Курс <b>понятный</b>, но не короткий!</p>"
parser = TextExtractor()
parser.feed(raw)
clean = " ".join("".join(parser.parts).split())
print(clean)  # Курс понятный, но не короткий!` },
        guide: {
          why: 'HTMLParser безопаснее ручного удаления регуляркой и сохраняет видимый текст. Стоп-слова и пунктуация намеренно остаются.',
          steps: ['TextExtractor собирает только текстовые данные между HTML-тегами.', 'handle_data вызывается для видимых фрагментов.', 'join частей и split по пробельным символам убирает лишние переносы.', 'Слова «не» и знак «!» сохраняются, потому что могут влиять на смысл.'],
          expected: 'Получается одна строка без тегов, но с отрицанием и пунктуацией.',
          fix: 'Если после собственной очистки текст меняет тональность, откати правило. Для сложных документов используй проверенный parser, а не универсальную регулярку «удалить всё между < и >».',
        },
      },
      {
        heading: 'CSV и JSON проверяем до построения словаря',
        body: ['Формат файла не гарантирует нужные поля. Проверь text, label, пустые значения и дубликаты. Train/validation/test разделяют до подбора словаря и параметров очистки.', 'Словарь строят по train. Новый токен в других наборах получает UNK; добавлять его в словарь после просмотра test нельзя.'],
        code: { title: 'Проверка CSV', language: 'python', code: `import csv

with open("train.csv", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))
assert rows and {"text", "label"} <= rows[0].keys()
assert all(row["text"].strip() for row in rows)
texts = [row["text"] for row in rows]
assert len(texts) == len(set(texts)), "Есть дубликаты"
print(len(rows))` },
        guide: {
          why: 'Ранняя проверка останавливает обучение на неправильной схеме. Дубликаты внутри train тоже стоит исследовать, а между split они создают утечку.',
          steps: ['DictReader читает строки в словари по заголовкам CSV.', 'Первый assert требует хотя бы одну строку и поля text,label.', 'Второй запрещает пустые тексты.', 'Сравнение длины и множества находит повторы в train; отдельно нужно сравнить split между собой.'],
          expected: 'Для корректного train.csv печатается число записей. Исключения сообщают проблему до создания модели.',
          fix: 'KeyError означает несовпадение заголовков. UnicodeDecodeError — проверь реальную кодировку, не удаляй проблемные символы молча. Дубликаты разбирай по источнику.',
        },
      },
      {
        heading: 'Padding выравнивает, mask объясняет, где реальный текст',
        body: ['Батч — прямоугольный тензор, а предложения разной длины. PAD заполняет хвосты; attention/loss должны игнорировать эти позиции.', 'Dynamic padding выполняется отдельно для каждого батча до его самого длинного примера, а не до глобального максимума всего корпуса.'],
        code: { title: 'Ручной collate_fn', language: 'python', code: `import torch
from torch.nn.utils.rnn import pad_sequence

sequences = [torch.tensor([4, 8, 3]), torch.tensor([7, 2])]
batch = pad_sequence(sequences, batch_first=True, padding_value=0)
mask = batch != 0
print(batch)
print(mask)
# 0 заранее зарезервирован только для PAD, 1 — для UNK.` },
        guide: {
          why: 'Маска сохраняет границу реального примера. Если PAD=0 встречается как обычный токен, маска станет неверной, поэтому словарь резервирует специальные ID.',
          steps: ['sequences содержит две последовательности разной длины.', 'pad_sequence дополняет короткую справа нулём.', 'batch!=0 строит булеву маску реальных позиций.', 'UNK имеет отдельный ID 1 и не считается паддингом.'],
          expected: 'batch имеет форму [2,3], вторая строка [7,2,0]; mask во второй строке [True,True,False].',
          fix: 'Если модель учится распознавать длину паддинга, проверь mask и padding_idx embedding. Не используй UNK как PAD: это разные события.',
        },
      },
    ],
    task: { title: 'Два предложения в батч', instructions: 'Закодируй [2,3,4] и [5] с PAD=0, построй маску и проверь форму.', hint: 'pad_sequence делает выравнивание автоматически.', solution: `batch = pad_sequence([\n    torch.tensor([2, 3, 4]), torch.tensor([5])\n], batch_first=True, padding_value=0)\nmask = batch.ne(0)\nassert batch.shape == (2, 3)\nassert mask.sum().item() == 4` },
    docs: [{ label: 'pad_sequence', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pad_sequence.html' }, { label: 'Python csv', url: 'https://docs.python.org/3/library/csv.html' }],
  },
  {
    slug: 'rnn', title: 'RNN и LSTM: читаем слова по порядку', eyebrow: 'Состояние, последовательность и градиенты',
    description: 'Поймём, как рекуррентная сеть переносит контекст от токена к токену и почему LSTM помогает длинной памяти.', duration: 50, module: 5,
    outcomes: ['Читать вход [N,T,E]', 'Различать output и hidden', 'Применять pack/mask и LSTM осознанно'],
    guide: {
      problem: 'Среднее embeddings теряет порядок: «не понравилось» и «понравилось не» могут дать похожий набор. RNN обрабатывает токены последовательно и обновляет состояние.',
      analogy: 'RNN читает предложение с закладкой: после каждого слова обновляет заметку о прочитанном. LSTM добавляет фильтры, что записывать и забывать.',
      connection: 'Токены и embeddings готовы. Теперь добавим порядок; генерация следующего слова использует ту же последовательную механику.',
      result: 'LSTM получает [batch,time,embedding], возвращает скрытые состояния и финальную память для классификации.',
      practiceCheck: 'output имеет [N,T,H], h_n и c_n — [layers,N,H]; последний токен без учёта padding может быть неверным местом чтения.',
    },
    sections: [
      {
        heading: 'Состояние переносит информацию вперёд',
        body: ['На шаге t RNN получает embedding текущего слова и предыдущее скрытое состояние. Одна и та же пара весов применяется на каждом шаге.', 'batch_first=True делает вход [N,T,E]. output содержит состояние каждого шага, h_n — последнее состояние по слоям.'],
        code: { title: 'Формы LSTM', language: 'python', code: `import torch
from torch import nn

embedding = nn.Embedding(100, 16, padding_idx=0)
lstm = nn.LSTM(input_size=16, hidden_size=32, batch_first=True)
tokens = torch.randint(1, 100, (8, 12))
embedded = embedding(tokens)
output, (h_n, c_n) = lstm(embedded)
print(output.shape, h_n.shape, c_n.shape)` },
        guide: {
          why: 'Формы показывают, где хранится контекст каждого слова и где финальное состояние. Их понимание нужно до выбора способа классификации.',
          steps: ['Embedding превращает ID в векторы 16 и резервирует PAD=0.', 'LSTM получает размер входа 16 и создаёт скрытое состояние 32.', 'tokens имеет [8,12], embedded — [8,12,16].', 'output хранит все шаги, h_n и c_n — финальные hidden и cell state.'],
          expected: 'output=[8,12,32], h_n=c_n=[1,8,32] для одного однонаправленного слоя.',
          fix: 'input.size mismatch обычно означает перепутанный batch_first или embedding dim. Не используй output[:,-1] без учёта реальной длины при правом padding.',
        },
      },
      {
        heading: 'LSTM решает, что помнить',
        body: ['Обычная RNN многократно применяет одни преобразования, из-за чего градиенты могут затухать или взрываться на длинных последовательностях.', 'LSTM добавляет cell state и ворота: входные, забывания и выходные. Это не бесконечная память, а более управляемый путь информации и градиентов.'],
        code: { title: 'Градиентный контроль', language: 'python', code: `classifier = nn.Linear(32, 2)
logits = classifier(h_n[-1])
labels = torch.randint(0, 2, (8,))
loss = nn.CrossEntropyLoss()(logits, labels)
loss.backward()
torch.nn.utils.clip_grad_norm_(lstm.parameters(), max_norm=1.0)
# optimizer.step() выполняется после clipping.` },
        guide: {
          why: 'Clipping ограничивает норму градиентов при всплесках и особенно полезен для рекуррентных сетей. Он не исправляет неверные данные или слишком большой lr полностью.',
          steps: ['h_n[-1] выбирает состояние последнего слоя для всех примеров.', 'Linear выдаёт два логита, CrossEntropyLoss сравнивает с метками.', 'backward строит градиенты по всей развёрнутой последовательности.', 'clip_grad_norm_ вызывается после backward, но до optimizer.step.'],
          expected: 'logits=[8,2], градиенты существуют и их общая норма ограничена порогом 1.',
          fix: 'Если loss NaN, проверь lr, длины и вход, затем clipping как защиту. Не вызывай step до backward и не очищай градиенты после backward до шага.',
        },
      },
      {
        heading: 'Padding не должен становиться финальным словом',
        body: ['Для классификации нужен вектор всего предложения. Можно взять hidden последнего реального токена или применить masked pooling.', 'pack_padded_sequence позволяет LSTM пропускать PAD при вычислении состояния, но требует корректных длин и настроек. Начни с проверки одного короткого и одного длинного примера.'],
        code: { title: 'Состояние последнего реального токена', language: 'python', code: `lengths = torch.tensor([12, 7, 4, 12, 9, 3, 12, 10])
indices = (lengths - 1).clamp_min(0)
last_output = output[torch.arange(output.size(0)), indices]
print(last_output.shape)  # [8, 32]
# Для этой иллюстрации lengths должны быть реальными длинами без PAD.` },
        guide: {
          why: 'Последний столбец output у короткого предложения соответствует PAD. Индекс реальной длины выбирает осмысленное состояние.',
          steps: ['lengths хранит длины каждого примера до padding.', 'lengths-1 переводит количество токенов в zero-based индекс.', 'arange выбирает строку батча, indices — столбец времени.', 'last_output содержит один вектор 32 на пример и подаётся в classifier.'],
          expected: 'Форма [8,32]. Для примера длины 7 выбран output[:,6], а не output[:,11].',
          fix: 'IndexError означает длину больше T или не на CPU в некоторых операциях. Главное — получить lengths из маски до потери информации, а не угадывать по PAD после неправильного словаря.',
        },
      },
    ],
    task: { title: 'Двунаправленный контекст', instructions: 'Создай LSTM с hidden_size=20 и bidirectional=True. Какой будет размер h_n и выходного признака?', hint: 'Направления удваивают число признаков и слоёв-состояний.', solution: `lstm = nn.LSTM(16, 20, batch_first=True, bidirectional=True)\noutput, (h_n, c_n) = lstm(torch.randn(4, 7, 16))\nassert output.shape == (4, 7, 40)\nassert h_n.shape == (2, 4, 20)` },
    docs: [{ label: 'torch.nn.LSTM', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html' }, { label: 'Gradient clipping', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html' }],
  },
  {
    slug: 'text-generation', title: 'Генерация текста: следующий токен за раз', eyebrow: 'Seed, окна, температура и качество корпуса',
    description: 'Построим обучающие окна, превратим прогноз в новый токен и поймём, почему модель повторяет себя.', duration: 55, module: 5,
    outcomes: ['Создавать пары контекст→следующий токен', 'Генерировать авторегрессионно', 'Настраивать temperature и seed'],
    guide: {
      problem: 'Генератор не пишет весь текст сразу: он многократно предсказывает следующий элемент и добавляет его в контекст. Ошибки накапливаются, а плохой корпус ограничивает результат.',
      analogy: 'Это игра «продолжи фразу»: каждое новое слово становится частью следующего вопроса.',
      connection: 'LSTM умеет читать последовательность. Теперь классификатор токена станет генератором; позже Transformer улучшит способ учитывать контекст.',
      result: 'Функция принимает seed-текст, делает заданное число авторегрессионных шагов и поддерживает воспроизводимый sampling.',
      practiceCheck: 'На каждом шаге в модель идёт только последнее окно фиксированной длины, а выбранный ID добавляется к результату и контексту.',
    },
    sections: [
      {
        heading: 'Из корпуса делаем обучающие окна',
        body: ['Для контекста «курс объясняет сложные» целью будет «идеи». Сдвигаем окно на один токен и получаем много пар. Это supervised learning: следующий токен заранее известен из текста.', 'Словарь и очистка строятся на train. Слишком короткий или однородный корпус даст повторы, а слишком большой learning rate может не дать стабильно выучить распределение.'],
        code: { title: 'Окна next-token', language: 'python', code: `tokens = [4, 8, 15, 16, 23, 42]
window = 3
inputs = []
targets = []
for end in range(window, len(tokens)):
    inputs.append(tokens[end-window:end])
    targets.append(tokens[end])
print(inputs)  # [[4,8,15], [8,15,16], [15,16,23]]
print(targets)  # [16,23,42]` },
        guide: {
          why: 'Сдвиг окна превращает один текст в последовательные обучающие примеры без ручной разметки.',
          steps: ['window=3 задаёт число предыдущих токенов в контексте.', 'end указывает на целевой токен и движется от 3 до конца.', 'Срез end-window:end не включает цель во вход.', 'targets сохраняет именно следующий токен, а не текущий последний входной.'],
          expected: 'Три входа длины 3 и цели 16,23,42. Входы перекрываются, но цели разные.',
          fix: 'Off-by-one ошибка возникает при range(window+1,...): часть примеров теряется. Проверь первую пару вручную до создания Dataset.',
        },
      },
      {
        heading: 'Модель возвращает распределение словаря',
        body: ['Embedding и LSTM кодируют контекст, Linear выдаёт логит для каждого словарного токена. Во время обучения CrossEntropyLoss сравнивает их с целевым ID.', 'На inference берём логиты последнего шага. Для детерминированного greedy выбирают argmax, но он часто повторяет наиболее безопасные фразы.'],
        code: { title: 'Логиты следующего токена', language: 'python', code: `import torch
from torch import nn

vocab_size, context = 50, 8
model = nn.Sequential(nn.Embedding(vocab_size, 16), nn.Flatten(), nn.Linear(context * 16, vocab_size))
x = torch.randint(0, vocab_size, (2, context))
logits = model(x)
next_id = logits[0].argmax().item()
print(logits.shape, next_id)` },
        guide: {
          why: 'Компактная сеть без LSTM делает контракт next-token видимым: фиксированный контекст входит, распределение словаря выходит.',
          steps: ['Embedding создаёт вектор каждого токена контекста.', 'Flatten объединяет context*16 признаков для линейного слоя.', 'Linear выдаёт vocab_size логитов на пример.', 'argmax выбирает один ID для greedy inference; обучение использует все логиты и loss.'],
          expected: 'logits=[2,50], next_id находится от 0 до 49. На необученной модели это случайный с точки зрения языка выбор.',
          fix: 'matmul mismatch означает другой context: генерация должна всегда обрезать или дополнять вход до той же длины. Не меняй Linear на лету.',
        },
      },
      {
        heading: 'Sampling разнообразит, temperature управляет остротой',
        body: ['Деление логитов на temperature<1 делает распределение резче, >1 — более ровным. Temperature=0 нельзя использовать в делении: для детерминированного выбора берут argmax.', 'Генерация повторяется: выбрали ID → добавили в текст → обновили окно. manual_seed делает sampling воспроизводимым при одинаковой среде.'],
        code: { title: 'Один sampling-шаг', language: 'python', code: `def sample_next(logits, temperature=1.0, generator=None):
    if temperature <= 0:
        raise ValueError("temperature должна быть > 0")
    probabilities = (logits / temperature).softmax(dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)

# В цикле: generated.append(next_id)
# context = (context + [next_id])[-window:]` },
        guide: {
          why: 'Sampling позволяет исследовать несколько вариантов вместо одного greedy. Проверка temperature предотвращает NaN и бесконечности.',
          steps: ['logits/temperature масштабирует остроту распределения.', 'softmax по последней оси создаёт вероятности словаря.', 'multinomial выбирает ID пропорционально вероятностям.', 'Вне функции новый ID добавляется к результату, а окно обрезается до последних window токенов.'],
          expected: 'Возвращается тензор формы [1] на один последовательный контекст или [N,1] для батча. При seed повторяемость соблюдается в одном окружении.',
          fix: 'Если текст зацикливается, проверь корпус, контекст, temperature и ограничения повторов. Не повышай temperature бесконечно: слишком случайный текст перестаёт быть связным.',
        },
      },
    ],
    task: { title: 'Три шага генерации', instructions: 'Для фиктивной последовательности логитов выбери greedy-токены [2,4,1] и обнови контекст длины 3.', hint: 'После каждого ID оставляй последние три элемента.', solution: `context = [7, 8, 9]\nfor next_id in [2, 4, 1]:\n    context = (context + [next_id])[-3:]\n    print(context)\n# [8,9,2] → [9,2,4] → [2,4,1]` },
    docs: [{ label: 'torch.multinomial', url: 'https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html' }, { label: 'PyTorch generation tutorial', url: 'https://docs.pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html' }],
  },
])
