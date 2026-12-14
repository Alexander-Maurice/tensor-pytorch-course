import { defineExpandedLessons } from './defineExpanded'

export const sequenceAdvancedExpanded = defineExpandedLessons([
  {
    slug: 'time-series', title: 'Временные ряды: будущее из прошлого', eyebrow: 'Тренд, сезонность, окна и честный baseline',
    description: 'Разложим ряд на понятные компоненты, построим naive forecast и moving average, затем подготовим окна для нейросети.', duration: 55, module: 5,
    outcomes: ['Различать тренд, сезонность и шум', 'Считать MSE и MAE для прогноза', 'Не допускать утечку будущего'],
    guide: {
      problem: 'Случайный split перемешивает время и подсовывает модели будущее. А сложная сеть может проиграть простому «завтра как сегодня», если baseline не проверен.',
      analogy: 'Прогноз погоды начинается с вопроса: насколько часто завтра похоже на сегодня? Сезонность — повторяющийся календарь, тренд — медленное направление.',
      connection: 'Последовательности RNN уже знакомы. Здесь токены заменятся измерениями, а следующий урок сравнит DNN, Conv1D, GRU и LSTM.',
      result: 'Ряд разделён по времени, naive forecast посчитан, окна имеют [batch,time,features], а метрики сравниваются на одном будущем отрезке.',
      practiceCheck: 'Для naive forecast первый validation прогноз — последнее train-значение; MAE измеряется в единицах исходного ряда.',
    },
    sections: [
      {
        heading: 'Сначала смотрим на структуру ряда',
        body: ['Тренд — долгосрочное направление, сезонность — повтор через известный период, автокорреляция — связь значения с прошлыми лагами, шум — остаточная изменчивость.', 'График до модели показывает пропуски, скачки и период. Не каждый ряд стационарен: нормализация и преобразования выбирают после осмотра.'],
        code: { title: 'Синтетический ряд', language: 'python', code: `import torch

time = torch.arange(96, dtype=torch.float32)
trend = 0.05 * time
season = 2 * torch.sin(2 * torch.pi * time / 24)
generator = torch.Generator().manual_seed(42)
noise = 0.1 * torch.randn(96, generator=generator)
series = trend + season + noise
print(series.shape, series.min().item(), series.max().item())` },
        guide: {
          why: 'Синтетический ряд имеет известный ответ: период 24 и линейный тренд. На нём легко проверить окна и baseline до реальных погодных данных.',
          steps: ['time создаёт равномерные шаги 0…95.', 'trend медленно растёт, season повторяется каждые 24 шага.', 'Generator фиксирует шум для воспроизводимости.', 'Сложение компонентов создаёт наблюдаемый ряд из 96 значений.'],
          expected: 'series.shape=[96], значения конечны. На графике видны повторы и постепенный подъём.',
          fix: 'Если сезонность не видна, проверь период в sin: 2π·time/24, а не time/24 без 2π. Для реальных данных сначала проверь временные метки и пропуски.',
        },
      },
      {
        heading: 'Baseline задаёт минимальную планку',
        body: ['Naive forecast повторяет последнее наблюдение. Moving average усредняет несколько прошлых значений и сглаживает шум, но запаздывает при резких изменениях.', 'MSE сильнее наказывает большие ошибки, MAE легче интерпретировать как среднюю абсолютную ошибку в исходных единицах.'],
        code: { title: 'Честный временной split', language: 'python', code: `train = series[:72]
valid = series[72:]
naive = torch.cat([train[-1:], valid[:-1]])
mae = (valid - naive).abs().mean()
mse = (valid - naive).square().mean()
print(len(train), len(valid), mae.item(), mse.item())

moving_average = torch.tensor([train[max(0, len(train)-5+i):len(train)+i].mean()
                               for i in range(len(valid))])` },
        guide: {
          why: 'Сдвиг valid[:-1] гарантирует, что прогноз момента t использует только значение t-1. Первый прогноз берёт последний train.',
          steps: ['Первые 72 значения — прошлое, последние 24 — будущее validation.', 'naive соединяет train[-1] и validation значения без последнего.', 'MAE и MSE считаются между одинаково выровненными массивами.', 'Moving average для каждого шага использует окно до текущего момента, хотя компактный цикл стоит заменить явным скользящим расчётом при росте данных.'],
          expected: 'Длины 72 и 24, naive длины 24. Метрики положительны и служат baseline для любой нейросети.',
          fix: 'Слишком хороший результат часто означает, что valid[t] попал в свой собственный прогноз. Проверь первый и последний индекс вручную.',
        },
      },
      {
        heading: 'Окна превращают ряд в обучающие примеры',
        body: ['Окно из 24 прошлых значений предсказывает следующее. Вход [batch,24,1], цель [batch,1]. Нормализацию считают по train и применяют к validation.', 'Для прогноза на несколько шагов есть разные постановки: direct multi-output и рекурсивный прогноз. Их нельзя смешивать без явного описания.'],
        code: { title: 'Windowed dataset', language: 'python', code: `def make_windows(values, window=24):
    xs, ys = [], []
    for end in range(window, len(values)):
        xs.append(values[end-window:end])
        ys.append(values[end])
    return torch.stack(xs).unsqueeze(-1), torch.stack(ys).unsqueeze(-1)

x_train, y_train = make_windows(train)
print(x_train.shape, y_train.shape)  # [48,24,1], [48,1]
assert x_train[0, -1, 0] == train[23]
assert y_train[0, 0] == train[24]` },
        guide: {
          why: 'Явная функция и assert исключают сдвиг цели. Последняя ось 1 готова к Conv1D после permute или к RNN напрямую.',
          steps: ['end указывает на целевой индекс от window до конца.', 'Срез содержит window предыдущих наблюдений без цели.', 'stack собирает список в [N,window], unsqueeze добавляет feature axis.', 'Проверки подтверждают последний вход 23 и первую цель 24.'],
          expected: 'Из 72 значений получается 48 пар. x_train=[48,24,1], y_train=[48,1].',
          fix: 'Если y равен последнему входу, окно построено неверно. Для validation окна могут включать конец train как прошлое, но цель должна оставаться validation.',
        },
      },
    ],
    task: { title: 'MAE простого прогноза', instructions: 'Истина [3,5,4], прогноз [2,5,6]. Найди MAE и MSE.', hint: 'Ошибки [1,0,-2].', solution: `error = torch.tensor([3., 5., 4.]) - torch.tensor([2., 5., 6.])\nmae = error.abs().mean()     # 1.0\nmse = error.square().mean()  # 5/3` },
    docs: [{ label: 'PyTorch forecasting example', url: 'https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html' }, { label: 'sklearn time series split', url: 'https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html' }],
  },
  {
    slug: 'sequence-models', title: 'Какую модель выбрать для последовательности', eyebrow: 'DNN, Conv1D, RNN, GRU и LSTM',
    description: 'Сравним архитектуры по способу видеть контекст, настроим scheduler и двунаправленную модель без ложных обещаний.', duration: 50, module: 5,
    outcomes: ['Сопоставлять архитектуру и задачу', 'Переставлять оси для Conv1D', 'Использовать scheduler и сравнивать baseline'],
    guide: {
      problem: 'Более сложная recurrent-сеть не всегда лучше. DNN быстрый, Conv1D видит локальные шаблоны, GRU/LSTM накапливают состояние; выбор проверяют на одинаковом будущем.',
      analogy: 'Инструменты для чтения: DNN смотрит на всю страницу разом, Conv1D двигает лупу, RNN читает с закладкой.',
      connection: 'Окна и baseline готовы. Сравним модели здесь, а Transformer затем покажет другой способ соединять дальние элементы через attention.',
      result: 'Три архитектуры имеют правильные оси, scheduler меняет lr по понятному правилу, выбор делается по validation MAE.',
      practiceCheck: 'Conv1d получает [N,C,T], RNN при batch_first — [N,T,C]; двунаправленность не разрешена, если она видит будущее при онлайн-прогнозе.',
    },
    sections: [
      {
        heading: 'DNN — простой и сильный кандидат',
        body: ['Flatten окна и несколько Linear слоёв часто достаточно для короткого ряда. Такой baseline быстрее RNN и проще для отладки.', 'Learning rate scheduler меняет шаг по расписанию или метрике. Нужно логировать фактический lr и вызывать scheduler в правильном месте цикла.'],
        code: { title: 'DNN и scheduler', language: 'python', code: `import torch
from torch import nn

model = nn.Sequential(nn.Flatten(), nn.Linear(24, 64), nn.ReLU(), nn.Linear(64, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
x = torch.randn(16, 24, 1)
print(model(x).shape)  # [16,1]
# После validation: scheduler.step(val_loss)` },
        guide: {
          why: 'DNN устанавливает простую планку качества, а scheduler осторожно уменьшает lr при застое validation.',
          steps: ['Flatten объединяет 24 времени×1 признак.', 'Скрытый слой 64 учит нелинейные сочетания, выход — одно значение.', 'ReduceLROnPlateau наблюдает val_loss, factor=0.5 уменьшает lr.', 'step(val_loss) вызывается после validation, не после каждого train batch.'],
          expected: 'model(x)=[16,1]. После заданного числа эпох без улучшения lr уменьшается вдвое.',
          fix: 'Если lr не меняется, проверь вызов scheduler и patience. Не сравнивай scheduler на разных validation split: эффект невозможно отделить от данных.',
        },
      },
      {
        heading: 'Conv1D двигает фильтр по времени',
        body: ['Conv1d ожидает каналы до времени: [N,C,T]. Для ряда с одним признаком окно [N,T,1] нужно транспонировать.', 'Локальный фильтр находит форму изменения на коротком участке. Несколько слоёв увеличивают receptive field — сколько прошлого влияет на один выход.'],
        code: { title: 'Conv1D поверх окон', language: 'python', code: `conv_model = nn.Sequential(
    nn.Conv1d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool1d(1),
    nn.Flatten(),
    nn.Linear(32, 1),
)
x_nct = x.transpose(1, 2)
print(x_nct.shape, conv_model(x_nct).shape)  # [16,1,24] → [16,1]` },
        guide: {
          why: 'Правильная перестановка осей сохраняет смысл времени. AdaptiveAvgPool позволяет получить вектор независимо от точной длины окна.',
          steps: ['transpose(1,2) превращает [N,T,C] в [N,C,T].', 'Conv1d применяет 32 фильтра длины 3 и сохраняет T благодаря padding.', 'AdaptiveAvgPool1d(1) усредняет каждую карту по времени.', 'Linear превращает 32 признака в один прогноз.'],
          expected: 'x_nct=[16,1,24], выход [16,1]. Форма каждого промежуточного шага может быть напечатана.',
          fix: 'Given groups=1 expected channel — проверь transpose. Для причинного прогноза следи, чтобы padding и архитектура не использовали будущие отсчёты относительно цели.',
        },
      },
      {
        heading: 'GRU и LSTM хранят память, bidirectional видит два направления',
        body: ['GRU имеет более простой набор ворот, LSTM — отдельное cell state. Обе принимают [N,T,F] при batch_first=True и подходят последовательным данным.', 'Bidirectional читает вперёд и назад. Для классификации целого уже записанного текста это полезно; для онлайн-прогноза будущего недопустимо, если второй проход видит ещё недоступные значения.'],
        code: { title: 'GRU для прогноза', language: 'python', code: `gru = nn.GRU(input_size=1, hidden_size=32, batch_first=True)
head = nn.Linear(32, 1)
output, h_n = gru(x)
prediction = head(h_n[-1])
print(output.shape, prediction.shape)  # [16,24,32], [16,1]

# Сравнение: DNN / Conv1D / GRU на одном validation MAE.` },
        guide: {
          why: 'GRU использует последнее состояние для прогноза всего окна. Пример остаётся однонаправленным и не заглядывает за пределы входного прошлого.',
          steps: ['GRU получает один признак на каждом из 24 шагов.', 'output содержит 32 признака для каждого времени, h_n — финальное состояние.', 'h_n[-1] выбирает последний слой, Linear делает скаляр.', 'Сравнение архитектур использует те же окна, split, нормализацию и метрику.'],
          expected: 'prediction=[16,1]. Validation MAE сравнивается с naive и DNN, а не считается лучшим автоматически.',
          fix: 'Если RNN медленная или хуже, сначала проверь данные и baseline. Для коротких окон сложность может не давать выигрыша; это нормальный результат эксперимента.',
        },
      },
    ],
    task: { title: 'Выбери форму входа', instructions: 'Есть x формы [32,48,2]. Подготовь его для Conv1d и GRU batch_first.', hint: 'Для GRU форма уже правильная.', solution: `x_gru = x\nx_conv = x.transpose(1, 2)\nassert x_gru.shape == (32, 48, 2)\nassert x_conv.shape == (32, 2, 48)` },
    docs: [{ label: 'Conv1d', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html' }, { label: 'GRU', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html' }],
  },
  {
    slug: 'transformers', title: 'Transformer: внимание вместо одной закладки', eyebrow: 'Self-attention, позиции, residual и маски',
    description: 'Разберём, как токены обмениваются информацией, зачем positional encoding и почему decoder скрывает будущее.', duration: 60, module: 6,
    outcomes: ['Объяснять Q, K и V простыми словами', 'Различать padding и causal mask', 'Собирать encoder block'],
    guide: {
      problem: 'RNN переносит контекст через последовательное состояние. Attention позволяет каждому токену напрямую взвесить другие, но сам по себе не знает порядок.',
      analogy: 'На совещании каждый участник слушает всех и выбирает, кто важен для его вопроса. Query — вопрос, Key — тема выступления, Value — содержание.',
      connection: 'RNN читал по шагам. Теперь связи строятся параллельно; токенизаторы следующим уроком подготовят вход реальной LLM.',
      result: 'Self-attention возвращает [N,T,E], residual/norm стабилизируют блок, causal mask запрещает заглядывать вперёд.',
      practiceCheck: 'Верхний треугольник causal mask запрещён; attention weights каждого разрешённого ряда суммируются в 1.',
    },
    sections: [
      {
        heading: 'Query, Key и Value — три роли одного токена',
        body: ['Для каждого токена линейные слои создают Q, K, V. Сходство Query с Keys определяет веса, а взвешенная сумма Values — новый контекст.', 'Multi-head attention делает несколько таких пространств параллельно: разные головы могут выделять разные связи.'],
        code: { title: 'BatchMHA', language: 'python', code: `import torch
from torch import nn

x = torch.randn(2, 5, 32)  # batch, tokens, embedding
attention = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
output, weights = attention(x, x, x, need_weights=True)
print(output.shape, weights.shape)` },
        guide: {
          why: 'Один вызов показывает сам attention без остальных деталей Transformer. Self означает, что Q,K,V построены из одного x.',
          steps: ['x содержит два примера по пять токенов с embedding 32.', 'Четыре головы делят представление на совместимые части.', 'attention(x,x,x) создаёт Q,K,V из одной последовательности.', 'output содержит контекст каждого токена, weights — усреднённые веса при need_weights.'],
          expected: 'output=[2,5,32], weights=[2,5,5]. Каждая строка весов описывает, на какие ключи смотрит query.',
          fix: 'embed_dim must be divisible by num_heads — выбери делитель. Не жди интерпретируемую «лингвистику» от случайного x: форма проверяется, смысл появляется после обучения.',
        },
      },
      {
        heading: 'Позиция и residual делают блок полноценным',
        body: ['Self-attention без позиционной информации видит набор, а не порядок. Позиционные embeddings добавляют координаты места токена.', 'Residual connection сохраняет исходный сигнал, layer norm стабилизирует масштаб, feed-forward network независимо преобразует каждое токенное представление.'],
        code: { title: 'Позиционные embeddings', language: 'python', code: `vocab, max_len, dim = 1000, 128, 32
token_embedding = nn.Embedding(vocab, dim)
position_embedding = nn.Embedding(max_len, dim)
tokens = torch.randint(0, vocab, (2, 5))
positions = torch.arange(tokens.size(1)).unsqueeze(0)
x = token_embedding(tokens) + position_embedding(positions)
residual = nn.LayerNorm(dim)(x + attention(x, x, x)[0])
print(residual.shape)` },
        guide: {
          why: 'Позиции отличают одинаковый токен в разных местах, residual облегчает прохождение информации и градиента через глубокий блок.',
          steps: ['token_embedding создаёт смысл токена, position_embedding — вектор позиции.', 'arange создаёт позиции 0…T-1, broadcasting применяет их ко всем батчам.', 'Сложение требует одинакового dim для токена и позиции.', 'x+attention(...) — residual, LayerNorm нормирует признаки каждого токена.'],
          expected: 'residual=[2,5,32]. Изменение порядка tokens теперь меняет комбинацию token+position.',
          fix: 'IndexError при длине >max_len означает превышение positional table. Нужен truncation или другая позиционная схема, а не циклический остаток без причины.',
        },
      },
      {
        heading: 'Маски защищают смысл задачи',
        body: ['Padding mask скрывает искусственные PAD-токены. Causal mask в decoder запрещает позиции t видеть будущие токены >t.', 'В PyTorch булевая attn_mask использует True для запрещённых позиций. Для новых float mask -inf также блокирует; проверь конвенцию используемой версии.'],
        code: { title: 'Causal mask', language: 'python', code: `length = 5
causal = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
print(causal)
with torch.inference_mode():
    output = attention(x[:1], x[:1], x[:1], attn_mask=causal)[0]
print(output.shape)  # [1,5,32]

# Для padding используют key_padding_mask с shape [N,T].` },
        guide: {
          why: 'Без causal mask обучение следующего токена получает ответ из будущего и выглядит идеальным, но inference ломается.',
          steps: ['ones(bool) создаёт матрицу True, triu оставляет верхний треугольник.', 'diagonal=1 оставляет диагональ разрешённой: токен видит себя и прошлое.', 'attn_mask передаёт запреты всем query-key парам.', 'key_padding_mask — отдельный механизм для PAD в разных примерах батча.'],
          expected: 'Первая строка mask разрешает только позицию 0, последняя — все пять. output сохраняет [1,5,32].',
          fix: 'Если loss подозрительно низкий, проверь diagonal и ориентацию маски. Ошибка shape: для MHA mask обычно [T,T], key padding [N,T].',
        },
      },
    ],
    task: { title: 'Маска длины четыре', instructions: 'Создай causal mask 4×4 и проверь, что первая строка содержит три запрета, последняя — ноль.', hint: 'True означает запрещено.', solution: `mask = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)\nassert mask[0].sum() == 3\nassert mask[-1].sum() == 0` },
    docs: [{ label: 'MultiheadAttention', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html' }, { label: 'Transformer tutorial', url: 'https://docs.pytorch.org/tutorials/beginner/transformer_tutorial.html' }],
  },
  {
    slug: 'tokenizers', title: 'Токенизаторы: словарь современных LLM', eyebrow: 'WordPiece, BPE, SentencePiece и pipeline',
    description: 'Увидим, как subword-слова решают OOV, почему tokenizer должен совпадать с моделью и как работает dynamic padding.', duration: 45, module: 6,
    outcomes: ['Различать word и subword токенизацию', 'Проверять input_ids и attention_mask', 'Сохранять tokenizer вместе с моделью'],
    guide: {
      problem: 'Целые слова дают огромный словарь и OOV. Subword собирает редкие слова из частей, но число токенов не равно числу слов и зависит от модели.',
      analogy: 'Редкое длинное слово собирается из знакомых слогов-кубиков. Набор кубиков принадлежит конкретному набору — модели.',
      connection: 'Attention получает ID и маски. Здесь подготовим их стандартным способом, а Hugging Face урок свяжет tokenizer с готовыми весами.',
      result: 'AutoTokenizer возвращает input_ids, attention_mask, умеет truncation и dynamic padding; decode восстанавливает приблизительный текст.',
      practiceCheck: 'Для каждого примера input_ids и attention_mask одинаковой длины; PAD-позиции маски равны 0.',
    },
    sections: [
      {
        heading: 'BPE и WordPiece собирают слова из частей',
        body: ['BPE объединяет частые пары символов, WordPiece выбирает части по вероятностному критерию, SentencePiece может обучать токенизатор непосредственно на исходном тексте.', 'Практический вывод важнее алгоритмических деталей: редкие слова разбиваются, лимит длины считается в токенах, decode может сохранить текст, но не обязан воспроизводить исходные пробелы буквально.'],
        code: { title: 'Родной tokenizer модели', language: 'python', code: `from transformers import AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
encoded = tokenizer("PyTorch makes tokenization understandable.", return_tensors="pt")
print(encoded.keys())
print(tokenizer.convert_ids_to_tokens(encoded["input_ids"][0]))` },
        guide: {
          why: 'AutoTokenizer загружает словарь и правила, соответствующие выбранной модели. Явный MODEL_ID делает пример воспроизводимым.',
          steps: ['from_pretrained скачивает конфигурацию и словарь токенизатора.', 'Строка преобразуется в ID с специальными токенами модели.', 'return_tensors="pt" возвращает PyTorch-тензоры.', 'convert_ids_to_tokens показывает фактические subword-части и специальные [CLS]/[SEP].'],
          expected: 'Есть input_ids и attention_mask формы [1,T]. Число токенов может отличаться от числа слов.',
          fix: 'Не бери tokenizer другой модели только из-за похожего языка. OSError проверяй идентификатор и доступ; доверие remote code без чтения не включай.',
        },
      },
      {
        heading: 'Truncation и padding ограничивают прямоугольный батч',
        body: ['truncation обрезает слишком длинный вход по max_length. Это теряет часть текста, поэтому лимит выбирают по распределению длин и задаче.', 'padding=True в вызове выравнивает текущий набор. DataCollatorWithPadding выполняет то же динамически для каждого батча при обучении.'],
        code: { title: 'Батч и маска', language: 'python', code: `batch = tokenizer(
    ["Короткий текст", "Очень длинный текст с дополнительными словами"],
    padding=True, truncation=True, max_length=16, return_tensors="pt"
)
print(batch["input_ids"].shape)
print(batch["attention_mask"])
assert batch["input_ids"].shape == batch["attention_mask"].shape` },
        guide: {
          why: 'Одинаковая форма ID и маски — обязательный контракт модели. Padding текущего батча экономит вычисления по сравнению с глобальным максимумом.',
          steps: ['Два текста передаются списком.', 'padding=True дополняет короткий до длины длинного, но не выше max_length.', 'truncation ограничивает обе последовательности 16 токенами.', 'assert проверяет, что модель сможет сопоставить маску каждому ID.'],
          expected: 'Форма [2,T], T≤16; маска содержит 1 для реальных/специальных токенов и 0 для PAD.',
          fix: 'Если длинный документ обрезан и ответ потерян, увеличь окно или разбей документ по смыслу. Не отключай маску: PAD влияет на attention.',
        },
      },
      {
        heading: 'Pipeline объединяет pre-processing и post-processing',
        body: ['Pipeline удобен для быстрой проверки: сам токенизирует, вызывает модель и разбирает выход. Для кастомного обучения лучше видеть tokenizer и model отдельно.', 'При сохранении своей модели tokenizer.save_pretrained должен записываться в ту же папку. Иначе загрузка может не повторить обучение.'],
        code: { title: 'Сохраняем пару', language: 'python', code: `# model и tokenizer должны происходить из одного эксперимента
# model.save_pretrained("artifacts/classifier")
# tokenizer.save_pretrained("artifacts/classifier")

# Загрузка:
# tokenizer = AutoTokenizer.from_pretrained("artifacts/classifier")
# model = AutoModelForSequenceClassification.from_pretrained("artifacts/classifier")` },
        guide: {
          why: 'Модель без правильного tokenizer несовместима с текстом. Совместная папка превращает их в один воспроизводимый артефакт.',
          steps: ['save_pretrained модели сохраняет config и веса.', 'save_pretrained tokenizer записывает словарь и настройки.', 'Загрузка из одной папки восстанавливает пару.', 'AutoModelForSequenceClassification выбирается для классификационной головы, а не любой задачи.'],
          expected: 'В папке есть конфигурация модели, веса и файлы tokenizer; новый процесс повторяет эталонный прогноз.',
          fix: 'Если Hub показывает LABEL_0, проверь id2label в config. Если прогноз изменился, сверь MODEL_ID, файлы tokenizer и лучший чекпоинт.',
        },
      },
    ],
    task: { title: 'Осмотри свой текст', instructions: 'Токенизируй два своих предложения, выведи ID, tokens и mask. Проверь одинаковую форму.', hint: 'Используй padding=True и return_tensors=pt.', solution: `batch = tokenizer(["Мой первый текст", "Второй текст длиннее"], padding=True, return_tensors="pt")\nfor ids in batch["input_ids"]:\n    print(tokenizer.convert_ids_to_tokens(ids))\nassert batch["input_ids"].shape == batch["attention_mask"].shape` },
    docs: [{ label: 'Hugging Face Tokenizers', url: 'https://huggingface.co/docs/tokenizers/index' }, { label: 'AutoTokenizer', url: 'https://huggingface.co/docs/transformers/main_classes/tokenizer' }],
  },
])
