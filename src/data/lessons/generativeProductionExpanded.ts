import { defineExpandedLessons } from './defineExpanded'

export const generativeProductionExpanded = defineExpandedLessons([
  {
    slug: 'diffusion', title: 'Diffusion: изображение из шума', eyebrow: 'Steps, guidance, img2img и inpainting',
    description: 'Разберём итеративную очистку шума и параметры генерации, затем изменим изображение и выделенную область.', duration: 60, module: 7,
    outcomes: ['Объяснять прямой и обратный diffusion', 'Настраивать seed, steps и guidance', 'Различать txt2img, img2img и inpainting'],
    guide: {
      problem: 'Diffusion не рисует картинку одним Linear-слоем: постепенно убирает шум под управлением текста. Настройки меняют путь генерации и стоимость.',
      analogy: 'Скульптор начинает с бесформенного камня и за много проходов проявляет форму. Prompt — описание желаемого результата.',
      connection: 'GAN генерировал через состязание сетей. Здесь другой принцип; LoRA следующего урока адаптирует diffusion без полного переобучения.',
      result: 'Stable Diffusion pipeline создаёт воспроизводимое изображение с зафиксированными prompt, seed, steps и параметрами.',
      practiceCheck: 'Одинаковые версии, device, prompt и seed дают повторяемый пример; steps влияют на число итераций, а negative prompt не гарантирует удаление всего нежелательного.',
    },
    sections: [
      {
        heading: 'Обучение учится обращать добавление шума',
        body: ['В прямом процессе к изображению постепенно добавляют шум. Модель учится предсказывать шум или связанную цель, чтобы sampler шаг за шагом восстанавливал чистое представление.', 'В latent diffusion основная работа идёт в компактном latent space, а VAE переводит его в пиксели. Текстовый encoder превращает prompt в условие.'],
        code: { title: 'Text-to-image', language: 'python', code: `import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
pipe = pipe.to("cuda")
generator = torch.Generator(device="cuda").manual_seed(42)
image = pipe(
    "a small orange robot reading a book, soft light",
    negative_prompt="blurry, low quality",
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=generator,
).images[0]
image.save("robot.png")` },
        guide: {
          why: 'Полный вызов связывает компоненты pipeline и фиксирует основные параметры эксперимента. FP16 и CUDA выбраны для типичного GPU inference.',
          steps: ['from_pretrained загружает VAE, text encoder, U-Net и scheduler.', 'float16 уменьшает память на поддерживаемой GPU, to(cuda) переносит компоненты.', 'Generator фиксирует случайность, prompt описывает сцену.', 'steps задаёт итерации, guidance_scale силу следования условию, images[0] извлекает PIL.'],
          expected: 'После загрузки весов и итераций создаётся robot.png. Время и качество зависят от GPU, sampler и версии.',
          fix: 'CUDA OOM не лечится уменьшением steps гарантированно: пик памяти может остаться. Выбери меньшее разрешение/модель или подходящую GPU; на CPU используй поддерживаемый dtype и жди значительно большего времени.',
        },
        note: { tone: 'warning', title: 'Модель и права', text: 'Проверь актуальную карточку, лицензию и условия доступа MODEL_ID. Не создавай вводящие в заблуждение изображения реальных людей.' },
      },
      {
        heading: 'Seed и параметры — лабораторный журнал генерации',
        body: ['Seed задаёт начальный шум. Steps меняют число итераций и время; больше шагов не всегда означает заметно лучше. Guidance усиливает соответствие prompt, но слишком большой может ухудшать вид.', 'Negative prompt — дополнительное условие, а не фильтр гарантированной безопасности. Сохраняй все настройки вместе с результатом.'],
        code: { title: 'Манифест изображения', language: 'python', code: `metadata = {
    "model": MODEL_ID,
    "prompt": "a small orange robot reading a book, soft light",
    "negative_prompt": "blurry, low quality",
    "seed": 42,
    "steps": 30,
    "guidance_scale": 7.5,
}
print(metadata)` },
        guide: {
          why: 'Без манифеста невозможно честно сравнить две генерации или повторить понравившийся результат.',
          steps: ['model фиксирует источник компонентов.', 'prompt и negative prompt сохраняются дословно.', 'seed связывает результат с начальным шумом.', 'steps и guidance описывают sampler; в полном журнале добавляют size, scheduler и версии.'],
          expected: 'metadata можно сохранить в JSON рядом с PNG и использовать для повторного запуска.',
          fix: 'Если повтор отличается, сравни версии diffusers/torch, sampler, размер, device и deterministic настройки. Один seed не гарантирует кросс-платформенную побитовую идентичность.',
        },
      },
      {
        heading: 'Img2img меняет исходник, inpainting — только маску',
        body: ['Img2img добавляет исходному изображению шум и очищает его под новый prompt. strength определяет степень отклонения: выше — больше свободы и меньше сохранности.', 'Inpainting получает исходник и бинарную маску области замены. Маска должна совпадать по размеру; вне изменяемой области результат зависит от конкретного pipeline и настроек.'],
        code: { title: 'Параметры режимов', language: 'python', code: `img2img_settings = {
    "prompt": "watercolor illustration",
    "strength": 0.45,
    "guidance_scale": 7.0,
}
inpainting_inputs = {
    "image": "room.png",
    "mask_image": "room-mask.png",
    "prompt": "a green armchair",
}
print(img2img_settings, inpainting_inputs)` },
        guide: {
          why: 'Режимы имеют разные входы и цель. Словарь помогает не перенести strength или маску механически между pipeline.',
          steps: ['img2img требует исходное image в реальном вызове и strength от 0 до 1.', '0.45 — стартовый пример баланса, не универсальное значение.', 'inpainting требует image, mask_image и описание новой области.', 'Размеры и режимы масок проверяются до запуска соответствующего pipeline.'],
          expected: 'Журнал ясно показывает, какой режим использован и какие файлы являются входами.',
          fix: 'Если меняется всё изображение при inpainting, проверь pipeline, маску и её polarity по документации. Если img2img почти копия, strength может быть слишком низкой.',
        },
      },
    ],
    task: { title: 'Повторяемый эксперимент', instructions: 'Составь два манифеста, где меняется только seed, и один, где меняется только steps.', hint: 'Скопируй словарь и измени одно поле.', solution: `base = dict(metadata)\nseed_43 = {**base, "seed": 43}\nsteps_50 = {**base, "steps": 50}\nassert seed_43["steps"] == base["steps"]` },
    docs: [{ label: 'Diffusers Stable Diffusion', url: 'https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation' }, { label: 'Diffusers inpainting', url: 'https://huggingface.co/docs/diffusers/using-diffusers/inpaint' }],
  },
  {
    slug: 'diffusion-lora', title: 'Свой стиль через diffusion LoRA', eyebrow: 'Датасет, captions, адаптер и загрузка',
    description: 'Подготовим небольшой разрешённый датасет, обучим LoRA к diffusion U-Net и проверим адаптер на отложенных prompt.', duration: 65, module: 7,
    outcomes: ['Собирать изображения и captions', 'Настраивать LoRA для diffusion', 'Публиковать и загружать адаптер безопасно'],
    guide: {
      problem: 'Prompt не всегда воспроизводит специфический стиль или объект. LoRA адаптирует часть diffusion-модели на собственных примерах без обучения всех весов.',
      analogy: 'Художник уже умеет рисовать; несколько занятий знакомят его с новым фирменным стилем, не переучивая анатомию и перспективу.',
      connection: 'LoRA для LLM и diffusion inference известны. Теперь объединим их; проект diffusion-studio предоставит полный маршрут.',
      result: 'Датасет содержит согласованные captions, обучение сохраняет адаптер, baseline и adapted генерации сравниваются при одинаковом seed.',
      practiceCheck: 'Train images не входят в validation prompts как эталонные копии, а загруженный адаптер соответствует той же base model.',
    },
    sections: [
      {
        heading: 'Датасет важнее длинного списка гиперпараметров',
        body: ['Собери изображения, которые имеешь право использовать. Разнообразь ракурс и фон, если хочешь адаптировать объект, а не запомнить одну сцену.', 'Caption описывает видимое и использует выбранный trigger token для нового понятия. Не выдумывай факты и не включай приватные данные.'],
        code: { title: 'imagefolder + metadata', language: 'text', code: `data/style/
├── train/
│   ├── 001.png
│   ├── 002.png
│   └── metadata.jsonl
└── README.md  # источник, права, trigger, ограничения

# metadata.jsonl:
# {"file_name":"001.png","text":"a photo in sks_orange_style, flat light"}` },
        guide: {
          why: 'Связь file_name и caption — обучающая пара. README сохраняет происхождение и права, trigger связывает новый стиль с prompt.',
          steps: ['train содержит изображения и metadata.jsonl.', 'Каждая строка JSONL описывает один файл и его caption.', 'sks_orange_style — условный редкий trigger, заменяемый своим.', 'README фиксирует лицензии, источник и ограничения до обучения.'],
          expected: 'Каждый file_name существует, captions непустые и соответствуют картинкам, нет неразрешённых файлов.',
          fix: 'Если адаптер выучил фон, проверь однообразие данных. Не решай это только увеличением rank: сначала разнообразь примеры и captions.',
        },
      },
      {
        heading: 'Обучаем адаптер U-Net, не весь pipeline',
        body: ['Diffusers предоставляет официальные training scripts для DreamBooth/LoRA. Используй версию скрипта, совместимую с установленным diffusers, и читай её аргументы.', 'Проверь base model, resolution, train batch, rank, lr, max steps и output_dir. Одна эпоха на маленьком наборе может означать слишком мало или много обновлений — судят по шагам и validation.'],
        code: { title: 'Схема конфигурации', language: 'yaml', code: `base_model: stable-diffusion-v1-5/stable-diffusion-v1-5
train_data_dir: data/style/train
resolution: 512
rank: 8
learning_rate: 0.0001
max_train_steps: 800
output_dir: artifacts/style-lora
validation_prompt: "a poster in sks_orange_style"
seed: 42` },
        guide: {
          why: 'YAML перечисляет воспроизводимые решения, но не притворяется универсальным CLI одной версии. Официальный скрипт получает соответствующие флаги.',
          steps: ['base_model должен совпадать при обучении и загрузке.', 'resolution влияет на вход и память; rank — размер адаптера.', 'learning_rate и max_train_steps определяют интенсивность адаптации.', 'validation_prompt и seed позволяют сравнивать чекпоинты на одном запросе.'],
          expected: 'В output_dir появляются чекпоинты LoRA и журнал. Сравнение использует одинаковый prompt/seed с base и adapter.',
          fix: 'CLI argument error — сверь установленную версии скрипта и diffusers, не выдумывай флаг. OOM — уменьши resolution/batch и используй поддерживаемые memory options.',
        },
      },
      {
        heading: 'Адаптер проверяем против базовой модели',
        body: ['load_lora_weights подключает сохранённый адаптер к совместимому pipeline. Для сравнения сначала делают base generation с теми же настройками, затем adapted.', 'Публикация включает карточку: base model, trigger, права на данные, примеры, ограничения. Не загружай секреты и приватные изображения.'],
        code: { title: 'Загрузка адаптера', language: 'python', code: `# pipe — уже загруженный базовый StableDiffusionPipeline
# pipe.load_lora_weights("artifacts/style-lora", weight_name="pytorch_lora_weights.safetensors")
# pipe.set_lora_scale(0.8)
# result = pipe(validation_prompt, generator=generator, num_inference_steps=30).images[0]

# Для сравнения base сначала выгрузи/отключи LoRA или создай отдельный pipeline.` },
        guide: {
          why: 'Scale регулирует силу адаптера, а отдельный baseline показывает, что изменение действительно связано с LoRA.',
          steps: ['load_lora_weights читает конкретный safetensors файл.', 'set_lora_scale(0.8) задаёт силу, если поддерживается выбранной версией.', 'Generator и prompt повторяют baseline.', 'Для чистого base используют отдельный pipeline или документированное unload/disable.'],
          expected: 'Adapted результат заметно использует стиль, base при том же seed остаётся контрольным примером. Адаптер загружается без shape errors.',
          fix: 'Weight not found — проверь фактические имена output_dir. Несовместимая база вызывает ключи mismatch; не пытайся переименовать веса вручную.',
        },
      },
    ],
    task: { title: 'Контрольная пара', instructions: 'Запиши общие параметры base и LoRA генерации и три отличия: lora path, scale, адаптированные веса.', hint: 'Prompt, seed, steps и base model должны совпадать.', solution: `comparison = {\n    "same": ["base_model", "prompt", "seed", "steps", "size"],\n    "base": {"lora": None},\n    "adapted": {"lora": "artifacts/style-lora", "scale": 0.8},\n}` },
    docs: [{ label: 'Diffusers LoRA training', url: 'https://huggingface.co/docs/diffusers/training/lora' }, { label: 'Diffusers LoRA inference', url: 'https://huggingface.co/docs/diffusers/using-diffusers/loading_adapters' }],
  },
  {
    slug: 'inference-serving', title: 'Инференс как надёжный сервис', eyebrow: 'Pre/post-processing, FastAPI и model server',
    description: 'Разделим подготовку входа, модель и обработку ответа, соберём FastAPI и обсудим TorchServe как неподдерживаемую архитектуру.', duration: 60, module: 8,
    outcomes: ['Строить inference-контракт', 'Загружать модель один раз', 'Ограничивать входы и наблюдать задержку'],
    guide: {
      problem: 'model(x) в ноутбуке не учитывает загрузку весов, плохие запросы, конкуренцию и версии. Сервис должен иметь стабильный контракт и проверки.',
      analogy: 'Ресторан принимает заказ по меню, проверяет его, готовит на уже разогретой кухне и выдаёт понятное блюдо, а не строит кухню для каждого гостя.',
      connection: 'Модели и интерфейсы готовы. Здесь создадим API; экспорт следующим уроком уменьшит зависимость от Python-графа.',
      result: 'FastAPI загружает модель при старте, /health и /predict работают, top-k формируется постобработкой, вход ограничен.',
      practiceCheck: 'Повторный запрос не читает веса заново; пустой/большой файл получает 4xx, health не утверждает готовность до загрузки.',
    },
    sections: [
      {
        heading: 'Inference — цепочка до и после модели',
        body: ['Preprocessing превращает пользовательский файл в тензор. Model возвращает logits. Postprocessing применяет softmax/top-k и переводит ID в сохранённые классы.', 'Ошибка в любом звене выглядит как «модель не работает». Поэтому эталонный тест сравнивает сервисный ответ с локальным pipeline.'],
        code: { title: 'Чистая функция постобработки', language: 'python', code: `import torch

def topk_from_logits(logits, classes, k=3):
    scores, indices = logits.softmax(dim=-1).topk(k)
    return [
        {"label": classes[index], "score": float(score)}
        for score, index in zip(scores[0], indices[0])
    ]` },
        guide: {
          why: 'Чистая postprocessing-функция тестируется без HTTP. Она не знает про файлы и использует classes из той же версии чекпоинта.',
          steps: ['softmax по последней оси создаёт вероятности классов.', 'topk возвращает k scores и indices для каждого батча.', 'scores[0] и indices[0] относятся к первому примеру.', 'Словарь label/score превращает тензоры в JSON-совместимые значения.'],
          expected: 'Для logits [1,C] возвращается список k словарей в порядке убывания score.',
          fix: 'IndexError при k>C исправляй проверкой k≤len(classes). Если label неверный, проверь classes из чекпоинта, а не сортируй их повторно.',
        },
      },
      {
        heading: 'Модель загружается один раз при старте',
        body: ['FastAPI lifespan выполняет загрузку до приёма запросов и очистку при остановке. Глобальное состояние аккуратно хранится в app.state.', 'Для маленького CPU-сервиса это достаточно. Большие модели, batching и workers требуют отдельного проектирования: несколько workers могут загрузить несколько копий весов.'],
        code: { title: 'app.py — каркас', language: 'python', code: `from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model("artifacts/best.pt").eval()
    yield
    app.state.model = None

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {"ready": app.state.model is not None}` },
        guide: {
          why: 'Lifespan гарантирует понятный момент инициализации. Health отражает фактическое наличие модели, а не просто работающий процесс.',
          steps: ['load_model создаёт архитектуру и читает best.pt один раз.', 'eval отключает train-only поведение до yield.', 'yield передаёт управление работающему приложению.', 'После остановки ссылка очищается, /health сообщает ready по app.state.'],
          expected: 'После запуска /health возвращает {"ready":true}. Повторные predict не вызывают load_model.',
          fix: 'NameError load_model означает, что каркас нужно соединить с реальной функцией проекта. При workers>1 считай память на каждый процесс, не считай веса общими автоматически.',
        },
      },
      {
        heading: 'Валидация и наблюдаемость — часть ответа',
        body: ['Ограничь content type, размер файла и время обработки. Возвращай понятный 4xx на плохой вход, логируй latency и request id без персональных данных.', 'TorchServe из книги предлагал handlers, model archive, workers, версии и метрики. Проект больше активно не поддерживается и security patches не планируются, поэтому новый практический сервис курса строится на FastAPI.'],
        code: { title: 'Эндпоинт с ограничением', language: 'python', code: `from fastapi import UploadFile, File, HTTPException

MAX_BYTES = 2_000_000

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Нужен JPEG или PNG")
    payload = await file.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Файл слишком большой")
    # decode → preprocess → inference_mode → topk_from_logits
    return {"predictions": []}  # заменить реальным результатом в проекте` },
        guide: {
          why: 'Сервер не должен доверять MIME и размеру без ограничений. Чтение MAX+1 позволяет обнаружить превышение без бесконечной загрузки в память.',
          steps: ['UploadFile описывает вход multipart/form-data.', '415 отвечает неподдерживаемому content type.', 'read(MAX_BYTES+1) ограничивает чтение, 413 сообщает превышение.', 'В рабочем проекте decode и model заполняют predictions; пустой список здесь только каркас, не готовый прогноз.'],
          expected: 'Неправильный тип и большой файл получают 415/413. В завершённом проекте валидный image возвращает top-k.',
          fix: 'Не оставляй заглушку predictions=[] в публикации: это учебный фрагмент. Проверяй сам файл при decode, потому что content_type может быть подделан.',
        },
        note: { tone: 'warning', title: 'Статус TorchServe', text: 'Архитектурные идеи полезны для чтения книги и старых систем, но не выбирай TorchServe для нового production-сервиса без оценки прекращённой поддержки.' },
      },
    ],
    task: { title: 'Top-k контракт', instructions: 'Для logits [1,4] и четырёх классов верни top-2 и проверь типы label/score.', hint: 'Используй функцию урока.', solution: `logits = torch.tensor([[1., 3., 2., 0.]])\nresult = topk_from_logits(logits, ["a", "b", "c", "d"], k=2)\nassert [item["label"] for item in result] == ["b", "c"]\nassert all(isinstance(item["score"], float) for item in result)` },
    docs: [{ label: 'FastAPI lifespan', url: 'https://fastapi.tiangolo.com/advanced/events/' }, { label: 'TorchServe status', url: 'https://github.com/pytorch/serve' }],
  },
  {
    slug: 'export-production', title: 'Экспорт модели для производства', eyebrow: 'torch.export, ONNX, ExecuTorch и quantization',
    description: 'Отделим современный export от устаревшего TorchScript, проверим эквивалентность выходов и выберем целевое устройство.', duration: 65, module: 8,
    outcomes: ['Экспортировать через torch.export', 'Проверять ONNX-эквивалентность', 'Объяснять quantization и ExecuTorch'],
    guide: {
      problem: 'Python-чекпоинт содержит веса, но не всегда удобен для C++, мобильного или оптимизированного runtime. Экспорт фиксирует граф и контракт примеров входов.',
      analogy: 'Это перевод рецепта на формат конкретной кухни: блюдо должно остаться тем же, поэтому сравниваем вкус — численный выход.',
      connection: 'FastAPI уже вызывает eager model. Теперь подготовим переносимый артефакт; deployment и production-export проект завершат путь.',
      result: 'Модель экспортирована с example inputs, выходы eager/exported сравнены allclose, TorchScript рассматривается только для старых проектов.',
      practiceCheck: 'model.eval() до экспорта, вход одинаковый, max absolute error в допуске; quantization оценивается на representative data и реальной цели.',
    },
    sections: [
      {
        heading: 'torch.export фиксирует граф по примеру входа',
        body: ['Официальная документация отмечает TorchScript как deprecated и рекомендует torch.export. trace/script полезно понимать для старых репозиториев, но новый маршрут строим на export.', 'Экспортированная программа сохраняет граф и параметры. Динамические размеры требуют явных constraints; не каждая Python-конструкция экспортируется автоматически.'],
        code: { title: 'export_check.py', language: 'python', code: `import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
example = torch.randn(1, 4)
with torch.inference_mode():
    expected = model(example)
exported = torch.export.export(model, (example,))
actual = exported.module()(example)
torch.testing.assert_close(actual, expected)
print("Экспорт эквивалентен:", actual.shape)` },
        guide: {
          why: 'Сразу после export численная проверка доказывает, что граф воспроизводит eager модель на контрактном входе.',
          steps: ['eval фиксирует inference-поведение слоёв.', 'example задаёт форму и dtype, tuple (example,) передаёт один позиционный вход.', 'torch.export.export создаёт ExportedProgram.', 'exported.module() исполняет граф, assert_close проверяет значения и dtype по допускам.'],
          expected: 'assert проходит, печатается torch.Size([1,2]). Это функциональная проверка, а не benchmark на целевом устройстве.',
          fix: 'Export error читай с первой unsupported операции. Не заменяй ошибку молча на TorchScript: разберись с control flow/dynamic shapes или измени модуль осознанно.',
        },
      },
      {
        heading: 'ONNX проверяется отдельным runtime',
        body: ['torch.onnx.export с dynamo=True использует современный exporter. ONNX файл недостаточно сохранить: нужно выполнить его в ONNX Runtime и сравнить с PyTorch.', 'opset, dynamic axes и поддерживаемые операторы зависят от версии. Зафиксируй окружение и тестовый вход.'],
        code: { title: 'Экспорт и проверка ONNX', language: 'python', code: `torch.onnx.export(
    model, (example,), "artifacts/model.onnx",
    input_names=["features"], output_names=["logits"],
    dynamo=True,
)

# import onnxruntime as ort
# session = ort.InferenceSession("artifacts/model.onnx", providers=["CPUExecutionProvider"])
# result = session.run(None, {"features": example.numpy()})[0]
# torch.testing.assert_close(torch.from_numpy(result), expected, rtol=1e-4, atol=1e-5)` },
        guide: {
          why: 'Файл ONNX может существовать, но не исполняться на нужном provider. Отдельный runtime ловит несовместимость операторов и имён.',
          steps: ['input_names и output_names задают контракт графа.', 'dynamo=True выбирает новый экспортный путь.', 'InferenceSession загружает модель с CPU provider.', 'session.run принимает NumPy, результат сравнивается с expected с явным допуском.'],
          expected: 'ONNX output имеет [1,2] и близок к PyTorch. Версии exporter и runtime записываются в requirements.',
          fix: 'INVALID_GRAPH или unsupported operator читай по имени узла. При большом расхождении проверь eval, dtype, preprocessing и допуск, а не увеличивай atol бесконечно.',
        },
      },
      {
        heading: 'On-device и quantization требуют измерений',
        body: ['ExecuTorch использует torch.export как вход для on-device маршрута. После export граф проходит lowering под backend и затем исполняется рантаймом устройства.', 'Quantization уменьшает точность представления весов/активаций ради памяти и скорости. Нужно измерить и latency, и качество на representative data: меньший файл не всегда быстрее на каждом backend.'],
        code: { title: 'Чек-лист целевого экспорта', language: 'python', code: `release_checks = {
    "eager_vs_export": "assert_close на эталонных входах",
    "target_runtime": "реальный запуск на устройстве",
    "quality": "те же validation метрики после quantization",
    "latency_memory": "медиана, p95 и пик памяти",
    "artifact_manifest": "версии, входы, классы, preprocessing",
}
print(list(release_checks))` },
        guide: {
          why: 'Переносимость — не один файл, а набор доказательств на реальной цели. Манифест связывает артефакт с preprocessing и качеством.',
          steps: ['eager_vs_export проверяет численную эквивалентность до оптимизаций.', 'target_runtime доказывает исполнимость на устройстве.', 'quality сравнивает модель до/после quantization.', 'latency_memory и manifest делают релиз воспроизводимым и наблюдаемым.'],
          expected: 'Для выбранной платформы есть артефакт, численные тесты, метрики качества и измерения задержки/памяти.',
          fix: 'Если quantized модель быстрее, но сильно теряет recall, релиз не считается успешным. Настрой quantization или оставь float; не подменяй метрику только размером файла.',
        },
        note: { tone: 'idea', title: 'Для старых книг и проектов', text: 'TorchScript tracing/scripting, LibTorch и mobile из книги остаются полезным историческим контекстом. Новый курс явно выбирает torch.export и ExecuTorch.' },
      },
    ],
    task: { title: 'Докажи эквивалентность', instructions: 'Создай маленький nn.Linear, экспортируй его и сравни выход на фиксированном входе.', hint: 'Вход должен быть tuple в torch.export.export.', solution: `model = nn.Linear(3, 2).eval()\nx = torch.randn(1, 3)\nexpected = model(x)\nprogram = torch.export.export(model, (x,))\nactual = program.module()(x)\ntorch.testing.assert_close(actual, expected)` },
    docs: [{ label: 'torch.export', url: 'https://docs.pytorch.org/docs/stable/export.html' }, { label: 'ONNX export', url: 'https://docs.pytorch.org/docs/stable/onnx.html' }, { label: 'ExecuTorch', url: 'https://docs.pytorch.org/executorch/stable/intro-overview.html' }],
  },
])
